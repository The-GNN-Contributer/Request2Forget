from __future__ import annotations
import gc
import json
import re
from pathlib import Path
from .common import atomic_json, digest, file_lock, read_json, require_gpu, root, set_seed


def parse_json(text: str):
    if not isinstance(text,str): raise ValueError('LLM response must be text')
    text=re.sub(r'<think>.*?</think>','',text,flags=re.S).strip()
    text=re.sub(r'^```(?:json)?\s*|\s*```$','',text,flags=re.I).strip()
    if not text.startswith('{'):
        raise ValueError('Response must begin with one JSON object, without explanation')
    def unique_pairs(pairs):
        out={}
        for key,value in pairs:
            if key in out: raise ValueError('Duplicate JSON key: '+key)
            out[key]=value
        return out
    try: obj=json.loads(text,object_pairs_hook=unique_pairs,
                        parse_constant=lambda x: (_ for _ in ()).throw(ValueError('Non-finite JSON number')))
    except json.JSONDecodeError as exc: raise ValueError('Incomplete or invalid outer JSON object: '+str(exc)) from exc
    if not isinstance(obj,dict): raise ValueError('Expected one JSON object')
    return obj


class LocalLLM:
    def __init__(self,cfg,alias):
        self.cfg,self.alias=cfg,alias
        lockpath=Path(cfg['upstream_dir'])/'models.lock.json'
        if not lockpath.exists(): raise RuntimeError('Run bootstrap --models to resolve immutable model revisions.')
        self.spec=cfg['models'][alias]; self.lock=read_json(lockpath)[alias]
        if self.lock['id']!=self.spec['id']: raise RuntimeError('Model lock mismatch')
        self.model=self.tokenizer=None

    def load(self):
        if self.model is not None:return
        import torch
        from transformers import AutoModelForCausalLM,AutoTokenizer,BitsAndBytesConfig
        require_gpu(self.cfg['device'])
        modelid=self.lock['id']; revision=self.lock['revision']
        self.tokenizer=AutoTokenizer.from_pretrained(modelid,revision=revision,trust_remote_code=False)
        kwargs=dict(revision=revision,trust_remote_code=False,torch_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16)
        if self.cfg['llm'].get('quantization')=='4bit':
            kwargs['quantization_config']=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=kwargs['torch_dtype'])
        kwargs['device_map']={'':self.cfg['device']}
        self.model=AutoModelForCausalLM.from_pretrained(modelid,**kwargs).eval()
        if self.tokenizer.pad_token_id is None: self.tokenizer.pad_token_id=self.tokenizer.eos_token_id

    def call(self,messages,role='generation',seed=0):
        temperature=self.spec.get('temperature',.7) if role=='generation' else self.cfg['llm'].get('interpreter_temperature',0.)
        settings=dict(role=role,seed=seed,temperature=temperature,top_p=self.spec.get('top_p',.9),max_new_tokens=self.cfg['llm']['max_new_tokens'],thinking=self.spec.get('thinking',False),quantization=self.cfg['llm'].get('quantization'))
        key=digest([self.lock,messages,settings])
        path=root(self.cfg,'llm_cache',key+'.json')
        with file_lock(str(path)+'.lock'):
            if path.exists(): return read_json(path)['response']
            self.load()
            import torch
            set_seed(seed)
            templating={}
            if 'qwen3' in self.lock['id'].lower():templating['enable_thinking']=self.spec.get('thinking',False)
            rendered=self.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,**templating)
            inputs=self.tokenizer(rendered,return_tensors='pt',add_special_tokens=False)
            if inputs.input_ids.shape[1]>self.cfg['llm']['max_input_tokens']:
                raise ValueError('Prompt too long. Scope conditions must not be silently truncated; increase limit or improve candidate retrieval.')
            inputs={k:v.to(self.cfg['device']) for k,v in inputs.items()}
            kwargs=dict(max_new_tokens=settings['max_new_tokens'],do_sample=temperature>0,pad_token_id=self.tokenizer.pad_token_id,eos_token_id=self.tokenizer.eos_token_id)
            if temperature>0:kwargs.update(temperature=temperature,top_p=settings['top_p'])
            with torch.inference_mode():output=self.model.generate(**inputs,**kwargs)
            response=self.tokenizer.decode(output[0,inputs['input_ids'].shape[1]:],skip_special_tokens=True)
            atomic_json(path,dict(model=self.lock,settings=settings,messages=messages,response=response,input_tokens=inputs['input_ids'].shape[1],output_tokens=output.shape[1]-inputs['input_ids'].shape[1]))
            return response

    def close(self):
        self.model=None;self.tokenizer=None;gc.collect()
        import torch
        if torch.cuda.is_available():torch.cuda.empty_cache()
