from __future__ import annotations
from .common import atomic_json, digest, read_json, read_jsonl, root, write_jsonl
from .llm import LocalLLM
from .prompts import generation_messages
from .scenarios import canonical_text
from .semantics import Plan
from .upstream import text2forget_module


def template_text(cfg,scenario,mod=None):
    base=canonical_text(Plan.from_dict(scenario['plan']),scenario['kind'])
    if not cfg.get('paper_mode'): return base
    mod=mod or text2forget_module(cfg)
    description=base.split('. Keep',1)[0].removeprefix('Delete ').rstrip('.')
    index=int(digest(scenario['scenario_id'],8),16)%len(mod.TEMPLATES)
    body=mod.TEMPLATES[index].format(lead='I am requesting deletion of records.',anchor=description,
        tagline='',cause='because I want those records removed.',cause_cap='Because I want those records removed.',
        scope_phrase=description,deadline='',identity='',closing='Thank you.')
    preserve=base[len(base.split('. Keep',1)[0]):]
    return body.strip()+preserve


def generate_dataset(cfg,dataset):
    scenarios=read_jsonl(root(cfg,'private',dataset,'scenarios.jsonl'))
    mod=text2forget_module(cfg) if cfg.get('paper_mode') else None
    rows=[]
    for s in scenarios:
        text=template_text(cfg,s,mod)
        row={k:s[k] for k in ['scenario_id','dataset','split','family','requester','kind']}
        row.update(variant='template',generator='text2forget_template_adapted' if mod else 'controlled_smoke',
                   request_id=digest([s['scenario_id'],'template']),text=text,status='generated')
        rows.append(row)
    for alias in cfg.get('models',{}):
        model=LocalLLM(cfg,alias)
        try:
            for mode in ['paraphrase','direct']:
                for s,template in zip(scenarios,rows[:len(scenarios)]):
                    variant=f'{alias}_{mode}'; rid=digest([s['scenario_id'],variant])
                    path=root(cfg,'generation',dataset,'requests',rid+'.json')
                    if path.exists():rows.append(read_json(path));continue
                    messages=generation_messages(s,template['text'] if mode=='paraphrase' else None)
                    text=model.call(messages,role='generation',seed=int(digest(rid,8),16)).strip()
                    row={k:s[k] for k in ['scenario_id','dataset','split','family','requester','kind']}
                    row.update(variant=variant,generator=model.lock,request_id=rid,text=text,status='generated' if text else 'empty_generation')
                    leaked=[r for r in s['target_ids'] if r in text]
                    row['internal_id_leak']=bool(leaked)
                    atomic_json(path,row);rows.append(row)
        finally:model.close()
    rows.sort(key=lambda r:(r['scenario_id'],r['variant']))
    write_jsonl(root(cfg,'generation',dataset,'requests.jsonl'),rows)
