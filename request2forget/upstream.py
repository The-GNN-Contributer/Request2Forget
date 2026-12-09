"""Fetch official source at installation"""
from __future__ import annotations
import ast
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from .common import atomic_json, file_hash, read_json

REPOSITORIES={
 'text2forget': {'url':'https://github.com/ImranAhsan23/Text2Forget.git','branch':'main',
    'required':['request_gen.py'], 'role':'native resolver and templates, custom record-registry adapter'},
 'gnndelete': {'url':'https://github.com/mims-harvard/GNNDelete.git','branch':'main',
    'required':['framework/models/gcn.py','framework/models/gat.py','framework/models/deletion.py','framework/trainer/gnndelete_nodeemb.py'],
    'role':'official model definitions and fullbatch trainer, declared portability/protocol patches'},
 'inpo': {'url':'https://github.com/sh-qiangchen/INPO.git','branch':'main',
    'required':['framework/models/gcn.py','framework/nora.py','framework/trainer/NPO.py'],
    'role':'ACM MM 2025 influence-aware NPO; GCN only'},
 'd2dgn': {'url':'https://github.com/MachineUnlearn/D2DGN.git','branch':'master',
    'required':['framework/trainer/bad_teacher_embed.py'],
    'role':'TNNLS 2026 issue (online 2025); released embedding-distillation variant'},
 'synthet2c': {'url':'https://github.com/ZGChung/SyntheT2C.git','branch':'main',
    'required':['SyntheT2C/src/p1_llm_based_prompting_pipeline.py'],
    'role':'optional native prompt construction diagnostic; not mislabeled as GNN unlearning'},
}


def bootstrap(cfg, include_models=False):
    base=Path(cfg['upstream_dir']); base.mkdir(parents=True,exist_ok=True)
    lock_path=base/'sources.lock.json'; lock=read_json(lock_path) if lock_path.exists() else {}
    for name,spec in REPOSITORIES.items():
        dest=base/name
        if not dest.exists():
            subprocess.run(['git','-c','core.autocrlf=false','-c','core.longpaths=true','clone','--branch',spec['branch'],spec['url'],str(dest)],check=True)
        if name in lock:
            sha=lock[name]['commit']
            subprocess.run(['git','-C',str(dest),'checkout','--detach',sha],check=True)
        else:
            sha=subprocess.check_output(['git','-C',str(dest),'rev-parse','HEAD'],text=True).strip()
        hashes={}
        for rel in spec['required']:
            path=dest/rel
            if not path.exists(): raise FileNotFoundError(f'Upstream interface changed: {path}')
            hashes[rel]=file_hash(path)
        entry={**spec,'commit':sha,'files':hashes}
        if name in lock and lock[name]!=entry: raise RuntimeError(f'Modified locked source in {dest}; use a clean checkout.')
        lock[name]=entry
        atomic_json(lock_path,lock)
    if include_models:
        from huggingface_hub import HfApi
        modelpath=base/'models.lock.json'; models=read_json(modelpath) if modelpath.exists() else {}
        entries={**cfg.get('models',{})}
        entries['embedding']={'id':cfg['llm']['embedding_model'],'revision':cfg['llm'].get('embedding_revision','main')}
        for name,spec in entries.items():
            if name in models:
                if models[name]['id']!=spec['id']: raise RuntimeError('Model changed under existing lock')
                continue
            info=HfApi().model_info(spec['id'],revision=spec.get('revision','main'))
            models[name]={'id':spec['id'],'revision':info.sha}
        atomic_json(modelpath,models)
    return lock


def verify(cfg, name):
    base=Path(cfg['upstream_dir']); lock_path=base/'sources.lock.json'
    if not lock_path.exists(): raise RuntimeError('Run request2forget bootstrap first. Official implementations are not bundled or replaced by stand-ins.')
    lock=read_json(lock_path)[name]; dest=base/name
    for rel,sha in lock['files'].items():
        if file_hash(dest/rel)!=sha: raise RuntimeError(f'Locked upstream source changed: {name}/{rel}')
    return dest,lock


def text2forget_module(cfg):
    dest,_=verify(cfg,'text2forget')
    spec=importlib.util.spec_from_file_location('_request2forget_text2forget_native',dest/'request_gen.py')
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def extract_definitions(path: Path, names: list[str], namespace: dict, transformer=None):
    tree=ast.parse(path.read_text(encoding='utf8'),filename=str(path))
    selected=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef,ast.AsyncFunctionDef)) and n.name in names]
    missing=set(names)-{n.name for n in selected}
    if missing: raise RuntimeError(f'Upstream interface changed in {path}: missing {missing}')
    module=ast.Module(body=selected,type_ignores=[])
    if transformer: module=transformer.visit(module)
    ast.fix_missing_locations(module)
    namespace.setdefault('__name__','request2forget._upstream_runtime')
    exec(compile(module,str(path),'exec'),namespace)
    return {name:namespace[name] for name in names}


def native_prompt(cfg, schema: str, category: str):
    dest,_=verify(cfg,'synthet2c')
    f=dest/'SyntheT2C/src/p1_llm_based_prompting_pipeline.py'
    ns={}; function=extract_definitions(f,['create_prompt'],ns)['create_prompt']
    return function(schema,category,1,lan='ENG')


def native_launch(cfg, name, argv):
    import os
    dest,_=verify(cfg,name); dest=dest.resolve()
    if name=='text2forget': cmd=[sys.executable,str(dest/'request_gen.py'),*argv]
    elif name=='synthet2c':
        cmd=[sys.executable,str(dest/'SyntheT2C/src/p1_llm_based_prompting_pipeline.py'),*argv]
    else: raise ValueError('Only upstream text2forget/synthet2c CLIs have native launch commands')
    subprocess.run(cmd,cwd=dest,check=True,env=os.environ.copy())
