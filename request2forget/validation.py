from __future__ import annotations
import copy
import importlib.util
import platform
from pathlib import Path
import traceback
import torch
from .common import atomic_json,file_hash,read_json,root,require_gpu,load_config,freeze_run,read_jsonl,write_jsonl


def doctor(cfg):
    required=['torch','numpy','pandas','torch_geometric','transformers','sentence_transformers','rank_bm25','bitsandbytes','networkx']
    report={'python':platform.python_version(),'torch':torch.__version__,'cuda_available':torch.cuda.is_available(),
        'torch_cuda':torch.version.cuda,'gpu_names':[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        'platform':platform.platform(),
        'packages':{name:importlib.util.find_spec(name) is not None for name in required+['filelock']},
        'source_lock':(Path(cfg['upstream_dir'])/'sources.lock.json').exists(),
        'model_lock':(Path(cfg['upstream_dir'])/'models.lock.json').exists()}
    print(__import__('json').dumps(report,indent=2));return report


def freeze_resources(cfg):
    if not cfg.get('paper_mode'):return
    upstream=Path(cfg['upstream_dir']);values={}
    for name in ['sources.lock.json','models.lock.json']:
        path=upstream/name
        if not path.exists():raise RuntimeError('Run bootstrap --models before paper experiments')
        values[name]=file_hash(path)
    from .runtime_checks import runtime_fingerprint
    values['runtime']=runtime_fingerprint()
    path=root(cfg,'resources.lock.json')
    if path.exists() and read_json(path)!=values:raise RuntimeError('Upstream/model/runtime resources changed within the run')
    if not path.exists():atomic_json(path,values)


def verify_upstream(cfg):
    from .data import iter_demo,assign_splits
    from .graph import make_bundle,train_original,deletion_data
    from .upstream_trainers import make_model,source_update
    from .upstream import verify,text2forget_module,native_prompt
    require_gpu(cfg['device'])
    test=copy.deepcopy(cfg);test['unlearning']['original_epochs']=2;test['unlearning']['unlearning_epochs']=2
    test['unlearning']['feature_dim']=8;test['unlearning']['hidden_dim']=8;test['unlearning']['embedding_dim']=4
    rows=list(iter_demo());assign_splits(rows,cfg['seed']);bundle=make_bundle(rows,test);results=[]
    for backbone in cfg['unlearning']['backbones']:
        original=make_model(test,backbone,11);original,_=train_original(test,bundle,original,[],11)
        remove=[rows[i]['record_id'] for i in bundle.train_indices[:3]]
        for method in cfg['unlearning']['methods']:
            if method in {'retrain','utu'} or (method=='inpo' and backbone!='gcn'):continue
            try:
                model,meta=source_update(test,bundle,deletion_data(bundle,remove,cfg['device']),original,method,backbone,
                    root(cfg,'preflight',backbone,method),experiment_seed=11)
                results.append({'backbone':backbone,'method':method,'status':'passed','provenance':meta})
            except Exception as e:results.append({'backbone':backbone,'method':method,'status':'failed','error':repr(e),'traceback':traceback.format_exc()})
    try:
        from .resolve import OriginalResolver
        resolver=OriginalResolver(cfg,rows)
        r=resolver.resolve({'text':'Delete my reviews of Fictional Cafe A.','requester':'u:0'})
        results.append({'method':'text2forget_native_resolver','status':'passed','returned':len(r['target_ids'])})
        del resolver
    except Exception as e:results.append({'method':'text2forget_native_resolver','status':'failed','error':repr(e),'traceback':traceback.format_exc()})
    try:
        prompts=native_prompt(cfg,'(:User)-[:RATED]->(:Movie)','rating-record selection')
        if not isinstance(prompts,list) or not prompts:raise ValueError('Bad native prompt output')
        results.append({'method':'synthet2c_native_prompt_function','status':'passed'})
    except Exception as e:results.append({'method':'synthet2c_native_prompt_function','status':'failed','error':repr(e)})
    report={'cuda_available':torch.cuda.is_available(),'torch':torch.__version__,'results':results,
        'sources_lock_hash':file_hash(Path(cfg['upstream_dir'])/'sources.lock.json'),
        'runtime':__import__('request2forget.runtime_checks',fromlist=['runtime_fingerprint']).runtime_fingerprint(),
        'note':'Interface/finite-value smoke tests, not published-result reproduction or method-quality validation.'}
    atomic_json(root(cfg,'preflight','upstream_results.json'),report)
    if any(r['status']=='failed' for r in results):raise RuntimeError('Upstream preflight failed. Inspect preflight/upstream_results.json before large jobs.')
    print('Upstream preflight passed. Full experiments and human annotation are still required.')


def require_preflight(cfg):
    if not cfg.get('paper_mode'):return
    path=root(cfg,'preflight','upstream_results.json')
    if not path.exists():raise RuntimeError('Run verify-upstream on your GPU before paper experiments.')
    report=read_json(path)
    if any(r['status']!='passed' for r in report['results']):raise RuntimeError('Fix failed upstream preflight before proceeding')
    if report['sources_lock_hash']!=file_hash(Path(cfg['upstream_dir'])/'sources.lock.json'):raise RuntimeError('Upstream source changed after preflight')
    from .runtime_checks import runtime_fingerprint
    if report.get('runtime') != runtime_fingerprint():
        raise RuntimeError('Runtime changed after preflight. Re-run verify-upstream. Do not mix environments inside a frozen run.')


def smoke(cfg):
    if cfg.get('paper_mode'):raise RuntimeError('Synthetic smoke fixtures are forbidden in paper runs')
    from .data import prepare_dataset
    from .scenarios import prepare_scenarios
    from .generate import generate_dataset
    from .resolve import resolve_dataset,controlled_parse
    from .annotation import export_tasks,merge
    from .audit import audit_dataset
    from .unlearning import run_unlearning
    from .report import reports
    freeze_run(cfg)
    for d in cfg['datasets']:
        prepare_dataset(cfg,d);prepare_scenarios(cfg,d);generate_dataset(cfg,d);resolve_dataset(cfg,d);audit_dataset(cfg,d)
    export_tasks(cfg)
    for reviewer in cfg['annotation']['reviewers']:
        tasks=read_jsonl(root(cfg,'annotation',reviewer,'tasks.jsonl'))
        labels=[{'annotation_id':t['annotation_id'],'plan':controlled_parse(t['request'],t['kind']).to_dict(),'source':'SYNTHETIC_SMOKE_FIXTURE_NOT_HUMAN'} for t in tasks]
        write_jsonl(root(cfg,'annotation',reviewer,'labels.jsonl'),labels)
    merge(cfg);run_unlearning(cfg);reports(cfg)
    atomic_json(root(cfg,'SMOKE_NOTICE.json'),{'results':'SYNTHETIC_SMOKE_ONLY_NOT_RESEARCH','human_annotation_performed':False,'LLM_called':False,'upstream_method_executed':False,'device':cfg['device']})
    print('Smoke workflow completed. These outputs are NOT paper evidence.')
