from __future__ import annotations
import copy
import itertools
import numpy as np
from .common import atomic_json,read_json,read_jsonl,root
from .data import records
from .graph import make_bundle
from .annotation import stratified_families


def method_config(cfg,dataset,backbone,method):
    path=root(cfg,'tuning','selected.json')
    result=copy.deepcopy(cfg)
    if path.exists():
        selected=read_json(path).get('|'.join([dataset,backbone,method]))
        if selected:
            result['unlearning']['unlearning_epochs']=selected['epochs']
            result['unlearning']['unlearning_lr']=selected['lr']
    return result


def tune(cfg,datasets=None):
    from .unlearning import cached_update,original_checkpoint,evaluate
    settings=cfg.get('tuning',{})
    if not settings.get('enabled'):return
    path=root(cfg,'tuning','selected.json')
    selected=read_json(path) if path.exists() else {}
    grid_path=root(cfg,'tuning','grid_results.json')
    all_results=read_json(grid_path) if grid_path.exists() else []
    chosen=list(cfg['datasets']) if datasets is None else list(datasets)
    if any(d not in cfg['datasets'] for d in chosen):raise ValueError('Unknown tuning dataset')
    required=['|'.join([d,b,m]) for d in chosen for b in cfg['unlearning']['backbones'] for m in cfg['unlearning']['methods'] if m not in {'utu','retrain'} and not (m=='inpo' and b!='gcn')]
    if all(k in selected for k in required):return
    if root(cfg,'unlearning','analysis_inputs.lock.json').exists():raise RuntimeError('Cannot change tuning after downstream evaluation has started; use a new run')
    for dataset in chosen:
        bundle=make_bundle(records(cfg,dataset),cfg)
        sc=[s for s in read_jsonl(root(cfg,'private',dataset,'scenarios.jsonl')) if s['split']=='development']
        cases=stratified_families(sc,settings['scenarios_per_dataset'],cfg['seed']+981)
        seed=cfg['unlearning']['seeds'][0]
        for backbone in cfg['unlearning']['backbones']:
            original=original_checkpoint(cfg,bundle,dataset,backbone,seed)
            refs={s['scenario_id']:cached_update(cfg,bundle,dataset,backbone,seed,original,'retrain',s['target_ids'])['z'].to(cfg['device']) for s in cases}
            for method in cfg['unlearning']['methods']:
                if method in {'utu','retrain'} or (method=='inpo' and backbone!='gcn'):continue
                key='|'.join([dataset,backbone,method])
                if key in selected:continue
                candidates=[]
                for lr,epochs in itertools.product(settings['learning_rates'],settings['epochs']):
                    trial=copy.deepcopy(cfg);trial['unlearning']['unlearning_lr']=lr;trial['unlearning']['unlearning_epochs']=epochs
                    losses=[];errors=[]
                    for s in cases:
                        try:
                            z=cached_update(trial,bundle,dataset,backbone,seed,original,method,s['target_ids'])['z'].to(cfg['device'])
                            ref=refs[s['scenario_id']]
                            m=evaluate(z,ref,bundle,s['target_ids'],s['target_ids'],cfg,evaluation_split='val')
                            reference_m=evaluate(ref,ref,bundle,s['target_ids'],s['target_ids'],cfg,evaluation_split='val')
                            losses.append(abs(m['utility_auc']-reference_m['utility_auc'])+m['intended_score_gap_to_reference'])
                        except Exception as e:errors.append(repr(e))
                    entry=dict(dataset=dataset,backbone=backbone,method=method,lr=lr,epochs=epochs,
                        development_scenarios=len(cases),completed=len(losses),errors=errors,
                        score=float(np.mean(losses)) if len(losses)==len(cases) else None)
                    all_results.append(entry)
                    if entry['score'] is not None:candidates.append(entry)
                if not candidates:
                    atomic_json(root(cfg,'tuning','grid_results.json'),all_results)
                    raise RuntimeError(f'All development configurations failed for {dataset}/{backbone}/{method}; inspect tuning/grid_results.json. No automatic method substitution.')
                best=min(candidates,key=lambda e:(e['score'],e['epochs'],e['lr']))
                selected[key]={'epochs':best['epochs'],'lr':best['lr'],'development_score':best['score']}
                atomic_json(grid_path,all_results)
                atomic_json(path,selected)
    atomic_json(root(cfg,'tuning','grid_results.json'),all_results)
    atomic_json(path,selected)
