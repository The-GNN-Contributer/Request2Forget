from __future__ import annotations
import copy
import json
import time
import traceback
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from .common import atomic_json,digest,file_hash,file_lock,ordered,read_json,read_jsonl,root,safe_float,set_seed,require_gpu
from .data import records
from .graph import make_bundle,negative_pool,deletion_data,train_original,embeddings
from .metrics import auc
from .semantics import Plan
from .upstream_trainers import make_model,source_update


def selected_cases(cfg,dataset):
    path=root(cfg,'annotation','gold.jsonl')
    if not path.exists():raise RuntimeError('Human annotation and adjudication must be complete before paper unlearning experiments.')
    gold={h['request_id']:h for h in read_jsonl(path) if h['dataset']==dataset and h['reference_status']=='verified'}
    req=read_jsonl(root(cfg,'generation',dataset,'requests.jsonl'))
    scenarios={s['scenario_id']:s for s in read_jsonl(root(cfg,'private',dataset,'scenarios.jsonl'))}
    groups=defaultdict(list)
    trainids={r['record_id'] for r in records(cfg,dataset) if r['split']=='train'}
    for r in req:
        h=gold.get(r['request_id'])
        if not h or not h['target_ids']:continue
        affected=set(h['target_ids'])&trainids
        if not affected or affected==trainids:continue
        if Plan.from_dict(h['plan']).semantic()!=Plan.from_dict(scenarios[r['scenario_id']]['plan']).semantic():continue
        groups[r['variant']].append({**r,'reference_ids':h['target_ids']})
    chosen=[];used=set();target=cfg['unlearning']['cases_per_dataset']
    groups={k:ordered(v,cfg['seed']+81) for k,v in sorted(groups.items())}
    while len(chosen)<target:
        progress=False
        for v in groups:
            while groups[v] and groups[v][0]['scenario_id'] in used:groups[v].pop(0)
            if groups[v] and len(chosen)<target:
                r=groups[v].pop(0);chosen.append(r);used.add(r['scenario_id']);progress=True
        if not progress:break
    if not chosen:raise RuntimeError('No independently verified, meaning-preserving requests; do not fabricate reference sets.')
    atomic_json(root(cfg,'unlearning',dataset,'case_selection.json'),dict(requested=target,selected=len(chosen),
        policy='one meaning-preserving, human-verified request per scenario with a nonempty proper training removal; round robin generation variants; no resolver outcomes used',
        shortfall=len(chosen)<target,cases=chosen))
    if len(chosen)<target:print(f'WARNING {dataset}: only {len(chosen)}/{target} eligible annotated families. Actual N is recorded; no hidden supplementation.')
    return chosen


def features(z,edges):
    a,b=z[edges[0]],z[edges[1]];score=(a*b).sum(-1);p=score.sigmoid()
    return torch.stack([score,p,F_softplus(-score),a.norm(dim=-1),b.norm(dim=-1),(a-b).norm(dim=-1)],1).detach().cpu().numpy()


def F_softplus(x):return torch.nn.functional.softplus(x)


def shadow_attacker(cfg,bundle,backbone,seed):
    key=digest([backbone,seed]);path=root(cfg,'unlearning','shadow',digest([r['record_id'] for r in bundle.rows],12),key+'.pt')
    with file_lock(str(path)+'.lock'):
        if path.exists():
            d=torch.load(path,map_location='cpu',weights_only=False)
            attack=LogisticRegression();attack.classes_=np.array([0,1]);attack.coef_=d['coef'];attack.intercept_=d['intercept'];attack.n_features_in_=d['coef'].shape[1]
            return attack,d['validation_auc']
        members=[];nonmembers=[]
        for i in bundle.train_indices:
            r=bundle.rows[i];v=int(digest(['shadow',seed,r['owner'],r['item']],8),16)%2
            (members if v else nonmembers).append(i)
        if min(len(members),len(nonmembers))<10:raise ValueError('Too few shadow members/nonmembers')
        model=make_model(cfg,backbone,seed+500)
        model,_=train_original(cfg,bundle,model,[],seed+500,cfg['unlearning']['shadow_epochs'],train_override=members)
        removed=[bundle.rows[i]['record_id'] for i in nonmembers]
        z=embeddings(model,bundle,removed,cfg['device'])
        indices=members+nonmembers;y=np.r_[np.ones(len(members)),np.zeros(len(nonmembers))]
        X=features(z,bundle.record_edges[:,indices].to(z.device))
        attack_train=np.array([int(digest(['attacksplit',seed,bundle.rows[i]['owner'],bundle.rows[i]['item']],8),16)%5!=0 for i in indices])
        if min(len(set(y[attack_train])),len(set(y[~attack_train])))<2:raise ValueError('Invalid attack calibration split')
        attack=LogisticRegression(max_iter=1000,random_state=seed).fit(X[attack_train],y[attack_train])
        val=auc(y[~attack_train],attack.predict_proba(X[~attack_train])[:,1])
        path.parent.mkdir(parents=True,exist_ok=True)
        torch.save(dict(coef=attack.coef_,intercept=attack.intercept_,validation_auc=val),path)
        return attack,val


def original_checkpoint(cfg,bundle,dataset,backbone,seed):
    path=root(cfg,'unlearning','original',dataset,backbone,f'{seed}.pt')
    with file_lock(str(path)+'.lock'):
        model=make_model(cfg,backbone,seed)
        if path.exists():model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state'])
        else:
            start=time.perf_counter();model,losses=train_original(cfg,bundle,model,[],seed)
            path.parent.mkdir(parents=True,exist_ok=True)
            torch.save({'state':{k:v.detach().cpu() for k,v in model.state_dict().items()},'losses':losses,'seconds':time.perf_counter()-start},path)
    return model.to(cfg['device']).eval()


def cached_update(cfg,bundle,dataset,backbone,seed,original,method,remove):
    # Application IDs are retained in job metadata; operators see only training records.
    trainids={bundle.rows[i]['record_id'] for i in bundle.train_indices}
    removal=sorted(set(remove)&trainids)
    key=digest([dataset,backbone,seed,method,removal,cfg['unlearning']])
    directory=root(cfg,'unlearning','cache',key);path=directory/'result.pt'
    with file_lock(str(path)+'.lock'):
        if path.exists():return torch.load(path,map_location=cfg['device'],weights_only=False)
        set_seed(seed+1001);start=time.perf_counter()
        if method=='original':model=copy.deepcopy(original);actual=[];meta={'implementation':'unchanged full-training-graph reference'}
        elif method=='utu':model=copy.deepcopy(original);actual=removal;meta={'implementation':'explicit algorithmic edge-unlinking baseline; no parameter updates; not a call to native UtU trainer'}
        elif method=='retrain':
            model=make_model(cfg,backbone,seed);model,loss=train_original(cfg,bundle,model,removal,seed)
            actual=removal;meta={'implementation':'from original initialization with fixed training protocol','loss':loss}
        else:
            data=deletion_data(bundle,removal,cfg['device'])
            model,meta=source_update(cfg,bundle,data,original,method,backbone,directory/'upstream',experiment_seed=seed)
            actual=removal
        z=embeddings(model,bundle,actual,cfg['device'])
        result={'z':z.detach().cpu(),'seconds':time.perf_counter()-start,'training_removal_ids':removal,'metadata':meta}
        directory.mkdir(parents=True,exist_ok=True)
        torch.save({'state':{k:v.detach().cpu() for k,v in model.state_dict().items()},'training_removal_ids':removal},directory/'checkpoint.pt')
        torch.save(result,path)
        result['z']=result['z'].to(cfg['device']);return result


def score_rows(z,edges):
    with torch.no_grad():return (z[edges[0]]*z[edges[1]]).sum(-1).sigmoid().detach().cpu().numpy()


def evaluate(z,reference_z,bundle,gold,pred,cfg,attack=None,evaluation_split='test'):
    device=z.device;goldset=set(gold);predset=set(pred)
    indices=bundle.test_indices if evaluation_split=='test' else bundle.val_indices
    if len(indices)<2:raise ValueError('Too few held-out positive records')
    pos=bundle.record_edges[:,indices].to(device)
    neg=negative_pool(bundle,min(cfg['unlearning']['evaluation_negatives'],len(indices)),cfg['seed']+702).to(device)
    scores=np.r_[score_rows(z,pos),score_rows(z,neg)];labels=np.r_[np.ones(pos.shape[1]),np.zeros(neg.shape[1])]
    out={'utility_auc':auc(labels,scores),'utility_ap':safe_float(average_precision_score(labels,scores))}
    def gap(ids):
        if not ids:return None
        edges=bundle.edge_tensor(sorted(ids)).to(device)
        if edges.shape[1]==0:return None
        return float(np.mean(np.abs(score_rows(z,edges)-score_rows(reference_z,edges))))
    out['intended_score_gap_to_reference']=gap(goldset)
    out['omitted_score_gap_to_reference']=gap(goldset-predset)
    out['extra_score_gap_to_reference']=gap(predset-goldset)
    out['retained_score_gap_to_reference']=gap({r['record_id'] for r in bundle.rows}-goldset)
    out['intended_attack_auc']=None;out['intended_attack_mean']=None
    if attack is not None:
        training_ids={bundle.rows[i]['record_id'] for i in bundle.train_indices}
        pair_records=defaultdict(set)
        for i in bundle.train_indices:
            rr=bundle.rows[i];pair_records[(rr['owner'],rr['item'])].add(rr['record_id'])
        g=[];partial_pairs=0
        for pair,rids in pair_records.items():
            if not rids&goldset:continue
            if rids<=goldset:g.append(sorted(rids)[0])
            else:partial_pairs+=1
        g=sorted(g)
        out['attack_unit']='fully_requested_logical_pair'
        out['partially_requested_parallel_pairs_excluded_from_attack']=partial_pairs
        owners={bundle.rows[bundle.record_index[i]]['owner'] for i in g}
        controls=[bundle.rows[i]['record_id'] for i in bundle.test_indices if bundle.rows[i]['owner'] in owners]
        if len(controls)<max(2,len(g)):controls=[bundle.rows[i]['record_id'] for i in bundle.test_indices]
        controls=ordered(controls,cfg['seed']+703)[:max(2,len(g))]
        if g:
            s=attack.predict_proba(features(z,bundle.edge_tensor(g).to(device)))[:,1]
            out['intended_attack_mean']=float(np.mean(s))
            if len(g)>=2 and len(controls)>=2:
                t=attack.predict_proba(features(z,bundle.edge_tensor(controls).to(device)))[:,1]
                out['intended_attack_auc']=auc(np.r_[np.ones(len(s)),np.zeros(len(t))],np.r_[s,t])
        out['attack_positive_count']=len(g);out['attack_control_count']=len(controls)
    return out


def run_unlearning(cfg,shard='0/1',datasets=None):
    shardid,nshards=map(int,shard.split('/'))
    if not 0<=shardid<nshards:raise ValueError('Shard must be index/count, starting at zero')
    require_gpu(cfg['device']);u=cfg['unlearning']
    annotation_path=root(cfg,'annotation','gold.jsonl')
    if not annotation_path.exists():raise RuntimeError('Complete human annotations before unlearning')
    inputs={'annotation_gold':file_hash(annotation_path)}
    tune_path=root(cfg,'tuning','selected.json')
    if tune_path.exists():inputs['tuning']=file_hash(tune_path)
    lock=root(cfg,'unlearning','analysis_inputs.lock.json')
    if lock.exists() and read_json(lock)!=inputs:raise RuntimeError('Annotations/tuning changed after downstream evaluation started; use a new run')
    if not lock.exists():atomic_json(lock,inputs)
    for dataset in (list(cfg['datasets']) if datasets is None else datasets):
        bundle=make_bundle(records(cfg,dataset),cfg);cases=selected_cases(cfg,dataset)
        predictions=read_jsonl(root(cfg,'resolution',dataset,'predictions.jsonl'))
        grouped=defaultdict(list)
        for p in predictions:grouped[p['request_id']].append(p)
        for backbone in u['backbones']:
            for seed in u['seeds']:
                original=original_checkpoint(cfg,bundle,dataset,backbone,seed)
                attack,attack_auc=(None,None)
                if u.get('shadow_attack'):attack,attack_auc=shadow_attacker(cfg,bundle,backbone,seed)
                for case in cases:
                    if int(digest([dataset,case['request_id']],8),16)%nshards!=shardid:continue
                    gold=case['reference_ids']
                    ref=cached_update(cfg,bundle,dataset,backbone,seed,original,'retrain',gold)['z'].to(cfg['device'])
                    gold_train=sum(r in {bundle.rows[i]['record_id'] for i in bundle.train_indices} for r in gold)
                    all_train=[bundle.rows[i]['record_id'] for i in bundle.train_indices]
                    random_ids=ordered(all_train,seed+int(digest(case['request_id'],6),16))[:gold_train]
                    target_sets=[('reference','reference','none',gold,'resolved'),('random_size_matched','random','none',random_ids,'resolved')]
                    target_sets += [('predicted',p['system'],p['resolver_model'],p['target_ids'],p['status']) for p in grouped[case['request_id']]]
                    target_sets.append(('unchanged','none','none',[],'resolved'))
                    for target_source,system,alias,pred,status in target_sets:
                        methods=['original'] if target_source=='unchanged' else u['methods']
                        for method in methods:
                            if method=='inpo' and backbone!='gcn':continue
                            key=digest([case['request_id'],backbone,seed,target_source,system,alias,method])
                            path=root(cfg,'unlearning','jobs',key+'.json')
                            if path.exists() and read_json(path).get('status') in {'ok','unresolved_no_execution'}:continue
                            entry=dict(dataset=dataset,scenario_id=case['scenario_id'],request_id=case['request_id'],variant=case['variant'],
                                backbone=backbone,seed=seed,method=method,target_source=target_source,system=system,resolver_model=alias,
                                application_reference_count=len(gold),application_predicted_count=len(pred),reference_training_count=gold_train,
                                shadow_validation_auc=attack_auc)
                            if status not in {'resolved','no_match'}:
                                atomic_json(path,{**entry,'status':'unresolved_no_execution'});continue
                            try:
                                from .tuning import method_config
                                run_cfg=method_config(cfg,dataset,backbone,method)
                                update=cached_update(run_cfg,bundle,dataset,backbone,seed,original,method,pred)
                                z=update['z'].to(cfg['device'])
                                metrics=evaluate(z,ref,bundle,gold,pred,cfg,attack)
                                entry.update(status='ok',seconds=update['seconds'],**metrics)
                            except Exception as e:
                                entry.update(status='failed',error=repr(e),traceback=traceback.format_exc())
                            atomic_json(path,entry)
                del original
                if torch.cuda.is_available():torch.cuda.empty_cache()


def pretrain_dataset(cfg, dataset):
    require_gpu(cfg['device'])
    if dataset not in cfg['datasets']:
        raise ValueError(f'Unknown dataset: {dataset}')
    bundle = make_bundle(records(cfg, dataset), cfg)
    completed = []
    for backbone in cfg['unlearning']['backbones']:
        for seed in cfg['unlearning']['seeds']:
            path = root(cfg, 'unlearning', 'original', dataset, backbone, f'{seed}.pt')
            reused = path.exists()
            print(f'Original model: {dataset} / {backbone} / seed {seed}'
                  + (' (cached)' if reused else ''), flush=True)
            model = original_checkpoint(cfg, bundle, dataset, backbone, seed)
            completed.append({'dataset': dataset, 'backbone': backbone, 'seed': seed,
                              'checkpoint': str(path), 'reused': reused})
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    atomic_json(root(cfg, 'training', dataset, 'summary.json'), completed)
    return completed
