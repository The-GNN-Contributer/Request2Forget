"""Blinded 300-request, two-reviewer semantic audit and explicit adjudication."""
from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.metrics import cohen_kappa_score
from .common import atomic_json,digest,ordered,read_jsonl,root,write_jsonl,safe_float
from .data import records
from .semantics import Plan,independently_checked_targets


def stratified_families(scenarios,n,seed):
    buckets=defaultdict(list)
    for s in scenarios:
        size='1' if s['target_size']==1 else ('2-5' if s['target_size']<=5 else ('6-20' if s['target_size']<=20 else '21+'))
        buckets[(s['family'],size)].append(s)
    buckets={k:ordered(v,seed) for k,v in sorted(buckets.items())}
    selected=[]
    while len(selected)<n:
        progress=False
        for key in ordered(list(buckets),seed):
            if buckets[key] and len(selected)<n:selected.append(buckets[key].pop());progress=True
        if not progress:break
    if len(selected)<n:raise ValueError(f'Only {len(selected)} eligible scenario families, need {n}')
    return selected


def export_tasks(cfg):
    tasks=[]; mapping=[]
    for dataset in cfg['datasets']:
        scenarios=[s for s in read_jsonl(root(cfg,'private',dataset,'scenarios.jsonl')) if s['split']=='test']
        selected=stratified_families(scenarios,cfg['annotation']['families_per_dataset'],cfg['seed']+22)
        selected_ids={s['scenario_id'] for s in selected}
        requests=[r for r in read_jsonl(root(cfg,'generation',dataset,'requests.jsonl')) if r['scenario_id'] in selected_ids]
        groups=defaultdict(list)
        for r in requests:groups[r['scenario_id']].append(r)
        if any(len(v)!=cfg['annotation']['variant_count'] for v in groups.values()):raise ValueError('Every sampled family must include all variants')
        for r in requests:
            aid=digest(['blind',cfg['seed'],r['request_id']],20)
            tasks.append(dict(annotation_id=aid,dataset=dataset,request=r['text'],kind=r['kind'],
                              context={'authenticated_requester':r['requester'],'scope':'All records in the declared application graph; not only training records.'}))
            mapping.append(dict(annotation_id=aid,request_id=r['request_id'],scenario_id=r['scenario_id'],dataset=dataset))
        catalog=sorted({r['item_name'] for r in records(cfg,dataset)})
        atomic_json(root(cfg,'annotation','catalogs',dataset+'.json'),catalog)
    write_jsonl(root(cfg,'private','annotation_key.jsonl'),mapping)
    for i,reviewer in enumerate(cfg['annotation']['reviewers']):
        write_jsonl(root(cfg,'annotation',reviewer,'tasks.jsonl'),ordered(tasks,cfg['seed']+40+i))
    atomic_json(root(cfg,'annotation','status.json'),dict(unique_requests=len(tasks),judgments_required=2*len(tasks),status='awaiting_humans',
        instruction='Both annotators assess the same requests independently. Do not copy labels or inspect private/.'))


def read_labels(path):
    if not Path(path).exists():raise FileNotFoundError(f'Annotations missing: {path}. No synthetic or LLM labels are substituted.')
    rows=read_jsonl(path); result={}
    for row in rows:
        aid=row['annotation_id']
        if aid in result:raise ValueError(f'Duplicate annotation {aid}')
        result[aid]=Plan.from_dict(row['plan'])
    return result


def merge(cfg):
    key=read_jsonl(root(cfg,'private','annotation_key.jsonl')); ids={r['annotation_id'] for r in key}
    a,b=cfg['annotation']['reviewers']
    A=read_labels(root(cfg,'annotation',a,'labels.jsonl'));B=read_labels(root(cfg,'annotation',b,'labels.jsonl'))
    if set(A)!=ids or set(B)!=ids:raise ValueError(f'Both reviewers must finish the same {len(ids)} requests. Missing A={len(ids-set(A))}, B={len(ids-set(B))}.')
    tasks={r['annotation_id']:r for r in read_jsonl(root(cfg,'annotation',a,'tasks.jsonl'))}
    conflicts=[]; agreed={}
    fields=[k for k in Plan.__dataclass_fields__ if k not in ['evidence','note']]
    field_results={}
    for field in fields:
        av=[json.dumps(A[i].semantic()[field],sort_keys=True) for i in sorted(ids)]
        bv=[json.dumps(B[i].semantic()[field],sort_keys=True) for i in sorted(ids)]
        kappa=None if len(set(av+bv))<2 else safe_float(cohen_kappa_score(av,bv))
        field_results[field]={'agreement':float(np.mean(np.array(av)==np.array(bv))),'cohen_kappa':kappa}
    for aid in sorted(ids):
        if A[aid].semantic()==B[aid].semantic():agreed[aid]=A[aid]
        else:conflicts.append({**tasks[aid],'reviewer_A':A[aid].to_dict(),'reviewer_B':B[aid].to_dict()})
    write_jsonl(root(cfg,'annotation','adjudication','tasks.jsonl'),conflicts)
    atomic_json(root(cfg,'annotation','agreement.json'),dict(n=len(ids),exact_semantic_agreement=(len(ids)-len(conflicts))/len(ids),
        fields=field_results,conflicts=len(conflicts),computed_before_adjudication=True))
    adjudication=root(cfg,'annotation','adjudication','labels.jsonl')
    if conflicts:
        if not adjudication.exists():
            print(f'{len(conflicts)} disagreements. Run annotation UI for reviewer adjudication, then merge again.');return False
        C=read_labels(adjudication)
        if set(C)!={c['annotation_id'] for c in conflicts}:raise ValueError('Finish all and only the exported adjudication tasks')
        agreed.update(C)
    registry={d:records(cfg,d) for d in cfg['datasets']}; gold=[]
    for k in key:
        p=agreed[k['annotation_id']];task=tasks[k['annotation_id']]
        try:
            target=independently_checked_targets(registry[k['dataset']],p,task['context']['authenticated_requester'])
            status='verified'
        except ValueError as e:
            target=None;status='ambiguous_or_unsupported'
        gold.append({**k,'plan':p.to_dict(),'target_ids':target,'reference_status':status,'source':'two_independent_humans_plus_adjudication' if cfg.get('paper_mode') else 'synthetic_fixture_not_human'})
    write_jsonl(root(cfg,'annotation','gold.jsonl'),gold)
    atomic_json(root(cfg,'annotation','status.json'),dict(unique_requests=len(ids),judgments_required=2*len(ids),status='complete',
        resolved=sum(g['reference_status']=='verified' for g in gold),ambiguous_or_unsupported=sum(g['reference_status']!='verified' for g in gold)))
    return True
