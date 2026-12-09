"""Controlled graph interventions. Modified records are synthetic and separately labelled."""
from __future__ import annotations
import copy
from collections import defaultdict
from .common import atomic_json,digest,ordered,read_json,read_jsonl,root,write_jsonl
from .data import records
from .annotation import stratified_families
from .semantics import Plan,independently_checked_targets
from .metrics import set_metrics
from .resolve import Catalog,OriginalResolver,resolve_one
from .llm import LocalLLM


def perturb(rows,scenario,mode,count=20):
    p=Plan.from_dict(scenario['plan']);targets=set(scenario['target_ids'])
    base=next(r for r in rows if r['record_id'] in targets)
    additions=[]
    for i in range(1 if mode=='matching_addition' else count):
        r=copy.deepcopy(base);r['record_id']=f"COUNTERFACTUAL:{scenario['scenario_id']}:{mode}:{i}"
        if mode=='irrelevant_owner':r['owner']='COUNTERFACTUAL_OTHER_ACCOUNT'
        elif mode=='matching_addition':pass
        elif mode=='larger_matching_set':pass
        else:raise ValueError(mode)
        additions.append(r)
    return rows+additions


def audit_dataset(cfg,dataset):
    rows=records(cfg,dataset);requests=read_jsonl(root(cfg,'generation',dataset,'requests.jsonl'))
    scenarios=[s for s in read_jsonl(root(cfg,'private',dataset,'scenarios.jsonl')) if s['split']=='test']
    selected=stratified_families(scenarios,cfg['audit']['families_per_dataset'],cfg['seed']+65)
    byfamily=defaultdict(list)
    for r in requests:byfamily[r['scenario_id']].append(r)
    # One predetermined wording per scenario, cycling construction methods independently of errors.
    cases=[(s,ordered(byfamily[s['scenario_id']],cfg['seed']+66)[0]) for s in selected]
    systems=cfg['resolution']['systems'];output=[]
    methods=[('text2forget','native')] if 'text2forget' in systems else []
    if 'controlled' in systems:methods.append(('controlled','smoke'))
    methods += [(s,a) for a in cfg['models'] for s in systems if s not in {'text2forget','controlled'}]
    active_alias=None;llm=None
    try:
        for system,alias in methods:
            if alias not in {'native','smoke'} and alias!=active_alias:
                if llm:llm.close()
                llm=LocalLLM(cfg,alias);active_alias=alias
            for scenario,request in cases:
                for mode in ['irrelevant_owner','matching_addition','larger_matching_set']:
                    key=digest([dataset,scenario['scenario_id'],request['request_id'],system,alias,mode])
                    path=root(cfg,'audit',dataset,'jobs',key+'.json')
                    if path.exists():output.append(read_json(path));continue
                    augmented=perturb(rows,scenario,mode,cfg['audit']['distractor_count'])
                    gold=independently_checked_targets(augmented,Plan.from_dict(scenario['plan']),scenario['requester'])
                    req={**request,'request_id':key}
                    original=OriginalResolver(cfg,augmented) if system=='text2forget' else None
                    result=resolve_one(cfg,augmented,req,system,llm,Catalog(augmented,cfg['llm']['entity_candidates']),original)
                    entry=dict(dataset=dataset,scenario_id=scenario['scenario_id'],request_id=request['request_id'],variant=request['variant'],
                        system=system,resolver_model=alias,intervention=mode,reference_kind='originating_specification_not_unchecked_sentence_gold',
                        **set_metrics(gold,result['target_ids'],result['status']),status=result['status'],target_ids=result['target_ids'],reference_ids=gold)
                    atomic_json(path,entry);output.append(entry)
                    del original
    finally:
        if llm:llm.close()
    write_jsonl(root(cfg,'audit',dataset,'results.jsonl'),output)
