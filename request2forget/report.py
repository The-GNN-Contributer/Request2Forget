from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path
import pandas as pd
from .common import atomic_json,read_jsonl,root,write_jsonl
from .metrics import set_metrics,cluster_interval
from .semantics import Plan


def summarize(rows,groupkeys,values,cfg):
    groups=defaultdict(list)
    for r in rows:groups[tuple(r.get(k) for k in groupkeys)].append(r)
    out=[]
    for g,rs in sorted(groups.items(),key=lambda x:str(x[0])):
        entry=dict(zip(groupkeys,g))
        for key in values:
            v=cluster_interval(rs,key,samples=cfg['statistics']['bootstrap_samples'])
            for stat,value in v.items():entry[f'{key}_{stat}']=value
        out.append(entry)
    return out


def save_table(cfg,name,rows):
    out=root(cfg,'reports');out.mkdir(parents=True,exist_ok=True)
    frame=pd.DataFrame(rows);frame.to_csv(out/(name+'.csv'),index=False)
    (out/(name+'.tex')).write_text(frame.to_latex(index=False,float_format='%.4f',escape=True),encoding='utf8')


def reports(cfg):
    human_path=root(cfg,'annotation','gold.jsonl')
    humans={r['request_id']:r for r in read_jsonl(human_path)} if human_path.exists() else {}
    generated=[];mapped=[];e2e=[];equivalent=[];audit=[];abstention=[]
    for d in cfg['datasets']:
        scenarios={s['scenario_id']:s for s in read_jsonl(root(cfg,'private',d,'scenarios.jsonl'))}
        req={r['request_id']:r for r in read_jsonl(root(cfg,'generation',d,'requests.jsonl'))}
        preds=read_jsonl(root(cfg,'resolution',d,'predictions.jsonl'))
        for r in req.values():
            if r['request_id'] not in humans:continue
            h=humans[r['request_id']];s=scenarios[r['scenario_id']]
            p=Plan.from_dict(h['plan']);true=Plan.from_dict(s['plan'])
            semantic=p.semantic()==true.semantic()
            sp,st=p.semantic(),true.semantic()
            for keep in ['preserve_account','preserve_items']:sp.pop(keep);st.pop(keep)
            selection_conditions_match=sp==st
            generated.append(dict(dataset=d,scenario_id=s['scenario_id'],variant=r['variant'],request_id=r['request_id'],
                semantic_fidelity=float(semantic),selection_conditions_fidelity=float(selection_conditions_match),ambiguous=float(h['reference_status']!='verified'),
                target_fidelity=float(h['target_ids']==s['target_ids']) if h['target_ids'] is not None else 0.))
        pairgroups=defaultdict(list)
        for p in preds:
            if p['split']!='test':continue
            r=req[p['request_id']];s=scenarios[p['scenario_id']]
            base={k:p[k] for k in ['dataset','scenario_id','request_id','variant','system','resolver_model']}
            e2e.append({**base,**set_metrics(s['target_ids'],p['target_ids'],p['status'])})
            h=humans.get(p['request_id'])
            if h and h['reference_status']!='verified':
                abstention.append({**base,'appropriate_abstention':float(p['status'] not in {'resolved','no_match'}),'unsafe_forced_execution':float(p['status'] in {'resolved','no_match'})})
            if h and h['reference_status']=='verified':
                extra=set(p['target_ids'])-set(h['target_ids'])
                plan=p.get('plan') or {}
                preserve=float((h['plan'].get('preserve_account') is True and plan.get('operation')=='delete_account') or (h['plan'].get('preserve_items') is True and plan.get('preserve_items') is False))
                mapped.append({**base,**set_metrics(h['target_ids'],p['target_ids'],p['status']),
                    'proposed_preservation_violation':preserve})
                key=(s['scenario_id'],p['system'],p['resolver_model'],json.dumps(Plan.from_dict(h['plan']).semantic(),sort_keys=True))
                pairgroups[key].append(p)
        for (sid,system,alias,_),ps in pairgroups.items():
            if len(ps)<2:continue
            total=equal=executed_pairs=equal_executed=both_correct=0
            for i,a in enumerate(ps):
                for b in ps[i+1:]:
                    total+=1;equal+=int(set(a['target_ids'])==set(b['target_ids']) and a['status']==b['status'])
                    if a['status'] in {'resolved','no_match'} and b['status'] in {'resolved','no_match'}:
                        executed_pairs+=1
                        equal_executed+=int(set(a['target_ids'])==set(b['target_ids']))
                        both_correct+=int(set(a['target_ids'])==set(humans[a['request_id']]['target_ids']) and set(b['target_ids'])==set(humans[b['request_id']]['target_ids']))
            equivalent.append(dict(dataset=d,scenario_id=sid,system=system,resolver_model=alias,equivalent_output_agreement=equal/total,pairs=total,
                executable_pair_coverage=executed_pairs/total,
                executable_pair_agreement=(equal_executed/executed_pairs if executed_pairs else None),
                both_correct_pair_rate=both_correct/total))
        ap=root(cfg,'audit',d,'results.jsonl')
        if ap.exists():audit+=read_jsonl(ap)
    write_jsonl(root(cfg,'reports','generation_rows.jsonl'),generated)
    write_jsonl(root(cfg,'reports','resolution_rows.jsonl'),mapped)
    write_jsonl(root(cfg,'reports','end_to_end_rows.jsonl'),e2e)
    save_table(cfg,'generation',summarize(generated,['dataset','variant'],['semantic_fidelity','selection_conditions_fidelity','target_fidelity','ambiguous'],cfg))
    values=['exact_set','precision','recall','missing','extra','coverage']
    save_table(cfg,'resolution',summarize(mapped,['dataset','variant','system','resolver_model'],values+['proposed_preservation_violation'],cfg))
    save_table(cfg,'end_to_end',summarize(e2e,['dataset','variant','system','resolver_model'],values,cfg))
    save_table(cfg,'ambiguity_handling',summarize(abstention,['dataset','system','resolver_model'],['appropriate_abstention','unsafe_forced_execution'],cfg))
    save_table(cfg,'equivalent_requests',summarize(equivalent,['dataset','system','resolver_model'],['equivalent_output_agreement','executable_pair_coverage','executable_pair_agreement','both_correct_pair_rate'],cfg))
    save_table(cfg,'graph_interventions',summarize(audit,['dataset','system','resolver_model','intervention'],values,cfg))
    # Paired effect of the checks using the SAME cached interpreted plan.
    paired=defaultdict(dict)
    for r in mapped:
        if r['system'] in {'scope','scope_unchecked'}:paired[(r['dataset'],r['request_id'],r['resolver_model'])][r['system']]=r
    effects=[]
    for (d,rid,alias),p in paired.items():
        if len(p)!=2:continue
        a,b=p['scope'],p['scope_unchecked']
        effects.append(dict(dataset=d,request_id=rid,scenario_id=a['scenario_id'],resolver_model=alias,
            **{k+'_difference':a[k]-b[k] for k in values}))
    save_table(cfg,'validation_ablation',summarize(effects,['dataset','resolver_model'],[k+'_difference' for k in values],cfg))
    upath=root(cfg,'unlearning','jobs')
    runs=[]
    if upath.exists():
        from .common import read_json
        for path in upath.glob('*.json'):runs.append(read_json(path))
    if runs:
        save_table(cfg,'unlearning_raw',runs)
        grouped=defaultdict(list)
        for r in runs:grouped[tuple(r.get(k) for k in ['dataset','backbone','method','target_source','system','resolver_model'])].append(r)
        coverage_rows=[]
        for key,rs in grouped.items():
            counts={status:sum(x.get('status')==status for x in rs) for status in ['ok','unresolved_no_execution','failed']}
            coverage_rows.append(dict(zip(['dataset','backbone','method','target_source','system','resolver_model'],key))|counts|{'recorded_rows':len(rs),'ok_fraction':counts['ok']/len(rs)})
        save_table(cfg,'unlearning_execution_coverage',coverage_rows)
        valid=[r for r in runs if r.get('status')=='ok']
        vals=['utility_auc','utility_ap','intended_score_gap_to_reference','omitted_score_gap_to_reference','extra_score_gap_to_reference','intended_attack_auc','intended_attack_mean','seconds']
        save_table(cfg,'unlearning',summarize(valid,['dataset','backbone','method','target_source','system','resolver_model'],vals,cfg))
        failures=[r for r in runs if r.get('status')!='ok']
        save_table(cfg,'unlearning_failures',failures)
    atomic_json(root(cfg,'reports','coverage.json'),{'annotation_complete':bool(humans),'generation_annotated':len(generated),'resolved_reference_comparisons':len(mapped),
        'end_to_end_comparisons':len(e2e),'unlearning_jobs_recorded':len(runs),
        'warning':'Empty tables are missing evidence, not zero errors. Conditional upstream failures must be reported. Results are not proof of erasure or real-user representativeness.'})
