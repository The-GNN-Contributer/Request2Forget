from __future__ import annotations
import random
from collections import defaultdict
from .common import digest, ordered, root, write_jsonl
from .data import records, build_db
from .semantics import Plan, independently_checked_targets


def make_plan(family, owner_rows, rng):
    seed = rng.choice(owner_rows)
    year = seed['date'][:4]
    p = Plan(preserve_account=True, preserve_items=True)
    if family == 'all': pass
    elif family == 'year': p.date_from, p.date_to = year+'-01-01', year+'-12-31'
    elif family == 'item': p.items=[seed['item_name']]
    elif family == 'item_year':
        p.items=[seed['item_name']]; p.date_from, p.date_to=year+'-01-01',year+'-12-31'
    elif family == 'interval':
        a,b=sorted([seed['date'],rng.choice(owner_rows)['date']]); p.date_from,p.date_to=a,b
    elif family == 'exclude_item':
        p.exclude_items=[seed['item_name']]
        if rng.random()<.5: p.date_from,p.date_to=year+'-01-01',year+'-12-31'
    elif family == 'category':
        if not seed['categories']: return None
        p.category=rng.choice(seed['categories'])
    elif family == 'rating':
        if rng.random()<.5: p.rating_min=seed['rating']
        else: p.rating_max=seed['rating']
    else: raise ValueError(family)
    return p


def prepare_scenarios(cfg, dataset):
    rows=records(cfg,dataset); by_owner=defaultdict(list)
    for r in rows: by_owner[r['owner']].append(r)
    owner_order=ordered(by_owner,cfg['seed']+10)
    dev_count=max(1,round(len(owner_order)*.2))
    groups={'development':owner_order[:dev_count],'test':owner_order[dev_count:]}
    if not groups['test']: raise ValueError('At least two requester accounts are needed')
    sc=cfg['scenarios']; counts={'development':sc['development_per_dataset'], 'test':sc['total_per_dataset']-sc['development_per_dataset']}
    result=[]; seen=set(); rng=random.Random(cfg['seed']); con=build_db(rows)
    try:
        for split, count in counts.items():
            made=0; attempts=0
            while made<count and attempts<count*1000:
                attempts+=1
                owner=rng.choice(groups[split]); family=sc['families'][made%len(sc['families'])]
                p=make_plan(family,by_owner[owner],rng)
                if p is None: continue
                key=digest([dataset,owner,p.semantic()])
                if key in seen: continue
                target=independently_checked_targets(rows,p,owner,con)
                if len(target)<sc.get('min_targets',1): continue
                seen.add(key); made+=1
                result.append(dict(scenario_id=key,dataset=dataset,split=split,family=family,
                    requester=owner,kind=by_owner[owner][0]['kind'],plan=p.to_dict(),target_ids=target,
                    target_size=len(target),complexity=sum(bool(v) for k,v in p.semantic().items() if k in ['items','exclude_items','date_from','date_to','rating_min','rating_max','category'])))
            if made<count:
                raise ValueError(f'{dataset}: only {made}/{count} distinct {split} scenarios. Increase graph sampling limits or reduce scenario count in a NEW run.')
    finally: con.close()
    write_jsonl(root(cfg,'private',dataset,'scenarios.jsonl'),result)


def canonical_text(plan: Plan, kind: str) -> str:
    parts=[f'Delete all my {kind}s']
    if plan.owner=='all': parts=[f'Delete all {kind}s from all users']
    if plan.items: parts.append('for '+ ' or '.join('"'+s+'"' for s in plan.items))
    if plan.exclude_items: parts.append('except those for '+ ' or '.join('"'+s+'"' for s in plan.exclude_items))
    if plan.date_from: parts.append('on or after '+plan.date_from)
    if plan.date_to: parts.append('on or before '+plan.date_to)
    if plan.category: parts.append('in the category "'+plan.category+'"')
    if plan.rating_min is not None: parts.append(f'with a score of at least {plan.rating_min:g}')
    if plan.rating_max is not None: parts.append(f'with a score of at most {plan.rating_max:g}')
    text=' '.join(parts)+'.'
    if plan.preserve_account: text+=' Keep my account.'
    if plan.preserve_items: text+=' Keep the business records.' if kind=='review' else ' Keep the movie records.'
    return text
