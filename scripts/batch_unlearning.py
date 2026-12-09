from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import copy
import csv
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import traceback
from typing import Any

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from request2forget.common import (atomic_json, digest, file_hash, file_lock, load_config,
                              ordered, read_json, read_jsonl, root)
from request2forget.data import records
from request2forget.semantics import Plan

VERSION = '1.0.0'
EXECUTABLE = {'resolved', 'no_match'}
TERMINAL = {'ok', 'no_executable_requests', 'undefined_all_training_removed'}


def log(message: str) -> None:
    print(message, flush=True)


def csv_values(text: str, convert=str) -> list:
    values = [convert(x.strip()) for x in text.split(',') if x.strip()]
    if len(values) != len(set(values)):
        raise ValueError('Repeated option values are not allowed.')
    return values


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['plan', 'run', 'status', 'report'])
    p.add_argument('track', choices=['human', 'large', 'fractions'])
    p.add_argument('--config', default='configs/windows_corrected.yaml')
    p.add_argument('--dataset', default='all')
    p.add_argument('--sizes', default=None, help='Default: 5,10,20 for human; 50,100,200,500 for large.')
    p.add_argument('--fractions', default='0.05,0.10,0.20,0.40')
    p.add_argument('--draws', type=int, default=3, help='Independent seeded orderings; all configured model seeds are crossed with each.')
    p.add_argument('--variants', default='template,qwen_direct,mistral_direct',
                   help='Large/fractions generation arms. Use all to include both paraphrase arms too.')
    p.add_argument('--systems', default='text2forget,scope',
                   help='Both configured LLM interpreters are used for scope. Use all to include SQL/unchecked.')
    p.add_argument('--tag', default=None, help='New directory name for a different batch protocol.')
    p.add_argument('--shard', default='0/1', help='Optional batch-level shard index/count.')
    return p


def load_existing(config_file: str) -> dict:
    settings = PROJECT / 'workflow.local.json'
    if settings.exists():
        local = read_json(settings)
        if local.get('yelp_dir'):
            os.environ['YELP_DIR'] = str(local['yelp_dir'])
    cfg = load_config(config_file)
    for name in ['config.lock.json', 'code.lock.json']:
        if not root(cfg, name).exists():
            raise RuntimeError(f'Missing {name}; use an already prepared experiment, not a new run.')
    clean = {k: v for k, v in cfg.items() if k != '_config_file'}
    if clean != read_json(root(cfg, 'config.lock.json')):
        raise RuntimeError('The supplied configuration does not match the frozen run. Do not delete locks.')
    import request2forget.common
    code_dir = Path(request2forget.common.__file__).parent
    code = {p.name: file_hash(p) for p in code_dir.glob('*.py')}
    if code != read_json(root(cfg, 'code.lock.json')):
        raise RuntimeError('Core source differs from the run lock. This add-on requires NO core edits.')
    status = root(cfg, 'annotation', 'status.json')
    gold = root(cfg, 'annotation', 'gold.jsonl')
    if not gold.exists() or not status.exists() or read_json(status).get('status') != 'complete':
        raise RuntimeError('Merge both reviewers and complete adjudication before planning batch evaluation.')
    prior = root(cfg, 'unlearning', 'analysis_inputs.lock.json')
    inputs = {'annotation_gold': file_hash(gold)}
    tune = root(cfg, 'tuning', 'selected.json')
    if tune.exists():
        inputs['tuning'] = file_hash(tune)
    if prior.exists() and read_json(prior) != inputs:
        raise RuntimeError('Annotations/tuning differ from the existing single-request evaluation lock.')
    return cfg


def options(args, cfg: dict) -> dict:
    datasets = list(cfg['datasets']) if args.dataset == 'all' else [args.dataset]
    if any(d not in cfg['datasets'] for d in datasets):
        raise ValueError('Unknown dataset.')
    if args.draws < 1:
        raise ValueError('--draws must be positive.')
    sizes = csv_values(args.sizes or ('5,10,20' if args.track == 'human' else '50,100,200,500'), int)
    ratios = csv_values(args.fractions, float)
    if not sizes or any(x <= 0 for x in sizes):
        raise ValueError('Batch sizes must be positive.')
    if not ratios or any(not 0 < x < 1 for x in ratios):
        raise ValueError('Fractions must be strictly between 0 and 1.')
    variants = ['template'] + [f'{m}_{k}' for m in cfg.get('models', {}) for k in ['paraphrase', 'direct']]
    if args.variants != 'all' and args.track != 'human':
        requested = csv_values(args.variants)
        if any(v not in variants for v in requested):
            raise ValueError(f'Unknown variant; available: {variants}')
        variants = requested
    systems = list(cfg['resolution']['systems']) if args.systems == 'all' else csv_values(args.systems)
    if not systems or any(s not in cfg['resolution']['systems'] for s in systems):
        raise ValueError('A requested resolver is not configured in the completed experiment.')
    return dict(version=VERSION, track=args.track, datasets=datasets,
                sizes=sorted(sizes) if args.track != 'fractions' else [],
                fractions=sorted(ratios) if args.track == 'fractions' else [],
                draws=args.draws, variants=variants, systems=systems,
                backbones=list(cfg['unlearning']['backbones']), seeds=list(cfg['unlearning']['seeds']),
                methods=list(dict.fromkeys(['retrain'] + cfg['unlearning']['methods'])),
                seed_design='crossed: every training seed within every batch draw',
                selection='nested seeded ordering of test scenarios without replacement; never prediction-based',
                unresolved_policy='execute only resolved/no_match requests; preserve pending count and evaluate against full reference',
                random_controls='both reference-training-count and each predicted-training-count matched',
                inference_calls=0)


def resolver_keys(opts: dict, cfg: dict) -> list[tuple[str, str]]:
    keys = []
    for s in opts['systems']:
        if s == 'text2forget':
            keys.append((s, 'native'))
        elif s == 'controlled':
            if cfg.get('paper_mode'):
                raise ValueError('Controlled smoke parser is prohibited in paper mode.')
            keys.append((s, 'smoke'))
        else:
            keys.extend((s, m) for m in cfg.get('models', {}))
    if not keys:
        raise ValueError('No resolver/model comparisons selected.')
    return keys


def input_paths(cfg: dict, opts: dict) -> list[Path]:
    paths = [root(cfg, 'config.lock.json'), root(cfg, 'code.lock.json'),
             root(cfg, 'annotation', 'gold.jsonl'), root(cfg, 'annotation', 'status.json')]
    tune = root(cfg, 'tuning', 'selected.json')
    if cfg.get('tuning', {}).get('enabled') and not tune.exists():
        raise RuntimeError('Development tuning is missing. Finish the existing train command first.')
    if tune.exists():
        paths.append(tune)
        if cfg.get('tuning', {}).get('enabled'):
            selected = read_json(tune)
            for d in opts['datasets']:
                for b in opts['backbones']:
                    for m in opts['methods']:
                        if m in {'retrain', 'utu'} or (m == 'inpo' and b != 'gcn'):
                            continue
                        if '|'.join([d, b, m]) not in selected:
                            raise RuntimeError(f'Missing development tuning for {d}/{b}/{m}. No held-out retuning is done here.')
    for d in opts['datasets']:
        paths.extend([root(cfg, 'data', d, 'records.jsonl'), root(cfg, 'data', d, 'manifest.json'),
                      root(cfg, 'private', d, 'scenarios.jsonl'), root(cfg, 'generation', d, 'requests.jsonl'),
                      root(cfg, 'resolution', d, 'predictions.jsonl')])
        for b in opts['backbones']:
            for seed in opts['seeds']:
                path = root(cfg, 'unlearning', 'original', d, b, f'{seed}.pt')
                if not path.exists():
                    raise RuntimeError(f'Original checkpoint missing: {path}. Run existing train first; batch does not pretrain.')
                paths.append(path)
    for name in ['sources.lock.json', 'models.lock.json']:
        path = Path(cfg['upstream_dir']) / name
        if path.exists():
            paths.append(path)
    if any(not p.exists() for p in paths):
        raise FileNotFoundError('Incomplete input files: ' + ', '.join(str(p) for p in paths if not p.exists()))
    return paths


def fingerprint(cfg: dict, opts: dict) -> dict:
    return dict(options=opts, addon_sha256=file_hash(__file__),
                inputs={str(p.resolve()): file_hash(p) for p in input_paths(cfg, opts)},
                evidence_label='research' if cfg.get('paper_mode') else 'SYNTHETIC_SOFTWARE_TEST_NOT_HUMAN')


def build_pool(cfg: dict, opts: dict, dataset: str):
    rows = records(cfg, dataset)
    universe = {r['record_id'] for r in rows}
    train = {r['record_id'] for r in rows if r['split'] == 'train'}
    all_sc = read_jsonl(root(cfg, 'private', dataset, 'scenarios.jsonl'))
    sc = {s['scenario_id']: s for s in all_sc if s['split'] == 'test'}
    requests = read_jsonl(root(cfg, 'generation', dataset, 'requests.jsonl'))
    req = {(r['scenario_id'], r['variant']): r for r in requests if r['scenario_id'] in sc}
    if len(req) != sum(r['scenario_id'] in sc for r in requests):
        raise ValueError('Duplicate scenario/variant request rows.')
    predictions = read_jsonl(root(cfg, 'resolution', dataset, 'predictions.jsonl'))
    pred = {(p['request_id'], p['system'], p['resolver_model']): p for p in predictions}
    if len(pred) != len(predictions):
        raise ValueError('Duplicate prediction rows.')
    gold = {h['request_id']: h for h in read_jsonl(root(cfg, 'annotation', 'gold.jsonl')) if h['dataset'] == dataset}
    eligible, rejected = [], Counter()
    for sid, scenario in sorted(sc.items()):
        reference = sorted(set(scenario['target_ids']))
        if not set(reference) <= universe:
            raise ValueError('Reference contains IDs outside its graph.')
        if not set(reference) & train or train <= set(reference):
            rejected['no_proper_training_removal'] += 1
            continue
        if opts['track'] == 'human':
            candidates = []
            for (qid, variant), r in req.items():
                if qid != sid:
                    continue
                h = gold.get(r['request_id'])
                if (h and h['reference_status'] == 'verified'
                    and Plan.from_dict(h['plan']).semantic() == Plan.from_dict(scenario['plan']).semantic()):
                    if sorted(set(h['target_ids'])) != reference:
                        raise ValueError('Equal meaning has different human/scenario targets; inspect merge before proceeding.')
                    candidates.append(r)
            if not candidates:
                rejected['no_verified_meaning_preserving_version'] += 1
                continue
            r = ordered(candidates, cfg['seed'] + 404)[0]
            variants = {'human_mixed': r}
        else:
            variants = {}
            for v in opts['variants']:
                if (sid, v) not in req:
                    raise ValueError(f'Missing generated request {dataset}/{sid}/{v}; finish generation, do not silently drop it.')
                variants[v] = req[(sid, v)]
        for r in variants.values():
            for system, alias in resolver_keys(opts, cfg):
                key = (r['request_id'], system, alias)
                if key not in pred:
                    raise ValueError(f'Missing prediction {key}; finish resolution first.')
                if not set(pred[key].get('target_ids', [])) <= universe:
                    raise ValueError('Prediction contains unknown record IDs.')
        eligible.append(dict(scenario_id=sid, family=scenario['family'], requester=scenario['requester'],
                             reference_ids=reference, requests=variants))
    summary = dict(dataset=dataset, test_scenarios=len(sc), eligible_scenarios=len(eligible),
                   exclusions=dict(rejected), training_records=len(train), application_records=len(rows),
                   reference_basis='human_verified_meaning_preserving' if opts['track'] == 'human' else 'construction_specification_NOT_sentence_gold')
    return rows, train, eligible, pred, summary


def selected_prefixes(pool: list[dict], train: set, opts: dict, seed: int):
    sequence = sorted(pool, key=lambda s: (digest([seed, s['scenario_id']]), s['scenario_id']))
    for budget in (opts['fractions'] if opts['track'] == 'fractions' else opts['sizes']):
        if opts['track'] != 'fractions':
            if len(sequence) < budget:
                yield budget, [], f'Only {len(sequence)} eligible distinct scenarios; no replacement or padding.'
            else:
                yield budget, sequence[:budget], None
        else:
            required = math.ceil(budget * len(train))
            selected, union = [], set()
            for unit in sequence:
                selected.append(unit)
                union.update(set(unit['reference_ids']) & train)
                if len(union) >= required:
                    break
            if len(union) < required:
                yield budget, [], f'Threshold unreachable: max {len(union)}/{len(train)} training records. No request splitting/padding.'
            else:
                yield budget, selected, None


def pair_stats(rows: list[dict], ids: set) -> dict:
    pairs = defaultdict(set)
    for r in rows:
        if r['split'] == 'train':
            pairs[(r['owner'], r['item'])].add(r['record_id'])
    full = sum(v <= ids for v in pairs.values())
    partial = sum(bool(v & ids) and not v <= ids for v in pairs.values())
    return dict(fully_removed_logical_pairs=full, partially_removed_logical_pairs=partial,
                training_logical_pairs=len(pairs), logical_pair_removal_fraction=full / len(pairs) if pairs else None)


def union_condition(selected: list[dict], predictions: dict, variant: str, system: str, alias: str) -> dict:
    from request2forget.metrics import set_metrics
    gold = set().union(*(set(s['reference_ids']) for s in selected))
    union, per_request, pending, request_ids = set(), [], [], []
    individual = []
    for unit in selected:
        request = unit['requests'][variant]
        request_ids.append(request['request_id'])
        p = predictions[(request['request_id'], system, alias)]
        executable = p['status'] in EXECUTABLE
        targets = set(p['target_ids']) if executable else set()
        if not executable:
            pending.append(request['request_id'])
        ref = set(unit['reference_ids'])
        per_request.append(set_metrics(ref, targets, p['status']))
        individual.append((ref, targets))
        union.update(targets)
    metrics = set_metrics(gold, union, 'resolved' if len(pending) < len(selected) else 'unresolved')
    return dict(source='predicted', variant=variant, system=system, resolver_model=alias,
                ids=sorted(union), request_ids=request_ids, pending_request_ids=pending,
                all_unresolved=len(pending) == len(selected),
                request_execution_coverage=1 - len(pending) / len(selected),
                union_metrics=metrics,
                mean_individual_exact_set=sum(x['exact_set'] for x in per_request) / len(per_request),
                mean_individual_precision=sum(x['precision'] for x in per_request) / len(per_request),
                mean_individual_recall=sum(x['recall'] for x in per_request) / len(per_request),
                individual_extras_masked_by_other_requests=sum(len((p - g) & gold) for g, p in individual),
                individual_omissions_covered_by_other_predictions=sum(len((g - p) & union) for g, p in individual))


def build_case(cfg: dict, opts: dict, dataset: str, rows: list, train: set, selected: list,
               predictions: dict, draw: int, budget: float | int, selection_seed: int) -> dict:
    gold = sorted(set().union(*(set(s['reference_ids']) for s in selected)))
    case_id = digest([opts['track'], dataset, draw, budget, [s['scenario_id'] for s in selected]])
    rand = ordered(list(train), cfg['seed'] + int(digest(['batch_random', case_id], 8), 16))
    k = len(set(gold) & train)
    conditions = [dict(source='reference', variant='shared', system='reference', resolver_model='none', ids=gold),
                  dict(source='random_reference_size', variant='shared', system='random', resolver_model='none', ids=rand[:k])]
    variants = ['human_mixed'] if opts['track'] == 'human' else opts['variants']
    for variant in variants:
        for system, alias in resolver_keys(opts, cfg):
            p = union_condition(selected, predictions, variant, system, alias)
            conditions.append(p)
            if not p['all_unresolved']:
                kp = len(set(p['ids']) & train)
                conditions.append(dict(source='random_predicted_size', variant=variant, system=system,
                                       resolver_model=alias, ids=rand[:kp], matches_predicted_count=kp))
    conditions.append(dict(source='unchanged', variant='shared', system='none', resolver_model='none', ids=[]))
    for c in conditions:
        c['condition_id'] = digest([c['source'], c['variant'], c['system'], c['resolver_model']])
        c['application_count'] = len(c['ids'])
        c['training_count'] = len(set(c['ids']) & train)
        c['training_fraction'] = c['training_count'] / len(train)
        c['training_set_hash'] = digest(sorted(set(c['ids']) & train))
        c.update(pair_stats(rows, set(c['ids']) & train))
    sizes_sum = sum(len(s['reference_ids']) for s in selected)
    return dict(case_id=case_id, dataset=dataset, track=opts['track'], draw=draw, selection_seed=selection_seed,
                requested_budget=budget, batch_requests=len(selected), scenario_ids=[s['scenario_id'] for s in selected],
                requesters=len({s['requester'] for s in selected}), family_counts=dict(Counter(s['family'] for s in selected)),
                scenario_request_map=[{'scenario_id':s['scenario_id'],
                                      'requests':{v:r['request_id'] for v,r in s['requests'].items()}} for s in selected],
                reference_basis='human_verified_meaning_preserving' if opts['track'] == 'human' else 'construction_specification_NOT_sentence_gold',
                reference_ids=gold, reference_application_count=len(gold), reference_training_count=k,
                training_record_count=len(train), actual_reference_fraction=k / len(train),
                reference_training_set_hash=digest(sorted(set(gold) & train)),
                distinct_reference_sets=len({digest(s['reference_ids']) for s in selected}),
                target_count_before_deduplication=sizes_sum,
                duplicate_target_fraction=1 - len(gold) / sizes_sum if sizes_sum else 0,
                reference_valid=0 < k < len(train),
                conditions=conditions)


def methods_for(opts: dict, backbone: str, condition: dict) -> list[str]:
    if condition['source'] == 'unchanged':
        return ['original']
    return [m for m in opts['methods'] if not (m == 'inpo' and backbone != 'gcn')]


def job_key(case: dict, cond: dict, backbone: str, seed: int, method: str) -> str:
    return digest([case['case_id'], cond['condition_id'], backbone, seed, method])


def jobs_for(case: dict, opts: dict):
    if not case['reference_valid']:
        return
    for backbone in opts['backbones']:
        for seed in opts['seeds']:
            for cond in case['conditions']:
                for method in methods_for(opts, backbone, cond):
                    yield cond, backbone, seed, method


def build_plan(cfg: dict, opts: dict, out: Path) -> dict:
    signature = fingerprint(cfg, opts)
    plan_path = out / 'plan.json'
    if plan_path.exists():
        plan = read_json(plan_path)
        if plan['signature'] != signature:
            raise RuntimeError('Batch protocol, inputs, or add-on changed. Use a new --tag; do not delete an existing lock.')
        return plan
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f'{out} has partial files but no plan. Use a new --tag and retain these for diagnosis.')
    cases, skipped, pools = [], [], []
    for dataset in opts['datasets']:
        log(f'Planning {dataset}: reading saved requests, human references and predictions; no inference.')
        rows, train, pool, predictions, summary = build_pool(cfg, opts, dataset)
        pools.append(summary)
        for draw in range(opts['draws']):
            seed = cfg['seed'] + 901 + 1009 * draw
            for budget, units, reason in selected_prefixes(pool, train, opts, seed):
                if reason:
                    skipped.append(dict(dataset=dataset, draw=draw, requested_budget=budget, reason=reason))
                    continue
                case = build_case(cfg, opts, dataset, rows, train, units, predictions, draw, budget, seed)
                if not case['reference_valid']:
                    skipped.append(dict(dataset=dataset, draw=draw, requested_budget=budget,
                                        reason='Reference union removes zero/all training records; not executed.'))
                cases.append(case)
    descriptors = []
    for case in cases:
        path = out / 'cases' / (case['case_id'] + '.json')
        atomic_json(path, case)
        descriptors.append(dict(case_id=case['case_id'], dataset=case['dataset'], file=str(path.resolve()),
                                sha256=file_hash(path), expected_rows=sum(1 for _ in jobs_for(case, opts))))
    plan = dict(signature=signature, options=opts, pools=pools, skipped=skipped, cases=descriptors,
                expected_rows=sum(c['expected_rows'] for c in descriptors),
                note='Each batch starts from the original model. No sequential updates; whole requests are unioned and IDs deduplicated.',
                grouping_note='Nested budgets and overlapping draws are correlated; variant/paraphrase rows are not independent samples.')
    atomic_json(plan_path, plan)
    return plan


def read_cases(plan: dict) -> list[dict]:
    result = []
    for descriptor in plan['cases']:
        path = Path(descriptor['file'])
        if file_hash(path) != descriptor['sha256']:
            raise RuntimeError('Saved batch selection was modified.')
        result.append(read_json(path))
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in row.items()})


def plan_reports(plan: dict, out: Path) -> None:
    batches, selection = [], []
    for case in read_cases(plan):
        base = {k: case[k] for k in ['case_id','dataset','track','reference_basis','draw','requested_budget',
                'batch_requests','requesters','reference_application_count','reference_training_count',
                'training_record_count','actual_reference_fraction','reference_training_set_hash',
                'distinct_reference_sets','duplicate_target_fraction','reference_valid']}
        batches.append(base)
        for cond in case['conditions']:
            entry = {**base, **{k:v for k,v in cond.items() if k not in {'ids','request_ids','pending_request_ids','union_metrics'}}}
            entry['pending_requests'] = len(cond.get('pending_request_ids', [])) if cond['source'] == 'predicted' else None
            for k,v in cond.get('union_metrics', {}).items():
                entry['union_' + k] = v
            selection.append(entry)
    write_csv(out/'batch_plan.csv', batches)
    write_csv(out/'batch_mapping.csv', selection)
    write_csv(out/'skipped_budgets.csv', plan['skipped'])
    log(f"Plan: {len(plan['cases'])} batches; {plan['expected_rows']:,} downstream result rows before cache reuse.")
    log(f"Skipped/unreachable budgets: {len(plan['skipped'])}. Review batch_plan.csv and skipped_budgets.csv.")
    log('These are NEW target-set updates/retrains, not LLM calls. Original checkpoints and completed set-level caches are reused.')
    log(f'Output: {out}')


def score_gap(z, ref, bundle, ids) -> float | None:
    from request2forget.unlearning import score_rows
    import numpy as np
    if not ids:
        return None
    edges = bundle.edge_tensor(sorted(ids)).to(z.device)
    if not edges.shape[1]:
        return None
    return float(np.abs(score_rows(z, edges) - score_rows(ref, edges)).mean())


def retained_test_metrics(z, bundle, exclude: set, cfg: dict) -> dict:
    """Additional retained-only metric; its evaluated population is explicitly recorded.

    The existing core's utility_auc remains the SAME fixed test set across conditions.
    This supplementary metric excludes intended and selected application positives.
    """
    from request2forget.graph import negative_pool
    from request2forget.unlearning import score_rows
    from request2forget.metrics import auc
    from sklearn.metrics import average_precision_score
    import numpy as np
    indices = [i for i in bundle.test_indices if bundle.rows[i]['record_id'] not in exclude]
    out = dict(retained_test_positives=len(indices), retained_test_auc=None, retained_test_ap=None)
    if len(indices) < 2:
        return out
    pos = bundle.record_edges[:, indices].to(z.device)
    neg = negative_pool(bundle, min(cfg['unlearning']['evaluation_negatives'],len(indices)),cfg['seed']+702).to(z.device)
    scores = np.r_[score_rows(z,pos),score_rows(z,neg)]
    y = np.r_[np.ones(pos.shape[1]),np.zeros(neg.shape[1])]
    out.update(retained_test_auc=auc(y,scores),retained_test_ap=float(average_precision_score(y,scores)))
    return out


def run_plan(cfg: dict, plan: dict, out: Path, shard: str) -> None:
    import torch
    from request2forget.common import require_gpu
    from request2forget.graph import make_bundle
    from request2forget.tuning import method_config
    from request2forget.unlearning import original_checkpoint,cached_update,shadow_attacker,evaluate
    require_gpu(cfg['device'])
    si, sn = map(int, shard.split('/'))
    if not 0 <= si < sn:
        raise ValueError('Shard must be index/count, with index starting at zero.')
    all_cases = [c for c in read_cases(plan) if c['reference_valid'] and int(c['case_id'][:8],16)%sn == si]
    opts = plan['options']
    n = sum(1 for case in all_cases for _ in jobs_for(case, opts))
    count = 0
    for dataset in opts['datasets']:
        cases = [c for c in all_cases if c['dataset'] == dataset]
        if not cases:
            continue
        bundle = make_bundle(records(cfg,dataset),cfg)
        trainids = {bundle.rows[i]['record_id'] for i in bundle.train_indices}
        for backbone in opts['backbones']:
            for seed in opts['seeds']:
                original = original_checkpoint(cfg,bundle,dataset,backbone,seed)
                attack, attack_auc = (None,None)
                if cfg['unlearning'].get('shadow_attack'):
                    attack,attack_auc = shadow_attacker(cfg,bundle,backbone,seed)
                for case in cases:
                    gold = case['reference_ids']
                    log(f"Batch {dataset} / {backbone} / seed {seed} / draw {case['draw']} / "
                        f"{case['batch_requests']} requests / {case['actual_reference_fraction']:.2%} reference removal")
                    ref_result = None
                    for cond in case['conditions']:
                        ids = cond['ids']
                        for method in methods_for(opts,backbone,cond):
                            count += 1
                            path = out/'jobs'/(job_key(case,cond,backbone,seed,method)+'.json')
                            with file_lock(str(path)+'.lock'):
                                if path.exists() and read_json(path).get('status') in TERMINAL:
                                    continue
                                row = {k:case[k] for k in ['case_id','dataset','track','reference_basis','draw','requested_budget',
                                       'batch_requests','reference_application_count','reference_training_count','actual_reference_fraction',
                                       'reference_training_set_hash','distinct_reference_sets','duplicate_target_fraction']}
                                row.update({k:cond[k] for k in ['condition_id','source','variant','system','resolver_model','application_count',
                                            'training_count','training_fraction','training_set_hash','fully_removed_logical_pairs',
                                            'partially_removed_logical_pairs','logical_pair_removal_fraction']})
                                row.update(backbone=backbone,seed=seed,method=method,shadow_validation_auc=attack_auc,
                                           request_execution_coverage=cond.get('request_execution_coverage'),
                                           pending_requests=len(cond.get('pending_request_ids',[])) if cond['source']=='predicted' else None)
                                if cond.get('all_unresolved'):
                                    atomic_json(path,{**row,'status':'no_executable_requests'});continue
                                if cond['training_count'] == len(trainids):
                                    atomic_json(path,{**row,'status':'undefined_all_training_removed'});continue
                                start = time.perf_counter()
                                try:
                                    if ref_result is None:
                                        ref_result = cached_update(cfg,bundle,dataset,backbone,seed,original,'retrain',gold)
                                    ref = ref_result['z'].to(cfg['device'])
                                    if cond['source']=='unchanged' or cond['training_count']==0:
                                        update = cached_update(cfg,bundle,dataset,backbone,seed,original,'original',[])
                                        own_ref = update['z'].to(cfg['device'])
                                        cache_hit = True
                                    else:
                                        own = cached_update(cfg,bundle,dataset,backbone,seed,original,'retrain',ids)
                                        own_ref = own['z'].to(cfg['device'])
                                        run_cfg = method_config(cfg,dataset,backbone,method)
                                        rem = sorted(set(ids)&trainids)
                                        key = digest([dataset,backbone,seed,method,rem,run_cfg['unlearning']])
                                        cache_hit = root(cfg,'unlearning','cache',key,'result.pt').exists()
                                        update = cached_update(run_cfg,bundle,dataset,backbone,seed,original,method,ids)
                                    z = update['z'].to(cfg['device'])
                                    metrics = evaluate(z,ref,bundle,gold,ids,cfg,attack)
                                    metrics.update(operator_gap_on_supplied_training_set=score_gap(z,own_ref,bundle,set(ids)&trainids),
                                                   mapping_only_gap_on_reference=score_gap(own_ref,ref,bundle,set(gold)),
                                                   **retained_test_metrics(z,bundle,set(gold)|set(ids),cfg))
                                    row.update(status='ok',**metrics,update_seconds_recorded=update['seconds'],
                                               job_wall_seconds=time.perf_counter()-start,update_cache_hit=cache_hit,
                                               empty_training_noop=cond['training_count']==0,
                                               random_control_note='Random removal is not a language-fulfillment reference; use its own-target retraining gap.' if cond['source'].startswith('random') else '')
                                except Exception as exc:
                                    row.update(status='failed',error=repr(exc),traceback=traceback.format_exc(),job_wall_seconds=time.perf_counter()-start)
                                    log(f"FAILED {dataset}/{backbone}/{method}: {exc}")
                                atomic_json(path,row)
                                log(f"  [{count}/{n}] {cond['source']} {cond['variant']} {cond['system']}/{cond['resolver_model']} {method}: {row['status']}")
                    del ref_result
                del original
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


def status_and_report(plan: dict, out: Path, write_tables: bool) -> dict:
    jobs, missing = [], []
    for case in read_cases(plan):
        for cond,b,seed,m in jobs_for(case,plan['options']):
            key = job_key(case,cond,b,seed,m)
            path = out/'jobs'/(key+'.json')
            if path.exists():
                jobs.append(read_json(path))
            else:
                missing.append(key)
    counts = Counter(r['status'] for r in jobs)
    status = dict(expected_rows=plan['expected_rows'],recorded_rows=len(jobs),missing_rows=len(missing),
                  statuses=dict(counts),execution_complete=not missing and counts['failed']==0,
                  skipped_budgets=len(plan['skipped']),
                  note='A complete job matrix is not evidence of good forgetting. Unresolved requests and skipped budgets are not successes.')
    if write_tables:
        atomic_json(out/'status.json',status)
        write_csv(out/'reports'/'batch_unlearning_raw.csv',jobs)
        write_csv(out/'reports'/'batch_failures.csv',[r for r in jobs if r['status']=='failed'])
        metrics = ['utility_auc','utility_ap','retained_test_auc','retained_test_ap','intended_score_gap_to_reference',
                   'omitted_score_gap_to_reference','extra_score_gap_to_reference','retained_score_gap_to_reference',
                   'operator_gap_on_supplied_training_set','mapping_only_gap_on_reference','intended_attack_auc',
                   'intended_attack_mean','update_seconds_recorded','actual_reference_fraction','training_fraction']
        groupkeys = ['dataset','track','reference_basis','requested_budget','backbone','method','source','variant','system','resolver_model']
        groups = defaultdict(list)
        for r in jobs:
            groups[tuple(r[k] for k in groupkeys)].append(r)
        summary = []
        for key,rs in sorted(groups.items(),key=lambda kv:str(kv[0])):
            entry = dict(zip(groupkeys,key))
            entry.update(rows=len(rs),ok_rows=sum(r['status']=='ok' for r in rs),status_counts=dict(Counter(r['status'] for r in rs)),
                         unique_training_target_sets=len({r['training_set_hash'] for r in rs}),
                         summary_unit='mean seeds within draw, then mean draws; SD descriptive, not independent-request CI')
            for metric in metrics:
                by_draw = defaultdict(list)
                for r in rs:
                    v=r.get(metric)
                    if r['status']=='ok' and isinstance(v,(int,float)) and math.isfinite(v):
                        by_draw[r['draw']].append(v)
                draw_means=[statistics.mean(vs) for vs in by_draw.values()]
                entry[metric+'_mean']=statistics.mean(draw_means) if draw_means else None
                entry[metric+'_draw_sd']=statistics.stdev(draw_means) if len(draw_means)>1 else None
                entry[metric+'_draws']=len(draw_means)
            summary.append(entry)
        write_csv(out/'reports'/'batch_unlearning_summary.csv',summary)
        if summary:
            import pandas as pd
            compact_keys=groupkeys+['ok_rows','unique_training_target_sets','utility_auc_mean',
                                   'intended_score_gap_to_reference_mean','operator_gap_on_supplied_training_set_mean']
            frame=pd.DataFrame([{k:r.get(k) for k in compact_keys} for r in summary])
            (out/'reports'/'batch_unlearning_summary.tex').write_text(frame.to_latex(index=False,escape=True,float_format='%.4f'),encoding='utf-8')
    log(json.dumps(status,indent=2))
    return status


def main(argv=None) -> int:
    args=parser().parse_args(argv)
    os.chdir(PROJECT)
    cfg=load_existing(args.config)
    tag=args.tag or args.track
    if Path(tag).name != tag or tag in {'.','..'} or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in tag):
        raise ValueError('--tag must be a simple directory name.')
    out=root(cfg,'batch_extension',tag)
    if args.action in {'status','report'}:
        plan=read_json(out/'plan.json')
        if fingerprint(cfg,plan['options'])!=plan['signature']:
            raise RuntimeError('Inputs/protocol changed since this batch was planned. Retain the original files.')
        result=status_and_report(plan,out,args.action=='report')
        return 0 if result['execution_complete'] else 3
    opts=options(args,cfg)
    with file_lock(str(out)+'.planning.lock'):
        plan=build_plan(cfg,opts,out)
        plan_reports(plan,out)
    if args.action=='plan':
        log('PLAN ONLY: no GNN update or LLM inference was performed. Run with the SAME options to execute.')
        return 0
    run_plan(cfg,plan,out,args.shard)
    result=status_and_report(plan,out,True)
    return 0 if result['execution_complete'] else 3


if __name__=='__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        log('Interrupted. Completed jobs remain saved. Repeat the same command to resume.')
        raise SystemExit(130)
    except Exception as error:
        log('BATCH STOPPED: '+str(error))
        traceback.print_exc()
        raise SystemExit(2)
