from __future__ import annotations
import argparse
import hashlib
import json
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

from archive_sources import locked_archive_prefix

TAGS = {'counts':'paper_counts_scopefix_v032', 'fractions':'paper_fractions_scopefix_v032'}
METRICS = ['utility_auc','retained_test_auc','intended_score_gap_to_reference',
           'operator_gap_on_supplied_training_set','mapping_only_gap_on_reference',
           'retained_score_gap_to_reference','intended_attack_auc','intended_attack_mean']
GROUPS = ['dataset','track','reference_basis','requested_budget','backbone','method',
          'source','variant','system','resolver_model']

def summarize(raw, keys, metrics):
    ok = raw[raw.status.eq('ok')]
    draws = ok.groupby(keys+['draw'],dropna=False)[metrics].mean().reset_index()
    grouped = draws.groupby(keys,dropna=False)
    return grouped[metrics].mean().join(grouped[metrics].std().add_suffix('_draw_sd')).join(
        grouped.size().rename('draws')).reset_index()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    tables = a.output/'tables';tables.mkdir(exist_ok=True)
    with zipfile.ZipFile(a.archive) as z:
        manifest = json.loads(z.read('COLLECTION_MANIFEST.json'))
        mismatches = [v['path'] for v in manifest['files']
                      if hashlib.sha256(z.read(v['path'])).hexdigest()!=v['sha256']]
        code = json.loads(z.read('run_metadata/code.lock.json'))
        code_prefix = locked_archive_prefix(z, code)
        code_bad = [name for name,h in code.items()
                    if hashlib.sha256(z.read(code_prefix+name)).hexdigest()!=h]
        if mismatches or code_bad:
            raise ValueError(f'Checksum mismatch: {mismatches}; code: {code_bad}')
        def csv(path):
            with z.open(path) as f: return pd.read_csv(f,low_memory=False)
        integrity = {'manifest_entries':len(manifest['files']),'manifest_mismatches':mismatches,
                     'scientific_modules':len(code),'code_mismatches':code_bad,'series':[]}
        statuses=[];budgets=[];allraw=[]
        for track,tag in TAGS.items():
            base='batch_extension/'+tag+'/'
            raw=csv(base+'reports/batch_unlearning_raw.csv')
            mapping=csv(base+'batch_mapping.csv')
            plan=csv(base+'batch_plan.csv')
            saved=csv(base+'reports/batch_unlearning_summary.csv')
            status=json.loads(z.read(base+'status.json'))
            keys=['case_id','condition_id','backbone','seed','method']
            counts=raw.status.value_counts().to_dict()
            if len(raw)!=status['expected_rows'] or counts!=status['statuses'] or raw.duplicated(keys).any():
                raise ValueError(f'Inconsistent rows/statuses for {track}')
            rcheck=raw.merge(mapping[['case_id','condition_id','training_count','training_fraction']],
                            on=['case_id','condition_id'],suffixes=('_raw','_map'),validate='many_to_one')
            if len(rcheck)!=len(raw) or not rcheck.training_count_raw.equals(rcheck.training_count_map):
                raise ValueError('Row-to-mapping count mismatch')
            if not (rcheck.status.eq('undefined_all_training_removed')==rcheck.training_fraction_raw.eq(1)).all():
                raise ValueError('Full-removal status mismatch')
            ok=raw[raw.status.eq('ok')]
            chosen=['utility_auc','retained_test_auc','intended_score_gap_to_reference',
                    'operator_gap_on_supplied_training_set','mapping_only_gap_on_reference',
                    'intended_attack_auc','training_fraction']
            dm=ok.groupby(GROUPS+['draw'],dropna=False)[chosen].mean()
            recomputed=dm.groupby(GROUPS,dropna=False).mean().reset_index()
            check=recomputed.merge(saved,on=GROUPS,validate='one_to_one')
            errors={m:float(np.nanmax(np.abs(check[m]-check[m+'_mean']))) for m in chosen}
            if any(v>1e-12 for v in errors.values()):raise ValueError('Summary mismatch')
            same=ok.groupby(['dataset','backbone','seed','method','training_set_hash']).utility_auc
            same_error=float((same.max()-same.min()).max())
            integrity['series'].append({'track':track,'raw_rows':len(raw),'cases':len(plan),
                'duplicate_keys':int(raw.duplicated(keys).sum()),'summary_max_errors':errors,
                'same_input_fixed_utility_max_difference':same_error})
            pred=mapping[mapping.source.eq('predicted')].copy()
            statuses.append(dict(series=track,batches=len(plan),expected_rows=status['expected_rows'],
                recorded_rows=len(raw),**counts,missing_rows=status['missing_rows'],skipped_budgets=status['skipped_budgets'],
                predicted_conditions=len(pred),predicted_all_training=int(pred.training_fraction.eq(1).sum()),
                predicted_all_unresolved=int(pred.all_unresolved.eq(True).sum())))
            budgets.append(plan.assign(series=track));allraw.append(raw.assign(series=track))
            ref=summarize(raw[raw.source.eq('reference')],['dataset','requested_budget','backbone','method'],METRICS)
            ref.to_csv(tables/f'{track}_reference_operators.csv',index=False)
            pair=raw[raw.source.eq('reference')&raw.status.eq('ok')].merge(
                raw[raw.source.eq('random_reference_size')&raw.status.eq('ok')],
                on=['case_id','dataset','draw','requested_budget','backbone','seed','method'],
                suffixes=('_request','_random'),validate='one_to_one')
            metrics=['operator_gap_on_supplied_training_set','utility_auc','retained_test_auc']
            for m in metrics:pair[m+'_difference']=pair[m+'_request']-pair[m+'_random']
            pair.to_csv(tables/f'{track}_paired_reference_random_raw.csv',index=False)
            k=['dataset','requested_budget','backbone','method']
            cs=[m+'_'+s for m in metrics for s in ['request','random','difference']]
            means=pair.groupby(k+['draw'])[cs].mean().reset_index().groupby(k)[cs].mean().reset_index()
            means.to_csv(tables/f'{track}_reference_random_comparison.csv',index=False)
            diff='operator_gap_on_supplied_training_set_difference'
            dist=pair.groupby(k+['draw'])[diff].mean().reset_index().groupby(k)[diff].agg(['mean','std','min','max','count']).reset_index()
            dist.rename(columns={'mean':'paired_difference','std':'draw_sd','min':'min_draw_diff','max':'max_draw_diff','count':'draws'}).to_csv(
                tables/f'{track}_reference_random_paired_uncertainty.csv',index=False)
            grouping=['dataset','requested_budget','variant','system','resolver_model']
            mp=pred.groupby(grouping).agg(draws=('draw','nunique'),fraction_mean=('training_fraction','mean'),
                intended_fraction=('actual_reference_fraction','mean'),coverage=('request_execution_coverage','mean'),
                union_precision=('union_precision','mean'),union_recall=('union_recall','mean'),union_exact=('union_exact_set','mean'),
                missing=('union_missing','mean'),extra=('union_extra','mean'),individual_exact=('mean_individual_exact_set','mean')).reset_index()
            mp.to_csv(tables/f'{track}_mapping_summary.csv',index=False)
            pred[pred.training_fraction.ge(.95)].to_csv(tables/f'{track}_extreme_scope_selection.csv',index=False)
            pred['full_training_selected']=pred.training_fraction.eq(1)
            pred['no_execution']=pred.all_unresolved.eq(True)
            pred['executable_zero_training']=pred.training_count.eq(0)&~pred.no_execution
            pred['model_evaluable']=~pred.full_training_selected&~pred.no_execution
            pred.groupby(grouping).agg(conditions=('case_id','size'),model_evaluable=('model_evaluable','sum'),
                full_training=('full_training_selected','sum'),no_execution=('no_execution','sum'),
                empty_training=('executable_zero_training','sum')).reset_index().to_csv(tables/f'{track}_coverage_by_condition.csv',index=False)
            pr=raw[raw.source.eq('predicted')&raw.method.eq('retrain')].copy()
            refraw=raw[raw.source.eq('reference')&raw.method.eq('retrain')][
                ['case_id','backbone','seed','utility_auc','retained_test_auc','intended_attack_auc']].rename(
                columns={v:'reference_'+v for v in ['utility_auc','retained_test_auc','intended_attack_auc']})
            pr=pr.merge(refraw,on=['case_id','backbone','seed'],validate='many_to_one')
            pr['fixed_utility_difference']=pr.utility_auc-pr.reference_utility_auc
            pr['ok_numeric']=pr.status.eq('ok')
            k=['dataset','requested_budget','backbone','variant','system','resolver_model']
            sm=summarize(pr,k,['utility_auc','reference_utility_auc','fixed_utility_difference','mapping_only_gap_on_reference',
                'training_fraction','actual_reference_fraction','request_execution_coverage','retained_test_auc','reference_retained_test_auc'])
            cov=pr.groupby(k).agg(rows=('status','size'),ok_rows=('ok_numeric','sum')).reset_index()
            combined=cov.merge(sm,on=k,how='left')
            combined.to_csv(tables/f'{track}_mapping_only_retraining.csv',index=False)
            raw[raw.status.eq('ok')&raw.retained_test_positives.lt(100)].to_csv(tables/f'{track}_small_retained_test_populations.csv',index=False)
            if track=='fractions':
                headline=means.query("dataset=='movielens' and backbone=='gcn' and requested_budget==.1 and method!='retrain'")
                headline=headline[['method','operator_gap_on_supplied_training_set_random','operator_gap_on_supplied_training_set_request']].copy()
                headline.columns=['method','random_same_set_gap','request_same_set_gap']
                headline['rank_random']=headline.random_same_set_gap.rank().astype(int)
                headline['rank_request']=headline.request_same_set_gap.rank().astype(int)
                headline.sort_values('rank_random').to_csv(tables/'headline_random_vs_request_10pct.csv',index=False)
                combined.query("dataset=='movielens' and backbone=='gcn' and variant=='template' and requested_budget==.1").to_csv(
                    tables/'headline_template_mapping_and_models_10pct.csv',index=False)
                example=pred.query("dataset=='movielens' and requested_budget==.1 and variant=='template' and system=='sql' and resolver_model=='qwen' and draw==2")
                example.to_csv(tables/'extreme_10pct_movie_mapping.csv',index=False)
                if not example.empty:
                    cid=example.case_id.iloc[0]
                    raw[(raw.case_id==cid)&(raw.backbone=='gcn')&((raw.source.isin(['reference','unchanged']))|
                        (raw.source.eq('predicted')&raw.variant.eq('template')&raw.system.eq('sql')&raw.resolver_model.eq('qwen')))].to_csv(
                        tables/'extreme_10pct_movie_case_all_methods.csv',index=False)
        pd.DataFrame(statuses).to_csv(tables/'execution_and_condition_counts.csv',index=False)
        pd.concat(budgets).groupby(['series','dataset','requested_budget']).agg(batches=('case_id','nunique'),
            min_requests=('batch_requests','min'),max_requests=('batch_requests','max'),min_fraction=('actual_reference_fraction','min'),
            max_fraction=('actual_reference_fraction','max'),mean_reference_records=('reference_training_count','mean')).reset_index().to_csv(
                tables/'budget_coverage.csv',index=False)
        baseline_path='provenance/checks/baseline_populations.csv'
        integrity['optional_baseline_populations_available']=baseline_path in z.namelist()
        if integrity['optional_baseline_populations_available']:
            csv(baseline_path).to_csv(tables/'original_population_checks.csv',index=False)
        integrity['boundary']='Numerical and code/provenance audit only; not independent model execution.'
        (a.output/'integrity.json').write_text(json.dumps(integrity,indent=2),encoding='utf-8')
    print('Audit finished. Derived tables only; no experiment inputs changed.')

if __name__=='__main__':main()
