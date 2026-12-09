from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from .common import atomic_json,freeze_run,load_config,root,read_jsonl


def main():
    parser=argparse.ArgumentParser(description='Request2Forget: generation, resolution, annotation, unlearning')
    parser.add_argument('--config',default='configs/paper.yaml')
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('bootstrap');p.add_argument('--models',action='store_true')
    sub.add_parser('doctor');sub.add_parser('verify-upstream');sub.add_parser('plan');sub.add_parser('smoke')
    sub.add_parser('check-runtime');sub.add_parser('verify-llms')
    p=sub.add_parser('download');p.add_argument('dataset',choices=['movielens']);p.add_argument('--accept-terms',action='store_true')
    p=sub.add_parser('run');p.add_argument('phase',choices=['prepare','generate','resolve','audit','train','tune','before','after','unlearn','report']);p.add_argument('--shard',default='0/1');p.add_argument('--dataset',default='all',help='One configured dataset or all; the frozen experiment configuration is not changed')
    p=sub.add_parser('annotate');p.add_argument('--reviewer',required=True);p.add_argument('--port',type=int,default=8765)
    p=sub.add_parser('annotations');p.add_argument('action',choices=['export','merge'])
    p=sub.add_parser('native');p.add_argument('repository',choices=['text2forget','synthet2c']);p.add_argument('arguments',nargs=argparse.REMAINDER)
    p=sub.add_parser('synthet2c-prompt');p.add_argument('--schema-file',required=True);p.add_argument('--category',default='Selecting records described by ownership, time, and relationships')
    args=parser.parse_args();cfg=load_config(args.config)
    selected=list(cfg['datasets'])
    if args.command=='run' and args.dataset!='all':
        if args.dataset not in cfg['datasets']:parser.error(f'Unknown dataset {args.dataset!r}; choose all or one of {list(cfg["datasets"])}')
        if args.phase in {'before','after','report'}:parser.error('Aggregate phases use all configured datasets; select a dataset for an individual phase instead')
        selected=[args.dataset]
    if args.command=='bootstrap':
        from .upstream import bootstrap
        bootstrap(cfg,args.models);return
    if args.command=='check-runtime':
        from .runtime_checks import check_runtime
        check_runtime(cfg);return
    if args.command=='verify-llms':
        from .runtime_checks import verify_llms
        verify_llms(cfg);return
    if args.command=='doctor':
        from .validation import doctor
        doctor(cfg);return
    if args.command=='download':
        if not args.accept_terms:raise SystemExit('Review MovieLens terms before running download movielens --accept-terms.')
        from .data import download_movielens
        download_movielens(cfg['datasets']['movielens']['path']);return
    if args.command=='native':
        from .upstream import native_launch
        native_launch(cfg,args.repository,args.arguments[1:] if args.arguments[:1]==['--'] else args.arguments);return
    if args.command=='synthet2c-prompt':
        from .upstream import native_prompt
        print(json.dumps(native_prompt(cfg,Path(args.schema_file).read_text(encoding='utf-8-sig'),args.category),indent=2));return
    if args.command=='verify-upstream':
        from .validation import verify_upstream
        verify_upstream(cfg);return
    if args.command=='smoke':
        from .validation import smoke
        smoke(cfg);return
    if args.command=='plan':
        n=len(cfg['datasets']);sc=cfg['scenarios']['total_per_dataset'];variants=1+2*len(cfg['models'])
        systems=1+3*len(cfg['models'])
        method_cells=sum(sum(not (m=='inpo' and b!='gcn') for m in cfg['unlearning']['methods']) for b in cfg['unlearning']['backbones'])
        jobs=n*cfg['unlearning']['cases_per_dataset']*len(cfg['unlearning']['seeds'])*(2+systems)*method_cells
        print(json.dumps({'scenarios':n*sc,'requests':n*sc*variants,'llm_generation_calls':n*sc*(variants-1),
            'interpretation_calls_before_cache':n*sc*variants*2*len(cfg['models']),
            'human_unique_requests':n*cfg['annotation']['families_per_dataset']*variants,
            'human_judgments':2*n*cfg['annotation']['families_per_dataset']*variants,
            'downstream_result_rows_upper_bound_excluding_controls':jobs,
            'note':'Not wall-time/VRAM estimates. Identical removal-set checkpoints are cached. Controlled graph audits and development tuning add work.'},indent=2));return
    freeze_run(cfg)
    if args.command=='annotate':
        from .annotation_ui import serve
        serve(cfg,args.reviewer,args.port);return
    if args.command=='annotations':
        from .annotation import export_tasks,merge
        if args.action=='export':export_tasks(cfg)
        elif not merge(cfg):raise SystemExit(3)
        return
    if args.command=='run':
        from .validation import freeze_resources,require_preflight
        freeze_resources(cfg)
        if args.phase not in {'prepare','report'}:require_preflight(cfg)
        from .data import prepare_dataset
        from .scenarios import prepare_scenarios
        from .generate import generate_dataset
        from .resolve import resolve_dataset
        from .annotation import export_tasks,merge
        from .audit import audit_dataset
        from .tuning import tune
        from .unlearning import run_unlearning,pretrain_dataset
        from .report import reports
        def stage(name,fn):
            marker=root(cfg,'stages',name+'.json')
            if marker.exists():print('Completed stage:',name);return
            fn();atomic_json(marker,{'status':'complete'})
        phases={'before':['prepare','generate','export','resolve','audit','tune','report'],
                'after':['merge','unlearn','report']}.get(args.phase,[args.phase])
        for phase in phases:
            if phase=='prepare':
                for d in selected:
                    def prep(d=d):prepare_dataset(cfg,d);prepare_scenarios(cfg,d)
                    stage('prepare_'+d,prep)
            elif phase=='generate':
                for d in selected:stage('generate_'+d,lambda d=d:generate_dataset(cfg,d))
            elif phase=='export':stage('annotation_export',lambda:export_tasks(cfg))
            elif phase=='resolve':
                for d in selected:stage('resolve_'+d,lambda d=d:resolve_dataset(cfg,d))
            elif phase=='audit':
                for d in selected:stage('audit_'+d,lambda d=d:audit_dataset(cfg,d))
            elif phase=='train':
                for d in selected:stage('train_'+d,lambda d=d:pretrain_dataset(cfg,d))
            elif phase=='tune':
                for d in selected:stage('tune_'+d,lambda d=d:tune(cfg,[d]))
            elif phase=='merge':
                if not merge(cfg):raise SystemExit('Adjudication required. Complete it before run after.')
            elif phase=='unlearn':
                if cfg.get('tuning',{}).get('enabled') and not root(cfg,'tuning','selected.json').exists():raise RuntimeError('Complete development-only tuning before held-out unlearning')
                run_unlearning(cfg,args.shard,datasets=selected)
            elif phase=='report':reports(cfg)


if __name__=='__main__':main()
