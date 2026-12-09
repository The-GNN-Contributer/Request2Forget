from __future__ import annotations
import json
import re
import sqlite3
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from .common import atomic_json, digest, read_json, read_jsonl, root, write_jsonl
from .data import records, build_db
from .llm import LocalLLM,parse_json
from .prompts import (plan_messages, sql_messages, plan_feedback_messages,
                      sql_feedback_messages, CONTRACT_VERSION, SQL_CONTRACT_VERSION)
from .semantics import Plan,reference_python,reference_sql,validate_plan,safe_query
from .upstream import text2forget_module
from .contract import normalize_plan_object, canonical_public, validate_output_plan


class Catalog:
    def __init__(self,rows,k=30):
        self.names=sorted({r['item_name'] for r in rows});self.categories=sorted({c for r in rows for c in r['categories']});self.k=k
        self.vectorizer=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5))
        self.X=self.vectorizer.fit_transform(self.names)
    def candidates(self,text):
        exact=[n for n in self.names if n.casefold() in text.casefold()]
        v=self.vectorizer.transform([text]); scores=(self.X@v.T).toarray().ravel()
        ix=np.argsort(-scores,kind='stable')[:self.k]
        return list(dict.fromkeys(exact+[self.names[i] for i in ix]))


class OriginalResolver:
    def __init__(self,cfg,rows):
        from huggingface_hub import snapshot_download
        self.mod=text2forget_module(cfg); self.by_id={r['record_id']:r for r in rows}
        locked=read_json(Path(cfg['upstream_dir'])/'models.lock.json')['embedding']
        snapshot=snapshot_download(locked['id'],revision=locked['revision'])
        entries=[]
        for r in rows:
            owner_display='account '+digest(r['owner'],8)
            title=f"{r['kind']} by {owner_display} about {r['item_name']} on {r['date']}"
            entries.append(dict(doc_id=r['record_id'],type='edge',src=r['owner'],dst=r['item'],
                edge_type=r['kind'],review_id=r['record_id'],display=title,text=title))
        self.index=self.mod.HybridIndex(model=snapshot,use_bm25=True,normalize=True,batch_size=256,use_faiss=False)
        self.index.fit(entries)
    def resolve(self,request):
        text='Authenticated account '+digest(request['requester'],8)+'. '+request['text']
        selected=self.mod.resolve_targets(self.index,text,'edge')
        ids=sorted({t['review_id'] for t in selected if t.get('type')=='edge' and t.get('review_id') in self.by_id})
        return dict(status='resolved' if ids else 'unresolved',target_ids=ids,plan=None,
                    diagnostics={'native_single_target_resolver':True,'source_record_fallback':False,'account_context_adapter':True})


def execute_scope(rows,request,plan,checked,catalog,require_evidence=True,connection=None,categories=None):
    if checked:
        valid,issues=validate_output_plan(plan,request['text'],catalog,categories or [],require_evidence)
        if not valid:return dict(status='unresolved',target_ids=[],plan=plan.to_dict(),diagnostics={'issues':issues})
    try:
        if connection is None:
            ids=reference_python(rows,plan,request['requester'])
        else:
            if plan.status!='resolved' or plan.owner=='unspecified' or plan.operation!='delete_edges':
                raise ValueError('Ambiguous or unsupported scope')
            query,params=reference_sql(plan,request['requester'])
            ids=sorted(r[0] for r in connection.execute(query,params))
            if plan.quantity!='all' and len(ids)>1:raise ValueError('Singular request matches multiple records')
        return dict(status='resolved' if ids else 'no_match',target_ids=ids,plan=plan.to_dict(),diagnostics={})
    except ValueError as e:
        return dict(status='unresolved',target_ids=[],plan=plan.to_dict(),diagnostics={'issues':[str(e)]})


def controlled_parse(text,kind):
    p=Plan(preserve_account='Keep my account.' in text,preserve_items=('Keep the business records.' in text or 'Keep the movie records.' in text))
    p.owner='all' if 'from all users' in text else 'self'
    exclude=re.search(r'except those for "([^"]+)"',text)
    if exclude:p.exclude_items=[exclude.group(1)]
    include=re.search(r'(?:reviews|ratings) for "([^"]+)"',text)
    if include:p.items=[include.group(1)]
    for key,pattern in [('date_from',r'on or after (\d{4}-\d{2}-\d{2})'),('date_to',r'on or before (\d{4}-\d{2}-\d{2})'),('category',r'in the category "([^"]+)"')]:
        match=re.search(pattern,text)
        if match:setattr(p,key,match.group(1))
    for key,pattern in [('rating_min',r'score of at least ([\d.]+)'),('rating_max',r'score of at most ([\d.]+)')]:
        match=re.search(pattern,text)
        if match:setattr(p,key,float(match.group(1).rstrip('.')))
    return p


def _scope_candidate(raw,request,catalog,require_evidence):
    try:
        p,normalizations=normalize_plan_object(raw)
        for field in ('items','exclude_items'):
            values=[]
            for name in getattr(p,field):
                try:new=canonical_public(name,catalog.names)
                except ValueError:new=name
                if new!=name:normalizations.append(field+':catalog_case_whitespace')
                values.append(new)
            setattr(p,field,values)
        if p.category is not None:
            try:
                new=canonical_public(p.category,catalog.categories)
                if new!=p.category:normalizations.append('category:catalog_case_whitespace')
                p.category=new
            except ValueError:pass
        valid,issues=validate_output_plan(p,request['text'],catalog.names,catalog.categories,require_evidence)
        return p,normalizations,issues,None
    except (ValueError,TypeError) as e:
        return None,[],[],str(e)


def _scope_interpretation(cfg,request,model,catalog,prepared_plan=None):
    require_evidence=cfg['resolution'].get('validation_evidence',True)
    messages=plan_messages(request,catalog.candidates(request['text']),catalog.categories)
    seed=int(digest(request['request_id'],8),16)
    history=[];response=None
    try:
        if prepared_plan is not None:raw=prepared_plan
        else:
            response=model.call(messages,role='interpretation',seed=seed)
            raw=parse_json(response)
        p,norm,issues,error=_scope_candidate(raw,request,catalog,require_evidence)
    except (ValueError,TypeError) as e:
        p,norm,issues,error=None,[],[],str(e)
    history.append({'attempt':1,'plan':p.to_dict() if p else None,
                    'issues':issues,'parse_error':error})
    retry=(error is not None or bool(issues)) and (p is None or p.status=='resolved')
    if retry and prepared_plan is None and model is not None and response is not None:
        feedback=([{'parse_error':error}] if error else [])+[{'issue':x} for x in issues]
        repair_messages=plan_feedback_messages(messages,response,feedback)
        retry_seed=int(digest(['contract_retry_v033',request['request_id']],8),16)
        try:
            response=model.call(repair_messages,role='interpretation',seed=retry_seed)
            raw=parse_json(response)
            p,norm,issues,error=_scope_candidate(raw,request,catalog,require_evidence)
        except (ValueError,TypeError) as e:
            p,norm,issues,error=None,[],[],str(e)
        history.append({'attempt':2,'plan':p.to_dict() if p else None,
                        'issues':issues,'parse_error':error})
    details={'contract_version':CONTRACT_VERSION,'interpretation_attempts':len(history),
             'feedback_policy':'at_most_one_contract_retry_shared_by_checked_and_unchecked',
             'type_normalizations':norm}
    if len(history)>1:details['first_attempt']=history[0]
    if error:details['parse_error']=error
    return p,details


def _decode_sql_response(response):
    if not isinstance(response,str):raise ValueError('SQL response must be text')
    text=response.strip()
    if not text:raise ValueError('Empty SQL response')
    fence=re.fullmatch(r'```(?:sql|sqlite)?\s*\n?(.*?)\n?```',text,re.I|re.S)
    transport='raw_sql'
    if text.startswith('```'):
        if not fence:raise ValueError('SQL code fence must contain the entire response')
        text=fence.group(1).strip();transport='sql_fence'
    if text.upper() in {'AMBIGUOUS','UNSUPPORTED'}:
        return {'status':text.lower(),'query':None,'note':''},'status_sentinel'
    if text.startswith('{'):
        return parse_json(text),'complete_json_compatibility'
    if not re.match(r'^(?:SELECT|WITH)\b',text,re.I):
        raise ValueError('Return one SELECT statement (no JSON/prose), or AMBIGUOUS/UNSUPPORTED')
    return {'status':'resolved','query':text,'note':''},transport


def _sql_contract_object(obj):
    if not isinstance(obj,dict):raise ValueError('SQL output must be an object or complete SELECT')
    if set(obj)-{'status','query','note'} or not {'status','query'}<=set(obj):
        raise ValueError('SQL output must contain status/query, optional note, and no input context')
    if obj['status'] not in {'resolved','ambiguous','unsupported'}:raise ValueError('Invalid SQL status')
    if obj['status']!='resolved':
        if obj['query'] is not None:raise ValueError('Non-executable SQL status must have a null query')
        return None
    if 'note' in obj and not isinstance(obj['note'],str):raise ValueError('SQL note must be text')
    query=obj['query']
    if not isinstance(query,str):raise ValueError('Resolved SQL query must be a string')
    bare=re.sub(r"'(?:''|[^'])*'", "__SQL_LITERAL__", query)
    if '?' in bare or any(v!=':requester' for v in re.findall(r'[:@$][A-Za-z_][A-Za-z0-9_]*',bare)):
        raise ValueError('The only supported bound parameter is :requester')
    identifiers=bare.replace('"','').replace('`','').replace('[','').replace(']','')
    if re.search(r'\bitem\b',identifiers,re.I):
        raise ValueError('item is an internal graph ID, not a public name; express public-name predicates with item_name')
    if re.search(r'\bowner\s*(?:=|==|!=|<>|\bIS\b(?:\s+NOT)?|\b(?:NOT\s+)?IN\b)\s*\(?\s*__SQL_LITERAL__',identifiers,re.I):
        raise ValueError('Use the bound :requester parameter for ownership; do not copy a literal account ID')
    if re.search(r'__SQL_LITERAL__\s*(?:=|==|!=|<>)\s*(?:[A-Za-z_]\w*\.)?owner\b',identifiers,re.I):
        raise ValueError('Use the bound :requester parameter for ownership; do not copy a literal account ID')
    return query


def _execute_sql_object(cfg,rows,request,obj,connection):
    query=_sql_contract_object(obj)
    if query is None:return dict(status='unresolved',target_ids=[],plan=None,diagnostics=obj)
    con=connection if connection is not None else build_db(rows)
    try:
        con.execute("SELECT value FROM json_each('[]')").fetchall()
        ids=safe_query(con,query,{'requester':request['requester']},cfg['resolution']['sql_vm_steps'])
    finally:
        if connection is None:con.close()
    universe={r['record_id'] for r in rows}
    if not set(ids)<=universe:raise ValueError('Query returned values that are not record IDs')
    return dict(status='resolved' if ids else 'no_match',target_ids=ids,plan=None,diagnostics={'query':query})


def resolve_one(cfg,rows,request,system,model=None,catalog=None,original=None,prepared_plan=None,connection=None):
    if system=='text2forget':return original.resolve(request)
    if system=='controlled':
        if cfg.get('paper_mode'):raise RuntimeError('Smoke parser is prohibited as a paper LLM baseline')
        p=controlled_parse(request['text'],request['kind'])
        return execute_scope(rows,request,p,False,[],connection=connection)
    catalog=catalog or Catalog(rows,cfg['llm']['entity_candidates'])
    if system in {'scope','scope_unchecked'}:
        p,details=_scope_interpretation(cfg,request,model,catalog,prepared_plan)
        if p is None:return dict(status='unresolved',target_ids=[],plan=None,diagnostics=details)
        result=execute_scope(rows,request,p,system=='scope',catalog.names,
            cfg['resolution'].get('validation_evidence',True),connection,catalog.categories)
        result['diagnostics'].update(details)
        return result
    if system=='sql':
        messages=sql_messages(request,catalog.candidates(request['text']),catalog.categories)
        seed=int(digest(request['request_id'],8),16);first_error=None;response=None
        for attempt in (1,2):
            try:
                call_messages=messages if attempt==1 else sql_feedback_messages(messages,response,[first_error])
                call_seed=seed if attempt==1 else int(digest(['sql_contract_retry_v034',request['request_id']],8),16)
                response=model.call(call_messages,role='interpretation',seed=call_seed)
                obj,transport=_decode_sql_response(response)
                result=_execute_sql_object(cfg,rows,request,obj,connection)
                result['diagnostics'].update(contract_version=SQL_CONTRACT_VERSION,output_transport=transport,interpretation_attempts=attempt,
                    feedback_policy='at_most_one_output_contract_retry; no_match_not_retried')
                if first_error:result['diagnostics']['first_query_error']=first_error
                return result
            except (ValueError,KeyError,TypeError,sqlite3.Error) as e:
                if attempt==1:first_error=str(e);continue
                return dict(status='unresolved',target_ids=[],plan=None,diagnostics={
                    'query_error':str(e),'first_query_error':first_error,'contract_version':SQL_CONTRACT_VERSION,
                    'interpretation_attempts':2})
    raise ValueError(system)



def resolve_dataset(cfg,dataset):
    rows=records(cfg,dataset); requests=read_jsonl(root(cfg,'generation',dataset,'requests.jsonl'))
    catalog=Catalog(rows,cfg['llm']['entity_candidates']); output=[]; connection=build_db(rows)
    def run(system,alias,model=None,original=None):
        for number,request in enumerate(requests,1):
            if number==1 or number%100==0:print(f'Resolution {dataset}/{system}/{alias}: {number}/{len(requests)}',flush=True)
            key=digest([request['request_id'],system,alias])
            path=root(cfg,'resolution',dataset,'jobs',key+'.json')
            if path.exists():output.append(read_json(path));continue
            result=resolve_one(cfg,rows,request,system,model,catalog,original,connection=connection)
            result.update(request_id=request['request_id'],scenario_id=request['scenario_id'],dataset=dataset,
                split=request['split'],variant=request['variant'],system=system,resolver_model=alias)
            atomic_json(path,result);output.append(result)
    systems=cfg['resolution']['systems']
    if 'text2forget' in systems:
        native_complete=all(root(cfg,'resolution',dataset,'jobs',digest([r['request_id'],'text2forget','native'])+'.json').exists() for r in requests)
        original=None if native_complete else OriginalResolver(cfg,rows)
        run('text2forget','native',original=original);del original
    if 'controlled' in systems:run('controlled','smoke')
    for alias in cfg['models']:
        model=LocalLLM(cfg,alias)
        try:
            for system in systems:
                if system not in {'text2forget','controlled'}:run(system,alias,model)
        finally:model.close()
    connection.close()
    write_jsonl(root(cfg,'resolution',dataset,'predictions.jsonl'),output)
