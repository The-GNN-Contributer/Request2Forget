import copy
import json
import sqlite3
import ast
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
import numpy as np
from request2forget.common import load_config,digest,freeze_run,read_jsonl,root,write_jsonl
from request2forget.data import iter_demo,assign_splits,build_db,prepare_dataset
from request2forget.semantics import Plan,reference_python,reference_sql,independently_checked_targets,safe_query,validate_plan
from request2forget.scenarios import prepare_scenarios,canonical_text
from request2forget.resolve import controlled_parse,execute_scope,resolve_one,Catalog
from request2forget.metrics import set_metrics,cluster_interval
from request2forget.graph import make_bundle,negative_pool,deletion_data,train_original,embeddings
from request2forget.upstream_trainers import NativeGCN,Portability,TorchMessageGraph,make_model
from request2forget.upstream import extract_definitions
from request2forget.prompts import generation_messages,plan_messages
from request2forget.llm import parse_json
from request2forget.audit import perturb
from request2forget.annotation import export_tasks,merge

@pytest.fixture
def cfg(tmp_path):
    c=load_config(Path(__file__).parents[1]/'configs/smoke.yaml');c['run_dir']=str(tmp_path/'run');return c

@pytest.fixture
def rows():
    r=list(iter_demo());assign_splits(r,1729);return r

@pytest.mark.parametrize('p',[
    Plan(),Plan(items=['Fictional Cafe A']),Plan(date_from='2020-01-01',date_to='2020-12-31'),
    Plan(exclude_items=['Fictional Cafe A']),Plan(category='Tea'),Plan(rating_min=4),Plan(rating_max=2),
    Plan(owner='all',items=['Fictional Cafe A'])])
def test_independent_references(rows,p):
    assert independently_checked_targets(rows,p,'u:0')==reference_python(rows,p,'u:0')

@pytest.mark.parametrize('p',[
    Plan(preserve_account=True,preserve_items=True),
    Plan(items=['Fictional Cafe A'],date_from='2020-01-01',date_to='2020-12-31',preserve_account=True,preserve_items=True),
    Plan(category='Tea',rating_min=4,preserve_account=True,preserve_items=True),
    Plan(exclude_items=['Fictional Cafe A'],rating_max=2,preserve_account=True,preserve_items=True)])
def test_controlled_roundtrip(p):
    assert controlled_parse(canonical_text(p,'review'),'review').semantic()==p.semantic()

@pytest.mark.parametrize('q',["DELETE FROM records", "SELECT * FROM records; DROP TABLE records", "PRAGMA table_info(records)", "SELECT load_extension('x')", "SELECT name FROM sqlite_master"])
def test_query_safety(rows,q):
    c=build_db(rows)
    with pytest.raises((ValueError,sqlite3.Error)):safe_query(c,q,{})
    assert c.execute('SELECT COUNT(*) FROM records').fetchone()[0]==len(rows)
    c.close()

def test_query_readonly_correct(rows):
    c=build_db(rows)
    got=safe_query(c,'SELECT record_id FROM records WHERE owner=:requester',{'requester':'u:0'})
    assert got==reference_python(rows,Plan(),'u:0');c.close()

def test_query_category(rows):
    c=build_db(rows)
    query,params=reference_sql(Plan(category='Tea'),'u:0')
    assert safe_query(c,query,params)==reference_python(rows,Plan(category='Tea'),'u:0');c.close()

def test_parallel_records_and_group_split(rows,cfg):
    pairs={}
    for r in rows:pairs.setdefault((r['owner'],r['item']),[]).append(r)
    assert any(len(v)>1 for v in pairs.values())
    assert all(len({r['split'] for r in v})==1 for v in pairs.values())
    b=make_bundle(rows,cfg)
    assert b.record_edges.shape[1]==len(rows)

def test_negative_pool_types_and_no_positive(rows,cfg):
    b=make_bundle(rows,cfg);neg=negative_pool(b,50,8)
    assert all((int(a),int(c)) not in b.forbidden for a,c in neg.T)
    assert bool((neg[0]<len(b.users)).all()) and bool((neg[1]>=len(b.users)).all())

def test_both_directions_removed(rows,cfg):
    b=make_bundle(rows,cfg);rid=rows[b.train_indices[0]]['record_id'];d=deletion_data(b,[rid],'cpu')
    assert int(d.df_mask.sum())==2
    assert int(d.dr_mask.sum())==2*len(b.train_indices)-2

def test_unresolved_is_not_perfect_empty():
    assert set_metrics([],[],'unresolved')['exact_set']==0
    assert set_metrics([],[],'no_match')['exact_set']==1

def test_target_size_alone_is_not_correctness():
    m=set_metrics(['a','b'],['c','d']);assert m['exact_set']==0 and m['extra']==m['missing']==2

def test_evidence_checks():
    p=Plan(items=['Cafe'],evidence={'operation':'Delete','owner':'my','quantity':'all','items':'Cafe'})
    assert validate_plan(p,'Delete all my reviews of Cafe.',['Cafe'])[0]
    p.evidence['owner']='their';assert not validate_plan(p,'Delete all my reviews of Cafe.',['Cafe'])[0]

def test_missing_humans_fail(cfg):
    with pytest.raises(FileNotFoundError):merge(cfg)

def test_configuration_is_frozen(cfg):
    freeze_run(cfg);cfg['seed']+=1
    with pytest.raises(RuntimeError):freeze_run(cfg)

def test_generation_prompt_has_no_target_ids():
    s={'kind':'review','plan':Plan().to_dict(),'target_ids':['SECRET_RECORD'],'requester':'SECRET_OWNER'}
    t=json.dumps(generation_messages(s));assert 'SECRET_RECORD' not in t and 'SECRET_OWNER' not in t

def test_interpreter_receives_no_hidden_plan():
    r={'text':'Delete my reviews.','requester':'u:0','kind':'review','plan':{'hidden':'SECRET'},'target_ids':['SECRET']}
    assert 'SECRET' not in json.dumps(plan_messages(r,[],[]))

def test_json_response_parser():
    assert parse_json('<think>notes</think>\n```json\n{"status":"resolved"}\n```')['status']=='resolved'

def test_cluster_not_paraphrase_pseudoreplication():
    rs=[{'scenario_id':'a','x':1}]*20+[{'scenario_id':'b','x':0}]
    assert cluster_interval(rs,'x',samples=10)['mean']==.5

def test_torch_message_shim():
    g=TorchMessageGraph((torch.tensor([0,1,0]),torch.tensor([1,2,2])),3)
    g.ndata['v']=torch.tensor([2.,3.,7.]);g.update_all(('copy_u','v','m'),('sum','m','sum'))
    assert torch.equal(g.ndata['sum'],torch.tensor([0.,2.,5.]))

def test_extract_only_requested_definition(tmp_path):
    p=tmp_path/'source.py';p.write_text('raise RuntimeError("DO NOT RUN CLI")\ndef wanted(x):\n    return x + 1\n')
    assert extract_definitions(p,['wanted'],{})['wanted'](4)==5

def test_source_device_patch(tmp_path):
    p=tmp_path/'source.py';p.write_text('def wanted():\n    return "cuda"\n')
    transformer=Portability('test')
    f=extract_definitions(p,['wanted'],{'device':'cpu'},transformer)['wanted'];assert f()=='cpu'

def test_no_native_smoke_in_paper(cfg):
    cfg['paper_mode']=True
    with pytest.raises(RuntimeError):make_model(cfg,'gcn',1)

def test_model_training_and_noop_utu(rows,cfg):
    b=make_bundle(rows,cfg);m=make_model(cfg,'gcn',11)
    m,losses=train_original(cfg,b,m,[],11)
    assert len(losses)==3 and np.isfinite(losses).all()
    before={k:v.clone() for k,v in m.state_dict().items()}
    embeddings(m,b,[rows[b.train_indices[0]]['record_id']],'cpu')
    assert all(torch.equal(before[k],v) for k,v in m.state_dict().items())

def test_controlled_graph_interventions(rows):
    p=Plan(items=['Fictional Cafe A']);gold=reference_python(rows,p,'u:0')
    s={'scenario_id':'x','plan':p.to_dict(),'requester':'u:0','target_ids':gold}
    irrelevant=perturb(rows,s,'irrelevant_owner',10)
    matching=perturb(rows,s,'matching_addition',10)
    assert reference_python(irrelevant,p,'u:0')==gold
    assert len(reference_python(matching,p,'u:0'))==len(gold)+1

def test_development_owner_separation(cfg):
    prepare_dataset(cfg,'demo');prepare_scenarios(cfg,'demo')
    sc=read_jsonl(root(cfg,'private','demo','scenarios.jsonl'))
    dev={s['requester'] for s in sc if s['split']=='development'};test={s['requester'] for s in sc if s['split']=='test'}
    assert dev.isdisjoint(test)


def test_annotation_javascript_syntax(tmp_path):
    import subprocess, shutil
    from request2forget.annotation_ui import PAGE
    if not shutil.which('node'):pytest.skip('Node not installed; JavaScript syntax check unavailable')
    script=PAGE.split('<script>',1)[1].split('</script>',1)[0]
    path=tmp_path/'annotation.js';path.write_text(script)
    subprocess.run(['node','--check',str(path)],check=True,capture_output=True)

def test_annotation_disagreement_requires_adjudication(cfg):
    from request2forget.generate import generate_dataset
    from request2forget.common import read_json
    prepare_dataset(cfg,'demo');prepare_scenarios(cfg,'demo');generate_dataset(cfg,'demo');export_tasks(cfg)
    tasks=read_jsonl(root(cfg,'annotation','A','tasks.jsonl'))
    labels=[{'annotation_id':t['annotation_id'],'plan':controlled_parse(t['request'],t['kind']).to_dict()} for t in tasks]
    changed=copy.deepcopy(labels);changed[0]['plan']['owner']='all'
    write_jsonl(root(cfg,'annotation','A','labels.jsonl'),labels)
    write_jsonl(root(cfg,'annotation','B','labels.jsonl'),changed)
    assert merge(cfg) is False
    assert not root(cfg,'annotation','gold.jsonl').exists()
    conflicts=read_jsonl(root(cfg,'annotation','adjudication','tasks.jsonl'))
    assert len(conflicts)==1
    write_jsonl(root(cfg,'annotation','adjudication','labels.jsonl'),[labels[0]])
    assert merge(cfg) is True
    assert len(read_jsonl(root(cfg,'annotation','gold.jsonl')))==len(tasks)
    assert read_json(root(cfg,'annotation','agreement.json'))['conflicts']==1

def test_sql_vm_limit(rows):
    con=build_db(rows)
    q='WITH RECURSIVE cnt(x) AS (VALUES(1) UNION ALL SELECT x+1 FROM cnt) SELECT CAST(x AS TEXT) FROM cnt'
    with pytest.raises(sqlite3.Error):safe_query(con,q,{},max_steps=2000)
    con.close()


@pytest.mark.parametrize('value',[float('nan'),float('inf'),float('-inf')])
def test_nonfinite_semantics_rejected(value):
    with pytest.raises(ValueError):Plan(rating_min=value)

def test_yelp_jsonl_support(tmp_path):
    from request2forget.data import iter_yelp
    (tmp_path/'yelp_academic_dataset_business.jsonl').write_text(json.dumps({'business_id':'b','name':'Cafe','categories':'Tea'})+'\n')
    (tmp_path/'yelp_academic_dataset_review.jsonl').write_text(json.dumps({'business_id':'b','review_id':'r','user_id':'u','date':'2020-01-01','stars':4})+'\n')
    rows=list(iter_yelp(tmp_path));assert len(rows)==1 and rows[0]['record_id']=='yr:r'
