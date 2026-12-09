"""Local browser annotation tool, bound to loopback by default."""
from __future__ import annotations
import json
from http.server import BaseHTTPRequestHandler,HTTPServer
from urllib.parse import urlparse,parse_qs
from .common import file_lock,read_json,read_jsonl,root,write_jsonl
from .semantics import Plan

PAGE=r'''<!doctype html><html><head><meta charset="utf-8"><title>Deletion scope annotation</title>
<style>body{font:16px system-ui;max-width:1200px;margin:24px auto;padding:20px}textarea{width:95%;height:390px;font:14px monospace}pre{white-space:pre-wrap}main{display:grid;grid-template-columns:1fr 1fr;gap:24px}button,input{font:inherit;padding:8px;margin:5px}#text{font-size:20px;background:#eee;padding:20px}label{display:block;margin:10px 0}</style></head><body>
<h1>Interpret the request, not what you think it ought to mean</h1>
<p>Record all stated conditions. Use null / empty lists when a restriction is absent. Mark ambiguity rather than guessing. Do not enumerate internal graph IDs. You may save and resume.</p>
<div><button onclick="move(-1)">Previous</button><span id="position"></span><button onclick="move(1)">Next</button><button onclick="nextEmpty()">Next unanswered</button></div>
<main><section><div id="text"></div><pre id="context"></pre><label>Search public item catalog <input id="search" oninput="searchCatalog()"></label><pre id="catalog"></pre><pre id="prior"></pre></section>
<section><p>status: resolved / ambiguous / unsupported. owner: self / all / unspecified. quantity: all / one / unspecified. Dates inclusive YYYY-MM-DD. operation: delete_edges / delete_account / other.</p><textarea id="plan"></textarea><button onclick="save()">Save judgment</button><p id="message"></p></section></main>
<script>
let idx=0,tasks=[],labels={},blank={status:'ambiguous',operation:'delete_edges',owner:'unspecified',items:[],exclude_items:[],date_from:null,date_to:null,rating_min:null,rating_max:null,category:null,quantity:'unspecified',preserve_account:null,preserve_items:null,evidence:{},note:''};
async function init(){let j=await(await fetch('/tasks')).json();tasks=j.tasks;labels=j.labels;show();}
function show(){let t=tasks[idx];if(!t){document.getElementById('text').textContent='No tasks';return}document.getElementById('position').textContent=(idx+1)+' / '+tasks.length+'; completed '+Object.keys(labels).length;document.getElementById('text').textContent=t.request;document.getElementById('context').textContent=JSON.stringify(t.context,null,2);document.getElementById('plan').value=JSON.stringify(labels[t.annotation_id]||blank,null,2);document.getElementById('prior').textContent=t.reviewer_A?'Adjudication\nA: '+JSON.stringify(t.reviewer_A,null,2)+'\nB: '+JSON.stringify(t.reviewer_B,null,2):'';document.getElementById('message').textContent='';}
function move(delta){idx=Math.max(0,Math.min(tasks.length-1,idx+delta));show()}
function nextEmpty(){let i=tasks.findIndex(x=>!labels[x.annotation_id]);if(i>=0){idx=i;show()}}
async function save(){try{let p=JSON.parse(document.getElementById('plan').value);let r=await fetch('/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({annotation_id:tasks[idx].annotation_id,plan:p})});let j=await r.json();if(!r.ok)throw Error(j.error);labels[tasks[idx].annotation_id]=p;document.getElementById('message').textContent='Saved';}catch(e){document.getElementById('message').textContent=e.message}}
async function searchCatalog(){let q=document.getElementById('search').value;let r=await fetch('/catalog?dataset='+encodeURIComponent(tasks[idx].dataset)+'&q='+encodeURIComponent(q));document.getElementById('catalog').textContent=(await r.json()).join('\n')}
init();</script></body></html>'''


def serve(cfg,reviewer,port=8765):
    if reviewer not in [*cfg['annotation']['reviewers'],'adjudication']:raise ValueError('Unknown reviewer')
    folder=root(cfg,'annotation',reviewer);tasks=read_jsonl(folder/'tasks.jsonl');ids={r['annotation_id'] for r in tasks}
    labelpath=folder/'labels.jsonl'
    class Handler(BaseHTTPRequestHandler):
        def reply(self,obj,status=200,html=False):
            data=(obj if html else json.dumps(obj,ensure_ascii=False)).encode()
            self.send_response(status);self.send_header('Content-Type','text/html; charset=utf-8' if html else 'application/json');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
        def do_GET(self):
            url=urlparse(self.path)
            if url.path=='/':return self.reply(PAGE,html=True)
            if url.path=='/tasks':return self.reply({'tasks':tasks,'labels':{r['annotation_id']:r['plan'] for r in read_jsonl(labelpath)} if labelpath.exists() else {}})
            if url.path=='/catalog':
                q=parse_qs(url.query);dataset=q.get('dataset',[''])[0];search=q.get('q',[''])[0].casefold()
                if dataset not in cfg['datasets']:return self.reply({'error':'Unknown dataset'},400)
                catalog=read_json(root(cfg,'annotation','catalogs',dataset+'.json'))
                return self.reply([s for s in catalog if search in s.casefold()][:100])
            return self.reply({'error':'not found'},404)
        def do_POST(self):
            try:
                if self.path!='/save':raise ValueError('Unknown endpoint')
                origin=self.headers.get('Origin')
                if origin and origin not in {f'http://127.0.0.1:{port}',f'http://localhost:{port}'}:raise ValueError('Cross-origin annotation writes are prohibited')
                if int(self.headers.get('Content-Length','0'))>200000:raise ValueError('Payload too large')
                data=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                if data['annotation_id'] not in ids:raise ValueError('Unknown task')
                plan=Plan.from_dict(data['plan'])
                required=set(Plan.__dataclass_fields__)-{'evidence','note'}
                if not required<=set(data['plan']):raise ValueError('Explicitly fill every semantic field; use null when unstated')
                with file_lock(str(labelpath)+'.lock'):
                    rows={r['annotation_id']:r for r in read_jsonl(labelpath)} if labelpath.exists() else {}
                    rows[data['annotation_id']]={'annotation_id':data['annotation_id'],'plan':plan.to_dict()}
                    write_jsonl(labelpath,rows.values())
                self.reply({'saved':True})
            except Exception as e:self.reply({'error':str(e)},400)
        def log_message(self,*args):pass
    print(f'Annotator {reviewer}: http://127.0.0.1:{port}  (use SSH port forwarding on a remote server)')
    HTTPServer(('127.0.0.1',port),Handler).serve_forever()
