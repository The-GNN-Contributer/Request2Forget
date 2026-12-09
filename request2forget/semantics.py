from __future__ import annotations
import datetime as dt
import json
import math
import sqlite3
from dataclasses import asdict, dataclass, field
from typing import Any
from .data import build_db


@dataclass
class Plan:
    status: str = 'resolved'             # resolved, ambiguous, unsupported
    operation: str = 'delete_edges'     # delete_edges, delete_account, other
    owner: str = 'self'                 # self, all, unspecified
    items: list[str] = field(default_factory=list)  
    exclude_items: list[str] = field(default_factory=list)
    date_from: str | None = None
    date_to: str | None = None           # inclusive
    rating_min: float | None = None
    rating_max: float | None = None
    category: str | None = None
    quantity: str = 'all'               # all, one, unspecified
    preserve_account: bool | None = None
    preserve_items: bool | None = None
    evidence: dict[str, str] = field(default_factory=dict)
    note: str = ''

    def __post_init__(self):
        if self.status not in {'resolved','ambiguous','unsupported'}: raise ValueError('Invalid status')
        if self.operation not in {'delete_edges','delete_account','other'}: raise ValueError('Invalid operation')
        if self.owner not in {'self','all','unspecified'}: raise ValueError('Invalid owner restriction')
        if self.quantity not in {'all','one','unspecified'}: raise ValueError('Invalid quantity')
        for k in ['items','exclude_items']:
            value = getattr(self, k)
            if not isinstance(value, list) or any(not isinstance(v,str) for v in value): raise ValueError(k + ' must be a list of public strings')
        for k in ['date_from','date_to']:
            if getattr(self,k): dt.date.fromisoformat(getattr(self,k))
        if self.date_from and self.date_to and self.date_from > self.date_to: raise ValueError('Reversed dates')
        for k in ['rating_min','rating_max']:
            x = getattr(self,k)
            if x is not None and (isinstance(x,bool) or not isinstance(x,(float,int))): raise ValueError('Rating must be numeric or null')
            if x is not None and not math.isfinite(x):raise ValueError('Rating must be finite')
        if self.rating_min is not None and self.rating_max is not None and self.rating_min>self.rating_max:raise ValueError('Reversed rating range')
        if self.category is not None and not isinstance(self.category,str):raise ValueError('Category must be text or null')
        if not isinstance(self.evidence,dict) or any(not isinstance(k,str) or not isinstance(v,str) for k,v in self.evidence.items()):raise ValueError('Evidence must map field names to quoted text')
        for k in ['preserve_account','preserve_items']:
            if getattr(self,k) is not None and not isinstance(getattr(self,k),bool): raise ValueError(k+' must be boolean or null')

    @classmethod
    def from_dict(cls, x: dict) -> 'Plan':
        if not isinstance(x, dict): raise ValueError('Plan must be a JSON object')
        unknown = set(x) - set(cls.__dataclass_fields__)
        if unknown: raise ValueError(f'Unknown plan fields {unknown}')
        return cls(**x)

    def to_dict(self): return asdict(self)

    def semantic(self):
        x = self.to_dict(); x.pop('note'); x.pop('evidence')
        x['items'] = sorted(set(x['items'])); x['exclude_items'] = sorted(set(x['exclude_items']))
        return x


def matches(row: dict, plan: Plan, requester: str) -> bool:
    if plan.owner == 'self' and row['owner'] != requester: return False
    if plan.items and row['item_name'] not in plan.items: return False
    if row['item_name'] in plan.exclude_items: return False
    if plan.date_from and row['date'] < plan.date_from: return False
    if plan.date_to and row['date'] > plan.date_to: return False
    if plan.rating_min is not None and row['rating'] < plan.rating_min: return False
    if plan.rating_max is not None and row['rating'] > plan.rating_max: return False
    if plan.category and plan.category not in row['categories']: return False
    return True


def reference_python(rows: list[dict], plan: Plan, requester: str) -> list[str]:
    if plan.status != 'resolved' or plan.owner == 'unspecified': raise ValueError('A unique reference cannot be assigned to ambiguous intent')
    if plan.operation != 'delete_edges': raise ValueError('This experiment supports edge deletion only; node requests are explicit out-of-scope cases')
    result = sorted(r['record_id'] for r in rows if matches(r,plan,requester))
    if plan.quantity != 'all' and len(result) > 1: raise ValueError('A singular/unspecified request matches multiple records')
    return result


def reference_sql(plan: Plan, requester: str) -> tuple[str, list]:
    clauses, params = [], []
    if plan.owner == 'self': clauses.append('owner = ?'); params.append(requester)
    if plan.items:
        clauses.append('item_name IN ('+','.join('?' for _ in plan.items)+')'); params += plan.items
    if plan.exclude_items:
        clauses.append('item_name NOT IN ('+','.join('?' for _ in plan.exclude_items)+')'); params += plan.exclude_items
    for col,op,value in [('date','>=',plan.date_from),('date','<=',plan.date_to),('rating','>=',plan.rating_min),('rating','<=',plan.rating_max)]:
        if value is not None: clauses.append(f'{col} {op} ?'); params.append(value)
    if plan.category:
        clauses.append('EXISTS (SELECT 1 FROM json_each(records.categories) WHERE json_each.value = ?)'); params.append(plan.category)
    return 'SELECT record_id FROM records' + (' WHERE '+' AND '.join(clauses) if clauses else '') + ' ORDER BY record_id', params


def independently_checked_targets(rows, plan, requester, connection=None):
    py = reference_python(rows, plan, requester)
    own = connection is None
    con = build_db(rows) if own else connection
    sql, params = reference_sql(plan, requester)
    sq = sorted(r[0] for r in con.execute(sql,params))
    if own: con.close()
    if py != sq: raise AssertionError('Independent Python and SQL reference implementations disagree')
    return py


def validate_plan(plan: Plan, text: str, catalog: list[str], require_evidence=True) -> tuple[bool,list[str]]:
    issues = []
    if plan.status != 'resolved': issues.append(plan.status)
    if plan.operation != 'delete_edges': issues.append('unsupported_operation')
    if plan.owner == 'unspecified': issues.append('unspecified_owner')
    if plan.preserve_items is False or plan.preserve_account is False:
        issues.append('node_deletion_outside_edge_track')
    for name in plan.items + plan.exclude_items:
        if name not in catalog: issues.append('unknown_item:' + name)
    if require_evidence:
        required = ['operation','owner','quantity']
        required += [k for k in ['items','exclude_items','date_from','date_to','rating_min','rating_max','category','preserve_account','preserve_items'] if getattr(plan,k) not in (None, [], '')]
        for key in required:
            span = plan.evidence.get(key)
            if not span or span.casefold() not in text.casefold(): issues.append('missing_verbatim_evidence:'+key)
    return not issues, issues


def safe_query(con: sqlite3.Connection, query: str, params: dict, max_steps=5000000) -> list[str]:
    if not isinstance(query,str) or not query.lstrip().upper().startswith(('SELECT','WITH')):
        raise ValueError('Only SELECT/WITH read-only queries are accepted')
    calls = 0
    def progress():
        nonlocal calls
        calls += 1000
        return int(calls > max_steps)
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
    def authorize(action,a,b,db,trigger):
        if action not in allowed: return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_READ and a not in {'records','json_each'}: return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_FUNCTION and (b or a or '').lower() in {'load_extension','writefile','readfile'}: return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK
    con.set_authorizer(authorize); con.set_progress_handler(progress,1000)
    try:
        cur = con.execute(query, params)
        if len(cur.description or []) != 1: raise ValueError('Query must return one record_id column')
        result = cur.fetchall()
        if any(len(r)!=1 or not isinstance(r[0],str) for r in result): raise ValueError('Invalid query output')
        return sorted(set(r[0] for r in result))
    finally:
        con.set_authorizer(None); con.set_progress_handler(None,0)
