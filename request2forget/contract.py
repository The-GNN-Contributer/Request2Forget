from __future__ import annotations
import copy
import datetime as dt
import re
import unicodedata
from .semantics import Plan, validate_plan

SEMANTIC_FIELDS = tuple(k for k in Plan.__dataclass_fields__ if k not in {'evidence','note'})

def normalize_plan_object(obj):
    if not isinstance(obj,dict): raise ValueError('Expected one plan object, not input context')
    missing=set(SEMANTIC_FIELDS)-set(obj)
    if missing: raise ValueError('Missing explicit plan fields: '+', '.join(sorted(missing)))
    value=copy.deepcopy(obj); changes=[]
    for field in ('preserve_account','preserve_items'):
        x=value[field]
        if isinstance(x,str) and x.strip().lower() in {'true','false','null'}:
            value[field]={'true':True,'false':False,'null':None}[x.strip().lower()]
            changes.append(field+':literal_string_to_json_type')
    for field in ('rating_min','rating_max'):
        x=value[field]
        if isinstance(x,str) and re.fullmatch(r'-?\d+(?:\.\d+)?',x.strip()):
            value[field]=float(x);changes.append(field+':numeric_string_to_number')
    value.setdefault('note','');value.setdefault('evidence',{})
    return Plan.from_dict(value),changes

def public_key(name):
    return ' '.join(unicodedata.normalize('NFKC',str(name)).casefold().split())

def canonical_public(value, catalog):
    if value in catalog:return value
    matches=[x for x in catalog if public_key(x)==public_key(value)]
    if len(matches)==1:return matches[0]
    raise ValueError('Unknown or ambiguous catalog value: '+str(value))

def canonicalize_plan(plan,catalog,categories):
    value=plan.to_dict();changes=[]
    for field in ('items','exclude_items'):
        names=[]
        for old in value[field]:
            new=canonical_public(old,catalog);names.append(new)
            if new!=old:changes.append(field+':case_or_whitespace_catalog_normalization')
        value[field]=names
    if value['category'] is not None:
        old=value['category'];value['category']=canonical_public(old,categories)
        if old!=value['category']:changes.append('category:case_or_whitespace_catalog_normalization')
    return Plan.from_dict(value),changes

_ISO=re.compile(r'(?<!\d)(?:19|20)\d{2}-\d{2}-\d{2}(?!\d)')
_YEAR_SCOPE=re.compile(r'\b(?:during|in|from|for the year|in the year|during the year)\s+((?:19|20)\d{2})\b(?!-)',re.I)
_ALL_USERS=re.compile(r'\b(?:all users|every user|everyone(?:\x27s|’s)?|any user)\b',re.I)
_SELF=re.compile(r'\b(?:my|mine|our)\b|\bI\s+(?:wrote|posted|created|submitted|rated|am the owner)\b|\bbelong(?:ing)? to me\b',re.I)
_NEGATION=re.compile(r'\b(?:except|excluding|other than|but not)\b',re.I)


def coverage_issues(plan,text,catalog,categories=()):
    issues=[]; masked=text
    for name in sorted(catalog,key=len,reverse=True):
        if len(name)>3:masked=re.sub(re.escape(name),'[catalog item]',masked,flags=re.I)
    dates=_ISO.findall(masked)
    if dates and not (plan.date_from or plan.date_to):issues.append('omitted_explicit_date')
    if len(set(dates))>=2:
        if not plan.date_from or not plan.date_to:issues.append('omitted_date_boundary')
        elif ('between' in masked.lower() or re.search(r'\bfrom\b.+\b(?:to|through|until)\b',masked,re.I)):
            if plan.date_from!=min(dates) or plan.date_to!=max(dates):issues.append('inconsistent_explicit_date_range')
    year=_YEAR_SCOPE.search(masked)
    if year and not (plan.date_from and plan.date_to):issues.append('omitted_year_boundary')
    if year and plan.date_from and plan.date_to:
        y=year.group(1)
        if plan.date_from!=y+'-01-01' or plan.date_to!=y+'-12-31':issues.append('inconsistent_calendar_year_scope')
    if _ALL_USERS.search(text) and plan.owner!='all':issues.append('all_users_not_preserved')
    if re.search(r'\b(?:my|our)\s+(?:reviews?|ratings?)\b',text,re.I) and plan.owner!='self':issues.append('self_ownership_not_preserved')
    if _NEGATION.search(text) and not plan.exclude_items:issues.append('unrepresented_exclusion')
    if re.search(r'\b(?:at most|no more than|maximum(?: value)?(?: of)?|less than or equal to)\s+\d',text,re.I) and plan.rating_max is None:
        issues.append('omitted_rating_max')
    if re.search(r'\b(?:at least|minimum(?: value)?(?: of)?|greater than or equal to)\s+\d',text,re.I) and plan.rating_min is None:
        issues.append('omitted_rating_min')
    if re.search(r'\b(?:below|above|less than|more than|greater than)\s+\d',text,re.I):
        if not re.search(r'\b(?:less|greater) than or equal',text,re.I):issues.append('strict_rating_inequality_needs_supported_semantics')
    for field,subject in [('preserve_account',r'(?:my |the |our )?account'),('preserve_items',r'(?:the |my )?(?:movie|business|item)(?: records?|s)?')]:
        if re.search(r'\b(?:keep|retain|preserve|maintain)\s+'+subject,text,re.I) and getattr(plan,field) is not True:
            issues.append('omitted_explicit_'+field)
    if re.search(r'\b(?:all|every)\s+(?:(?:my|our|the)\s+)?(?:ratings?|reviews?)\b',text,re.I) and plan.quantity!='all':issues.append('all_quantifier_not_preserved')
    if plan.category and categories and plan.category not in categories:issues.append('unknown_category')
    for cat in categories:
        if re.search(r"(?:category|genre)\s+[\"']?"+re.escape(cat)+r"\b|\b"+re.escape(cat)+r"[\"']?\s+(?:category|genre)",text,re.I) and plan.category is None:
            issues.append('omitted_explicit_category')
    return list(dict.fromkeys(issues))


def validate_output_plan(plan,text,catalog,categories,require_evidence=True):
    ok,issues=validate_plan(plan,text,catalog,require_evidence)
    issues+=coverage_issues(plan,text,catalog,categories)
    unknown=set(plan.evidence)-set(SEMANTIC_FIELDS)
    if unknown:issues.append('unknown_evidence_fields:'+','.join(sorted(unknown)))
    return not issues,list(dict.fromkeys(issues))


def annotation_flags(plan,text,catalog,categories,target_ids):
    """Screen ALL labels without accessing the hidden generation specification."""
    flags=[]
    if plan.status!='resolved':return flags
    for field in ('items','exclude_items'):
        for name in getattr(plan,field):
            if name not in catalog:flags.append(field+': not an exact public-catalog value: '+name)
    if plan.category is not None and plan.category not in categories:flags.append('category: not an exact catalog category: '+plan.category)
    dates=_ISO.findall(text)
    if len(set(dates))>=2 and plan.date_from==plan.date_to:flags.append('two request dates but one-day annotated interval')
    if dates and any(d not in dates for d in (plan.date_from,plan.date_to) if d):flags.append('annotated date differs from explicit request date')
    if _NEGATION.search(text) and not plan.exclude_items:flags.append('exclusion wording without exclude_items; inspect meaning')
    if plan.owner=='self' and not _SELF.search(text):flags.append('self ownership without an explicit first-person cue; inspect context consistently')
    if target_ids==[]:flags.append('resolved label yields zero records; confirm genuine no-match versus catalog/transcription error')
    if plan.preserve_account is False or plan.preserve_items is False:flags.append('explicit node removal outside edge-only track')
    return list(dict.fromkeys(flags))
