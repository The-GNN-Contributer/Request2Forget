from __future__ import annotations
from collections import defaultdict
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from .common import safe_float


def set_metrics(reference,prediction,status='resolved'):
    gold,pred=set(reference),set(prediction);hit=len(gold&pred)
    if status not in {'resolved','no_match'}:
        return dict(exact_set=0.,precision=0.,recall=0.,missing=len(gold),extra=0,
                    reference_count=len(gold),predicted_count=0,coverage=0.,jaccard=0.)
    return dict(exact_set=float(gold==pred and status in {'resolved','no_match'}),
        precision=hit/len(pred) if pred else (1. if not gold else 0.),
        recall=hit/len(gold) if gold else 1.,
        missing=len(gold-pred),extra=len(pred-gold),reference_count=len(gold),predicted_count=len(pred),
        coverage=float(status in {'resolved','no_match'}),jaccard=hit/len(gold|pred) if gold|pred else 1.)


def auc(y,score):
    y=np.asarray(y);score=np.asarray(score)
    if len(set(y.tolist()))<2 or not np.isfinite(score).all():return None
    return safe_float(roc_auc_score(y,score))


def cluster_interval(rows,key,cluster='scenario_id',samples=1000,seed=17):
    groups=defaultdict(list)
    for r in rows:
        if r.get(key) is not None and np.isfinite(r[key]):groups[str(r[cluster])].append(float(r[key]))
    if not groups:return {'mean':None,'lo95':None,'hi95':None,'families':0,'rows':0}
    values=np.array([np.mean(v) for v in groups.values()]);rng=np.random.default_rng(seed)
    draws=np.array([rng.choice(values,size=len(values),replace=True).mean() for _ in range(samples)])
    return dict(mean=float(values.mean()),lo95=float(np.quantile(draws,.025)),hi95=float(np.quantile(draws,.975)),families=len(values),rows=sum(map(len,groups.values())))
