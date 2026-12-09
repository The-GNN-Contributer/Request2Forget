from __future__ import annotations
import copy
from dataclasses import dataclass
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .common import digest,set_seed


class GraphData(SimpleNamespace):
    def to(self,device):
        for key,value in vars(self).items():
            if isinstance(value,torch.Tensor):setattr(self,key,value.to(device))
        return self
    def clone(self):return copy.deepcopy(self)


class NativeGCN(nn.Module):
    def __init__(self,args):
        super().__init__();self.lin1=nn.Linear(args.in_dim,args.hidden_dim);self.lin2=nn.Linear(args.hidden_dim,args.out_dim)
    def propagate(self,x,edge):
        n=len(x);loops=torch.arange(n,device=x.device)
        src=torch.cat([edge[0],loops]);dst=torch.cat([edge[1],loops])
        degree=torch.bincount(dst,minlength=n).to(x.dtype).clamp_min(1)
        norm=degree[src].rsqrt()*degree[dst].rsqrt()
        result=torch.zeros_like(x);result.index_add_(0,dst,x[src]*norm[:,None]);return result
    def forward(self,x,edge_index,return_all_emb=False):
        z1=self.propagate(self.lin1(x),edge_index);z2=self.propagate(self.lin2(F.relu(z1)),edge_index)
        return (z1,z2) if return_all_emb else z2
    def decode(self,z,pos_edge_index,neg_edge_index=None):
        e=pos_edge_index if neg_edge_index is None else torch.cat([pos_edge_index,neg_edge_index],1)
        return (z[e[0]]*z[e[1]]).sum(-1)


@dataclass
class GraphBundle:
    rows:list
    data:GraphData
    users:list
    items:list
    record_edges:torch.Tensor
    record_index:dict
    train_indices:list
    val_indices:list
    test_indices:list
    forbidden:set

    def edge_tensor(self,ids):
        ix=[self.record_index[r] for r in ids if r in self.record_index]
        return self.record_edges[:,ix]


def make_bundle(rows,cfg):
    users=sorted({r['owner'] for r in rows});items=sorted({r['item'] for r in rows})
    mapping={u:i for i,u in enumerate(users)};mapping.update({v:i+len(users) for i,v in enumerate(items)})
    e=torch.tensor([[mapping[r['owner']],mapping[r['item']]] for r in rows],dtype=torch.long).T.contiguous()
    indices={s:[i for i,r in enumerate(rows) if r['split']==s] for s in ['train','val','test']}
    tr=e[:,indices['train']];full=torch.cat([tr,tr.flip(0)],1)
    generator=torch.Generator().manual_seed(cfg['seed']+93)
    d=cfg['unlearning']['feature_dim'];x=torch.randn(len(mapping),d,generator=generator)/max(d,1)**.5
    if d>=2:
        x[:len(users),:2]=torch.tensor([1.,0.]);x[len(users):,:2]=torch.tensor([0.,1.])
    data=GraphData(x=x,edge_index=full,train_pos_edge_index=full,num_nodes=len(mapping))
    return GraphBundle(rows,data,users,items,e,{r['record_id']:i for i,r in enumerate(rows)},indices['train'],indices['val'],indices['test'],{(int(a),int(b)) for a,b in e.T})


def negative_pool(bundle:GraphBundle,count:int,seed:int):
    rng=np.random.default_rng(seed);nusers=len(bundle.users);nitems=len(bundle.items)
    available=nusers*nitems-len(bundle.forbidden)
    if available<=0:raise ValueError('No unobserved user-item pairs for link prediction')
    count=min(count,available);result=set();attempts=0
    while len(result)<count:
        n=min(max((count-len(result))*2,128),200000)
        us=rng.integers(0,nusers,size=n);vs=rng.integers(nusers,nusers+nitems,size=n)
        for a,b in zip(us,vs):
            key=(int(a),int(b))
            if key not in bundle.forbidden:result.add(key)
            if len(result)==count:break
        attempts+=1
        if attempts>10000:raise RuntimeError('Negative sampling exhausted on dense graph; lower count')
    return torch.tensor(sorted(result),dtype=torch.long).T


def deletion_data(bundle,deleted_ids,device):
    data=bundle.data.clone()
    target=set(deleted_ids);df=torch.tensor([bundle.rows[i]['record_id'] in target for i in bundle.train_indices],dtype=torch.bool)
    data.df_mask=torch.cat([df,df]);data.dr_mask=~data.df_mask
    data.directed_df_edge_index=bundle.record_edges[:,[i for i in bundle.train_indices if bundle.rows[i]['record_id'] in target]]
    n=data.num_nodes;e=data.train_pos_edge_index
    front=torch.zeros(n,dtype=torch.bool);front[data.directed_df_edge_index.flatten()]=True
    one=front.clone()
    if e.numel():one[e[1,front[e[0]]]]=True
    two=one.clone()
    if e.numel():two[e[1,one[e[0]]]]=True
    data.sdf_node_1hop_mask=one;data.sdf_node_2hop_mask=two
    data.sdf_mask=two[e[0]]&two[e[1]]
    return data.to(device)


def dimensions(cfg):
    u=cfg['unlearning'];return SimpleNamespace(in_dim=u['feature_dim'],hidden_dim=u['hidden_dim'],out_dim=u['embedding_dim'],dropout=0.)


def train_original(cfg,bundle,model,remove_ids,seed,epochs=None,train_override=None):
    set_seed(seed);device=cfg['device'];u=cfg['unlearning']
    model.to(device);data=bundle.data.clone().to(device)
    if train_override is None:
        retained=[i for i in bundle.train_indices if bundle.rows[i]['record_id'] not in set(remove_ids)]
    else:retained=list(train_override)
    if not retained:raise ValueError('All training records removed; task undefined for this training protocol')
    pos=bundle.record_edges[:,retained].to(device);mp=torch.cat([pos,pos.flip(0)],1)
    pool=negative_pool(bundle,max(len(retained),u['evaluation_negatives']),cfg['seed']+305).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=u['lr'],weight_decay=u['weight_decay'])
    losses=[]
    for epoch in range(epochs or u['original_epochs']):
        model.train();optimizer.zero_grad(set_to_none=True)
        z=model(data.x,mp)
        choice=torch.randint(pool.shape[1],(len(retained),),device=device);neg=pool[:,choice]
        logits=model.decode(z,pos,neg);labels=torch.cat([torch.ones(pos.shape[1],device=device),torch.zeros(neg.shape[1],device=device)])
        loss=F.binary_cross_entropy_with_logits(logits,labels)
        if not torch.isfinite(loss):raise FloatingPointError('Non-finite original/retraining loss')
        loss.backward();optimizer.step();losses.append(float(loss.detach()))
    model.eval();return model,losses


def embeddings(model,bundle,remove_ids,device):
    data=deletion_data(bundle,remove_ids,device)
    model.eval()
    with torch.no_grad():z=model(data.x,data.train_pos_edge_index[:,data.dr_mask])
    if not torch.isfinite(z).all():raise FloatingPointError('Non-finite model embeddings')
    return z
