from __future__ import annotations
import ast
import copy
import os
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from tqdm import tqdm,trange
from .common import atomic_json,require_gpu
from .graph import NativeGCN,dimensions,negative_pool
from .upstream import extract_definitions,verify


class Portability(ast.NodeTransformer):
    def __init__(self,method):self.method=method;self.log=[]
    def visit_Constant(self,node):
        if node.value=='cuda':
            self.log.append('device_literal_to_configured_device')
            return ast.copy_location(ast.Name(id='device',ctx=ast.Load()),node)
        return node
    def visit_Import(self,node):
        if any(a.name=='dgl' or a.name.startswith('dgl.') for a in node.names):
            self.log.append('dgl_sum_messages_to_torch_shim');return None
        return node
    def visit_If(self,node):
        if 'plt.' in ast.unparse(node) and isinstance(node.test,ast.Compare):
            self.log.append('remove_plot_only_diagnostic');return None
        return self.generic_visit(node)
    def visit_ClassDef(self,node):
        if node.name.endswith('Trainer') or node.name=='BadTeacherTrainerEmbed':
            node.body=[x for x in node.body if not isinstance(x,(ast.FunctionDef,ast.AsyncFunctionDef)) or x.name in {'__init__','train','train_fullbatch'}]
        return self.generic_visit(node)
    def visit_FunctionDef(self,node):
        if node.name=='train_fullbatch':
            if self.method=='gnndelete':
                start=end=None
                for i,s in enumerate(node.body):
                    targets={n.id for n in ast.walk(s) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store)}
                    if 'sdf1_all_pair_mask' in targets and start is None:start=i
                    if 'non_df_node_mask' in targets and end is None:end=i
                if start is None or end is None:raise RuntimeError('GNNDelete dead-mask source layout changed; review adapter')
                removed={'sdf1_all_pair_mask','sdf2_all_pair_mask','sdf1_all_pair_without_df_mask','sdf2_all_pair_without_df_mask','lower_mask'}
                live={n.id for s in node.body[end:] for n in ast.walk(s) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load)}
                if removed&live:raise RuntimeError('Masks are no longer dead; do not remove them')
                node.body=node.body[:start]+node.body[end:];self.log.append('remove_verified_unused_quadratic_masks')
            node.body.insert(0,ast.parse('best_epoch = -1').body[0])
        return self.generic_visit(node)
    def visit_For(self,node):
        if isinstance(node.target,ast.Name) and node.target.id=='epoch':
            node.body.insert(0,ast.parse('optimizer.zero_grad(set_to_none=True)').body[0])
            self.log.append('clear_gradients_at_epoch_start')
        return self.generic_visit(node)


class TorchMessageGraph:
    def __init__(self,edges,num_nodes):self.src,self.dst=edges;self.n=num_nodes;self.ndata={}
    def clone(self):return copy.deepcopy(self)
    def to(self,device):
        self.src=self.src.to(device);self.dst=self.dst.to(device)
        self.ndata={k:v.to(device) for k,v in self.ndata.items()};return self
    def remove_self_loop(self):
        keep=self.src!=self.dst;g=TorchMessageGraph((self.src[keep],self.dst[keep]),self.n);g.ndata=dict(self.ndata);return g
    def in_degrees(self):return torch.bincount(self.dst,minlength=self.n)
    def num_nodes(self):return self.n
    def update_all(self,message,reduce):
        source=self.ndata[message[1]];out=torch.zeros((self.n,*source.shape[1:]),device=source.device,dtype=source.dtype)
        out.index_add_(0,self.dst,source[self.src]);self.ndata[reduce[2]]=out


class BaseTrainer:
    def __init__(self,args):self.args=args;self.trainer_log={'log':[]}
    def eval(self,*a,**kw):raise RuntimeError('Native validation must be disabled; shared fixed-budget evaluation is external')


def _scatter(src,index,dim=0,dim_size=None,reduce='sum'):
    if dim!=0 or reduce not in {'sum','add'}:raise ValueError('Unsupported upstream scatter operation')
    size=int(index.max())+1 if dim_size is None and index.numel() else (dim_size or 0)
    out=torch.zeros((size,*src.shape[1:]),device=src.device,dtype=src.dtype);out.index_add_(0,index,src);return out


def model_classes(cfg):
    from torch_geometric.nn import GCNConv,GATConv
    base,_=verify(cfg,'gnndelete')
    ns={'torch':torch,'nn':nn,'F':F,'GCNConv':GCNConv,'GATConv':GATConv}
    extract_definitions(base/'framework/models/gcn.py',['GCN'],ns)
    extract_definitions(base/'framework/models/gat.py',['GAT'],ns)
    extract_definitions(base/'framework/models/deletion.py',['DeletionLayer','GCNDelete','GATDelete'],ns)
    return ns


def make_model(cfg,backbone,seed):
    from .common import set_seed
    set_seed(seed)
    if cfg['unlearning']['graph_backend']=='native_smoke':
        if cfg.get('paper_mode'):raise RuntimeError('Native smoke model is forbidden in paper mode')
        if backbone!='gcn':raise ValueError('Smoke only supports GCN')
        return NativeGCN(dimensions(cfg))
    return model_classes(cfg)[backbone.upper()](dimensions(cfg))


def _safe_mse(a,b):
    if a.numel()==0 and b.numel()==0:return (a.sum()+b.sum())*0
    return F.mse_loss(a,b)


def source_update(cfg,bundle,data,original,method,backbone,output_dir,experiment_seed=0):
    require_gpu(cfg['device']);device=torch.device(cfg['device']);u=cfg['unlearning']
    if not data.df_mask.any():return original,{'status':'empty_training_removal'}
    if not data.dr_mask.any():raise ValueError('No retained training records')
    if method=='inpo' and backbone!='gcn':raise ValueError('Inspected upstream INPO is GCN-only; no mislabeled GAT implementation')
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    args=SimpleNamespace(**vars(dimensions(cfg)),dataset='request2forget',gnn=backbone,epochs=u['unlearning_epochs'],
        valid_freq=u['unlearning_epochs']+1,checkpoint_dir=str(output_dir),loss_type='both_all',loss_fct='mse',alpha=u.get('alpha',.5),
        unlearning_model=method,df='edge',df_size=int(data.df_mask.sum()),random_seed=experiment_seed,eval_on_cpu=False)
    pool=negative_pool(bundle,max(1000,len(bundle.train_indices)),cfg['seed']+305).to(device)
    def typed_negatives(edge_index,num_nodes,num_neg_samples=None,**kwargs):
        n=int(num_neg_samples) if num_neg_samples is not None else edge_index.shape[1]
        ix=torch.randint(pool.shape[1],(n,),device=device)
        neg=pool[:,ix].clone()
        flip=torch.rand(n,device=device)<.5;neg[:,flip]=neg.flip(0)[:,flip]
        return neg
    ns={'torch':torch,'nn':nn,'F':F,'np':np,'os':os,'time':time,'tqdm':tqdm,'trange':trange,
        'Trainer':BaseTrainer,'KGTrainer':BaseTrainer,'device':device,'negative_sampling':typed_negatives,
        'get_loss_fct':lambda _: _safe_mse,'wandb_log':lambda *_:None,'wandb':SimpleNamespace(log=lambda *_:None)}
    patch=Portability(method)
    source_name='d2dgn' if method=='d2dgn_embed' else method
    source,provenance=verify(cfg,source_name)
    model=copy.deepcopy(original).to(device)
    for p in model.parameters():p.requires_grad_(True)
    if method=='gnndelete':
        classes=model_classes(cfg);cls=classes[backbone.upper()+'Delete']
        model=cls(args,mask_1hop=data.sdf_node_1hop_mask,mask_2hop=data.sdf_node_2hop_mask).to(device)
        missing,extra=model.load_state_dict(original.state_dict(),strict=False)
        if any(not k.startswith('deletion') for k in missing) or extra:raise RuntimeError('GNNDelete backbone conversion mismatch')
        for name,p in model.named_parameters():p.requires_grad_(name.startswith('deletion'))
        patch.log.append('zero_loss_for_empty_local_embedding_comparison')
        trainercls=extract_definitions(source/'framework/trainer/gnndelete_nodeemb.py',['GNNDeleteNodeembTrainer'],ns,patch)['GNNDeleteNodeembTrainer']
        train_model=model
    elif method=='d2dgn_embed':
        trainercls=extract_definitions(source/'framework/trainer/bad_teacher_embed.py',['BadTeacherTrainerEmbed'],ns,patch)['BadTeacherTrainerEmbed']
        teacher=copy.deepcopy(original).to(device).eval();dumb=make_model(cfg,backbone,experiment_seed+991).to(device).eval()
        train_model={'stu':model,'itchr':teacher,'dtchr':dumb}
    elif method=='inpo':
        from torch_geometric.utils import add_remaining_self_loops,degree
        ns.update(Linear=nn.Linear,Parameter=nn.Parameter,add_remaining_self_loops=add_remaining_self_loops,degree=degree,scatter=_scatter,
            Args=lambda:SimpleNamespace(num_layers=2,self_buff=8,k1=1.,k2=[.5,0.],k3=1),
            fn=SimpleNamespace(copy_u=lambda a,b:('copy_u',a,b),sum=lambda a,b:('sum',a,b)),dgl=SimpleNamespace(graph=TorchMessageGraph))
        extract_definitions(source/'framework/models/gcn.py',['GCN','GCN_encoder_scatter','propagate'],ns,patch)
        model=ns['GCN'](args).to(device);model.load_state_dict(original.state_dict(),strict=True)
        model.eval();original.eval()
        with torch.no_grad():
            a=model(data.x,data.train_pos_edge_index);b=original(data.x,data.train_pos_edge_index)
        if not torch.allclose(a,b,atol=2e-5,rtol=2e-4):raise RuntimeError('INPO GCN conversion differs from original; audit source normalization')
        native_nora=extract_definitions(source/'framework/nora.py',['nora'],ns)['nora']
        def nora_active(hp,model,graph,pyg,dev):
            active=pyg.train_pos_edge_index.flatten().unique(sorted=True)
            remap=torch.full((pyg.num_nodes,),-1,device=dev,dtype=torch.long);remap[active]=torch.arange(len(active),device=dev)
            ed=remap[pyg.train_pos_edge_index]
            d=SimpleNamespace(x=pyg.x[active].detach().clone(),train_pos_edge_index=ed)
            g=TorchMessageGraph((ed[0],ed[1]),len(active))
            value=native_nora(hp,model,g,d,dev)
            if not np.isfinite(value).all():raise FloatingPointError('Native INPO influence is non-finite. Recorded failure; no replacement with NPO or arbitrary scores.')
            out=np.zeros(pyg.num_nodes,dtype=np.float32);out[active.cpu().numpy()]=value
            return out
        ns['nora']=nora_active
        trainercls=extract_definitions(source/'framework/trainer/NPO.py',['NPOTrainer'],ns,patch)['NPOTrainer']
        patch.log.append('native_nora_on_active_training_nodes_zero_for_isolates')
        train_model=model
    else:raise ValueError(method)
    params=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.Adam(params,lr=u['unlearning_lr'])
    def finite_hook(optim,args_,kwargs_):
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in params):raise FloatingPointError('Non-finite upstream gradients')
    handle=optimizer.register_step_pre_hook(finite_hook)
    from .common import set_seed
    set_seed(experiment_seed+1001)
    trainer=trainercls(args);start=time.perf_counter()
    try:trainer.train_fullbatch(train_model,data,optimizer,args)
    finally:handle.remove()
    for name,p in model.state_dict().items():
        if not torch.isfinite(p).all():raise FloatingPointError(f'Non-finite upstream parameter {name}')
    meta={'method':method,'upstream_commit':provenance['commit'],'files':provenance['files'],
        'source_bodies_executed':True,'adaptation':'shared record-level edge protocol; NOT original-paper reproduction',
        'patches':sorted(set(patch.log)), 'additional_protocol_changes':['fixed epoch budget; native validation disabled','type-respecting fixed negative pool','record-preserving directed multiedges','shared original initialization and retained-graph inference'],
        'seconds':time.perf_counter()-start,'upstream_log':trainer.trainer_log}
    atomic_json(output_dir/'adapter_provenance.json',meta)
    model.eval();return model,meta
