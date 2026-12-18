"""Bridge from frozen, numeric training folds to unchanged MarkerMap author models."""
import ast
from functools import partial
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import types

import numpy as np
import torch
from torch.utils.data import DataLoader

REV='f15cefe2b6737b3b0f1abf31182fe9ae6af8a980'
NAMES={'MarkerMap':'mixed_mm','GlobalGate':'global_gate','ConcreteVAE':'concrete_vae'}
here=Path(__file__).resolve().parent


def dependency(name,source,defs):
    """Use just the author's data interface, without unrelated single-cell benchmark imports."""
    body=ast.parse(source.read_bytes()).body
    chosen=[a for a in body if isinstance(a,(ast.FunctionDef,ast.ClassDef)) and a.name in defs]
    assert len(chosen)==len(defs)
    m=types.ModuleType(name)
    m.__file__=str(source)
    m.__dict__.update(np=np,torch=torch,DataLoader=DataLoader,partial=partial)
    exec(compile(ast.Module(body=chosen,type_ignores=[]),str(source),'exec'),m.__dict__)
    sys.modules[name]=m
    return m


def load(root):
    sys.path.insert(0,str(root/'src'))
    import markermap
    folder=root/'src/markermap'
    markermap.other_models=dependency('markermap.other_models',folder/'other_models.py',{'BenchmarkableModel'})
    markermap.utils=dependency('markermap.utils',folder/'utils.py',{'get_dataloader'})
    vae=importlib.import_module('markermap.vae_models')
    assert Path(vae.__file__).resolve()==(folder/'vae_models.py').resolve()
    return vae


def config(root,method,d,k,c):
    # Read the exact constructor and training dictionaries from scripts/benchmark_k.py.
    tree=ast.parse((root/'scripts/benchmark_k.py').read_bytes())
    names={'input_size':d,'hidden_layer_size':256,'z_size':16,'num_classes':c,'k':k,
           'global_t':3.,'batch_norm':True,'gpus':None,'max_epochs':100,'precision':32}
    call,=[n.value for n in tree.body if isinstance(n,ast.Assign)
           and getattr(n.targets[0],'id','')==NAMES[method]]
    def convert(v):
        if isinstance(v,ast.Name):
            return names[v.id]
        return ast.literal_eval(v)
    args={a.arg:{ast.literal_eval(key):convert(v) for key,v in zip(a.value.keys,a.value.values)}
          for a in call.keywords}
    return call.func.value.attr,args['create_kwargs'],args['train_kwargs']


def split(n,seed):
    # 7:1 within the outer fitting partition. Avoid a singleton batch for BatchNorm.
    ix=np.random.RandomState(seed).permutation(n)
    end=int(n*7/8)
    if end%64==1:
        end-=1
    return ix[:end],ix[end:]


def fit(root,vae,method,x,y,k,seed):
    start=time.monotonic()
    np.random.seed(seed)
    torch.manual_seed(seed)
    tr,va=split(len(x),seed)
    name,create,params=config(root,method,x.shape[1],k,len(np.unique(y)))
    net=getattr(vae,name)(**create)
    train=vae.utils.get_dataloader(x[tr],y[tr],64,True)
    valid=vae.utils.get_dataloader(x[va],y[va],64,False)
    trainer=vae.train_model(net,train,valid,**params)
    chosen=net.markers().detach().cpu().numpy()
    assert len(chosen)==k and len(np.unique(chosen))==k
    assert 0<=chosen.min()<=chosen.max()<x.shape[1]
    assert all(torch.isfinite(p).all() for p in net.parameters())
    val=float(trainer.callback_metrics['val_loss'])
    assert np.isfinite(val)
    state=hashlib.sha256()
    for key,tensor in net.state_dict().items():
        state.update(key.encode())
        state.update(tensor.cpu().contiguous().numpy().tobytes())
    rec=dict(method=method,model=name,constructor=create,training=params,
             lr=float(net.lr),epochs=int(trainer.current_epoch),steps=int(trainer.global_step),
             seed=seed,train_rows=len(tr),validation_rows=len(va),val_loss=val,
             state=state.hexdigest(),seconds=round(time.monotonic()-start,3))
    return chosen,rec


if __name__=='__main__':
    torch.set_num_threads(1)
    path=Path(sys.argv[1]).resolve()
    vae=load(path)
    rng=np.random.default_rng(187)
    x=rng.normal(size=(360,64)).astype('f')
    y=rng.integers(0,2,size=len(x))
    tmp=Path.cwd()
    with tempfile.TemporaryDirectory() as d:
        os.chdir(d)
        try:
            for name in NAMES:
                ix,rec=fit(path,vae,name,x,y,4,100)
                print(name,ix,rec,flush=True)
        finally:
            os.chdir(tmp)
