"""Seven pinned RTDL tasks, matched downstream MLP and isolated mainline ablations."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import time

for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import torch
import numpy as np
from torch import nn
from sklearn.preprocessing import StandardScaler, QuantileTransformer

from . import replay_multiclass_benchmark as replay
from . import compare_discrete_label_extended as base
from . import compare_discrete_label_gpu as shared
from . import retrain_downstream_wide_matrix as wide
from . import compare_flow_joint_warmup_fair as fair
from . import run_downstream_baselines as baselines
from . import compare_downstream_matched_initialization as pairing
from .compare_label_duration import require, file_hash

SETS = replay.SETS
ARMS = shared.ARMS
METHODS = ('all','original',*ARMS,'lassonet','flex','rf','xgb','univariate',
           *(a+'-noadmm' for a in ARMS),*(a+'-raw' for a in ARMS))
NORMAL = dict(eye='standard', gesture='quantile', helena='standard', jannis='quantile',
              covtype='standard', otto='quantile', aloi='standard')
REFERENCE = Path('docs/记录 Records/研究记录 Research Record/20261226-multiclass-benchmark')
SOURCE_PATHS = [Path(__file__),Path(replay.__file__),Path(base.__file__),Path(shared.__file__),
                Path(wide.__file__),Path(fair.__file__),Path(baselines.__file__),Path(pairing.__file__),
                Path('studies/feature_ranking/admm_lr_flow_core.py'),
                Path('studies/feature_ranking/check_flow_fisher_init.py'),
                Path('studies/feature_ranking/ranking_lassoflexnet.py'),
                Path('src/deep_regularization/lassoflexnet.py'),
                Path('src/deep_regularization/discrete_label_flow.py')]
write = shared.write_json


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def raw_spatial(x):
    return x[...,None]


def raw_basis(x,t):
    return x[...,None] * shared.core.temporal_basis(t)[:,None,:]


class RawEndpoint(shared.core.ConditionalLabelEndpoint):
    """Keep the four local time responses, remove seven spatial Gaussian responses.

    Copy the original raw-channel weights, hidden blocks, label slots and gate.
    The first layer is smaller; this is an encoding/capacity ablation.
    """
    def __init__(self, source):
        nn.Module.__init__(self)
        self.dimension, self.classes = source.dimension, source.classes
        self.gate = nn.Parameter(source.gate.detach().clone())
        self.time = deepcopy(source.time)
        self.endpoint = deepcopy(source.endpoint)
        self.basis32 = raw_basis
        self.register_buffer('label_codes',source.label_codes.detach().clone())
        old = source.endpoint[0]
        first = nn.Linear(self.dimension*4+16+self.classes-1,old.out_features,device=old.weight.device)
        with torch.no_grad():
            index = torch.cat([torch.arange(j*32+28,j*32+32,device=old.weight.device)
                               for j in range(self.dimension)])
            first.weight[:,:self.dimension*4].copy_(old.weight[:,index])
            first.weight[:,self.dimension*4:].copy_(old.weight[:,self.dimension*32:])
            first.bias.copy_(old.bias)
        self.endpoint[0] = first

    def column_norm(self):
        return self.endpoint[0].weight[:,:self.dimension*4].reshape(-1,self.dimension,4).norm(dim=(0,2))


def categorical_model(initial,raw):
    if not raw:
        return base.CategoricalLabelEndpoint(initial,initial.classes).cuda()
    # Supply the existing adapter's32-channel constructor, retaining exactly the
    # learned raw slots. Its fresh class head uses the same fixed177 seed.
    expanded=deepcopy(initial)
    old=initial.endpoint[0]
    stem=nn.Linear(initial.dimension*32+16+initial.classes-1,old.out_features,device=old.weight.device)
    index=torch.cat([torch.arange(j*32+28,j*32+32,device=old.weight.device)
                     for j in range(initial.dimension)])
    with torch.no_grad():
        stem.weight.zero_()
        stem.weight[:,index]=old.weight[:,:initial.dimension*4]
        stem.weight[:,initial.dimension*32:].copy_(old.weight[:,initial.dimension*4:])
        stem.bias.copy_(old.bias)
    expanded.endpoint[0]=stem
    model=base.CategoricalLabelEndpoint(expanded,initial.classes).cuda()
    model.backbone=RawEndpoint(model.backbone)
    return model


@contextmanager
def spatial_mode(raw):
    original = shared.spatial
    shared.spatial = raw_spatial if raw else original
    try:
        yield
    finally:
        shared.spatial = original


def load_data(name, root):
    """Rebuild the pinned raw matrix and fit preprocessing only on training rows."""
    replay.np = np
    with replay.Snapshot() as snapshot:
        source = snapshot.data('inputs')[name]
        split = snapshot.arrays(f'neurips23/{name}/split')
    checked = replay.verify_raw(name,source,split,root,{})
    require(checked['raw_status']=='RTDL',f'Missing RTDL input {name}')
    folder = root/name
    prefix = 'N' if source['package']=='RTDL 2021' else 'X_num'
    original = np.concatenate([np.load(folder/f'{prefix}_{p}.npy',allow_pickle=False) for p in replay.PARTS])
    targets = np.concatenate([np.load(folder/f'y_{p}.npy',allow_pickle=False) for p in replay.PARTS])
    y = np.unique(targets,return_inverse=True)[1].astype(np.int64)
    ids = replay.split_indices(y)
    k = original.shape[1]
    noise = np.random.RandomState(0).randn(*original.shape)
    expanded = np.column_stack((original,noise))
    del original, noise
    x = {p:expanded[v].copy() for p,v in ids.items()}
    del expanded
    fill = np.nanmean(x['train'],axis=0)
    require(np.isfinite(fill).all(),'Unusable training feature mean')
    for value in x.values():
        rows,cols = np.where(np.isnan(value))
        value[rows,cols] = fill[cols]
    fit = x['train'].copy()
    if NORMAL[name]=='standard':
        transformer = StandardScaler()
    else:
        transformer = QuantileTransformer(output_distribution='normal',
            n_quantiles=max(min(len(fit)//30,1000),10),subsample=int(1e9),random_state=0)
        std = np.std(fit,axis=0,keepdims=True)
        fit += (1e-3 / np.maximum(std,1e-3))*np.random.default_rng(0).standard_normal(fit.shape)
    transformer.fit(fit)
    del fit
    x = {p:np.ascontiguousarray(transformer.transform(v),dtype=np.float32) for p,v in x.items()}
    yy = {p:y[v].copy() for p,v in ids.items()}
    require(all(np.isfinite(v).all() for v in x.values()),'Nonfinite transformed input')
    meta = dict(dataset=name,task='multiclass',original_width=k,expanded_width=2*k,
                classes=int(y.max())+1,normalization=NORMAL[name],split_sizes={p:len(v) for p,v in ids.items()},
                source=source['package'],raw_checks=checked,raw_sha256=source['raw'],
                expanded_train_before_normalization=source['inputs']['random_feats-50'],
                split_sha256={p:base.fingerprint(v) for p,v in ids.items()},
                x_sha256={p:base.fingerprint(v) for p,v in x.items()},
                y_sha256={p:base.fingerprint(v) for p,v in yy.items()},
                preprocessing='Pinned a02a7ee data_tools normalize, train-only means; quantile noise=1e-3',
                noise_seed=0,split_seed=0,selector_seed=0)
    return x,yy,meta


def protocol(root):
    ready = load_json(REFERENCE/'rtdl-ready-20261227.json')
    require(ready['verified_files']==49 and ready['ready_datasets']==7,'Data preparation not complete')
    return dict(version=1,datasets=list(SETS),methods=list(METHODS),data_root=str(root.resolve()),
                reference_commit=replay.REV,noise_fraction=.5,selected_count='k from 2k; all and original are references',
                source_sha256={str(p):file_hash(p) for p in SOURCE_PATHS},
                file_manifest_sha256=file_hash(REFERENCE/'rtdl-verified-20261227.csv'),
                model='Existing 32-channel 4-layer width128 MLP; raw ablation has4 channels',
                X_steps=1500,Y_steps=3000,ADMM_steps=6000,feature_dropout_warm=.5,
                formal_dropout=0.,lr=.001,rho=.03,admm_cadence=32,rank='A*abs(g), stable descending',
                auto='Existing 3 positive calibrated C, native validation endpoint minimum, first tie',
                downstream=dict(hidden=[384,256,128],dropout=.15,epochs=[5,20,40],batch=512,
                                seeds=[1,2,3],lr=.002,warmup_epochs=5,selection='validation accuracy first maximum'),
                ablation='Same Y checkpoint and optimizer for C0 noADMM, no Z/u penalty or updates; raw mapping removes spatial Gaussian responses and reduces first-layer capacity',
                baseline='Existing finite3-path Auto adapters, RF80 depth14, XGB180 depth5, F-test; report their separate search costs')


def checked_write(path,value):
    if path.exists():
        require(load_json(path)==value,f'Existing contract changed: {path}')
    else:
        write(path,value)


def save_checkpoint(path,payload):
    tmp=path.with_suffix('.partial')
    torch.save(payload,tmp)
    tmp.replace(path)


def feature_record(model,arm,x,y,k,z=None,u=None):
    r=base.features_readout(model,k,z=z,dual=u)
    r['validation_loss']=shared.validation(model,arm,x['val'],y['val'])
    require(math.isfinite(r['validation_loss']),'Nonfinite native validation')
    require(r['columns']==sorted(np.argsort(-np.asarray(r['scores']),kind='stable')[:k].tolist()),'Ranking changed')
    return r


def train_selection(folder,name,raw,arm,initial,x,y,meta):
    key=arm+('-raw' if raw else '')
    path=folder/f'{key}.json'
    if path.exists() and (raw or (folder/f'{arm}-noadmm.json').exists()):
        return
    start=time.perf_counter()
    model=deepcopy(initial) if arm==ARMS[1] else categorical_model(initial,raw)
    opt=shared.core.cuda_optimizer(model.parameters())
    shared.train_segment(model,arm,x['train'],y['train'],opt,3000,seed=17,dropout=.5)
    warm=feature_record(model,arm,x,y,meta['original_width'])
    warm_state,warm_opt=deepcopy(model.state_dict()),deepcopy(opt.state_dict())
    save_checkpoint(folder/f'{key}-warm.pt',dict(model=warm_state,optimizer=warm_opt,arm=arm,raw=raw))
    with torch.no_grad():
        grid=base.flow_penalties(model).tolist()
    trials=[]
    best=None
    for c in grid:
        model.load_state_dict(warm_state)
        opt.load_state_dict(deepcopy(warm_opt))
        segment,z,u=shared.train_segment(model,arm,x['train'],y['train'],opt,6000,seed=93,c=c,
            observe=lambda zz,uu:base.features_readout(model,meta['original_width'],z=zz,dual=uu))
        record=feature_record(model,arm,x,y,meta['original_width'],z,u)
        trials.append(dict(c=c,segment=segment,**record))
        if best is None or record['validation_loss']<best[0]:
            best=(record['validation_loss'],len(trials)-1,record)
            save_checkpoint(folder/f'{key}-selected.pt',dict(model=model.state_dict(),optimizer=opt.state_dict(),
                z=z,u=u,arm=arm,raw=raw,c=c))
    chosen=best[1]
    require(chosen==int(np.argmin([r['validation_loss'] for r in trials])),'Auto C selection')
    result=dict(dataset=name,method=key,arm=arm,raw=raw,grid=grid,selected_index=chosen,
                selected_c=grid[chosen],warmup=warm,candidates=trials,selected=best[2],
                seconds=time.perf_counter()-start,parameters=sum(p.numel() for p in model.parameters()))
    if not path.exists():
        write(path,result)
    else:
        require(load_json(path)['selected']['scores']==result['selected']['scores'],'Selection replay changed')
    if not raw and not (folder/f'{arm}-noadmm.json').exists():
        model.load_state_dict(warm_state)
        opt.load_state_dict(deepcopy(warm_opt))
        begin=time.perf_counter()
        segment,z,u=shared.train_segment(model,arm,x['train'],y['train'],opt,6000,seed=93,c=0.,
            observe=lambda zz,uu:base.features_readout(model,meta['original_width']))
        selected=feature_record(model,arm,x,y,meta['original_width'])
        save_checkpoint(folder/f'{arm}-noadmm-selected.pt',dict(model=model.state_dict(),optimizer=opt.state_dict(),arm=arm,raw=False,c=0.))
        write(folder/f'{arm}-noadmm.json',dict(dataset=name,method=arm+'-noadmm',selected=selected,
              warmup=warm,selected_c=0.,segment=segment,seconds=time.perf_counter()-begin,
              starts_from=f'{key}-warm.pt',admm_updates=0))
    print(f'SELECTED {name} {key} C={grid[chosen]:.7g} seconds={result["seconds"]:.1f}',flush=True)


def train_flows(folder,name,x,y,meta,raw):
    keys=[a+('-raw' if raw else '') for a in ARMS]
    if all((folder/f'{k}.json').exists() for k in keys) and (raw or all((folder/f'{a}-noadmm.json').exists() for a in ARMS)):
        return
    torch.manual_seed(0)
    initial=shared.make_gaussian_model(meta['expanded_width'],meta['classes']).cuda()
    if raw:
        initial=RawEndpoint(initial)
    with spatial_mode(raw):
        pre=base.pretrain(initial,x['train'],x['val'])
        write(folder/f'X-pretrain-{"raw" if raw else "gaussian"}.json',pre)
        for arm in ARMS:
            train_selection(folder,name,raw,arm,initial,x,y,meta)
            gc.collect()
            torch.cuda.empty_cache()
    del initial


def train_baselines(folder,name,x,y,meta):
    for method in ('all','original','lassonet','flex','rf','xgb','univariate'):
        target=folder/f'{method}.json'
        if target.exists():
            continue
        print(f'BASELINE {name} {method}',flush=True)
        start=time.perf_counter()
        if method in ('all','original'):
            columns=list(range(meta['expanded_width'] if method=='all' else meta['original_width']))
            extra={}
        else:
            columns,extra=baselines.select_features(method,x,y,meta,None)
            columns=sorted(map(int,columns))
        write(target,dict(dataset=name,method=method,selected=dict(columns=columns),extra=extra,
                          seconds=time.perf_counter()-start))
        print(f'BASELINE_DONE {name} {method} seconds={time.perf_counter()-start:.1f}',flush=True)
        gc.collect()
        torch.cuda.empty_cache()


def train_downstream(folder,name,x,y,meta):
    down=folder/'downstream'
    down.mkdir(exist_ok=True)
    for seed in (1,2,3):
        state=wide.shared_state(down,meta['expanded_width'],meta['classes'],seed)
        init_hash=pairing.tensor_stamp(state)
        expected=None
        seen={}
        for method in METHODS:
            source=folder/f'{method}.json'
            columns=load_json(source)['selected']['columns']
            path=down/f'{method}-seed{seed}.json'
            contract=dict(metadata=meta,columns=columns,seed=seed,init=init_hash,
                          epochs=[5,20,40],batch=512,lr=.002,warmup=5)
            if path.exists():
                result=load_json(path)
                require(result['contract']==contract,'Downstream contract changed')
            elif tuple(columns) in seen:
                result=dict(seen[tuple(columns)],method=method,reused_identical_mask=True)
                write(path,result)
            else:
                start=time.perf_counter()
                stream=torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    model=fair.wide_model(meta['expanded_width'],meta['classes']).cuda()
                    result=wide.train(model,state,x,y,meta,columns,seed,stream)
                torch.cuda.current_stream().wait_stream(stream)
                result=dict(result,contract=contract,method=method,seconds=time.perf_counter()-start)
                write(path,result)
                del model
            signatures=[(v['batch_rng'],v['dropout']) for v in result['validation']]
            if expected is None:
                expected=signatures
            require(signatures==expected,'Unpaired downstream random streams')
            seen[tuple(columns)]=result
            print(f'DOWNSTREAM {name} {method} seed={seed} accuracy={result["test"]["accuracy"]:.6f}',flush=True)
        del state


def report(output):
    rows=[]
    for name in SETS:
        for method in METHODS:
            for seed in (1,2,3):
                path=output/name/'downstream'/f'{method}-seed{seed}.json'
                if path.exists():
                    r=load_json(path)
                    rows.append(dict(dataset=name,method=method,seed=seed,
                        accuracy_pct=100*r['test']['accuracy'],selected_epoch=r['selected_epoch'],
                        init=r['contract']['init'],columns=r['contract']['columns']))
    with (output/'results.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['dataset','method','seed','accuracy_pct','selected_epoch','init','columns'])
        w.writeheader(); w.writerows(rows)
    return rows


def main():
    cli=argparse.ArgumentParser(__doc__)
    cli.add_argument('--data-root',type=Path,default=Path('E:/DreamSoul/shared/data/RTDL/deep-regularization-f662f68f'))
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--run',action='store_true')
    cli.add_argument('--datasets',nargs='+',choices=SETS,default=list(SETS))
    args=cli.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.output.mkdir(exist_ok=True,parents=True)
    current=protocol(args.data_root)
    if args.run:
        require((args.output/'protocol.json').exists(),'Run CPU preflight first')
    checked_write(args.output/'protocol.json',current)
    if args.run:
        require(torch.cuda.is_available(),'CUDA required')
        torch.cuda.set_per_process_memory_fraction(.40)
    for name in args.datasets:
        x,y,meta=load_data(name,args.data_root)
        folder=args.output/name
        folder.mkdir(exist_ok=True)
        checked_write(folder/'input.json',meta)
        if not args.run:
            print(f'INPUT_READY {name} {meta["split_sizes"]} d={meta["expanded_width"]} K={meta["classes"]}',flush=True)
            continue
        try:
            gx={k:torch.from_numpy(v).cuda() for k,v in x.items()}
            gy={k:torch.from_numpy(v).cuda() for k,v in y.items()}
            train_flows(folder,name,gx,gy,meta,False)
            train_flows(folder,name,gx,gy,meta,True)
            train_baselines(folder,name,x,y,meta)
            train_downstream(folder,name,gx,gy,meta)
            write(folder/'completed.json',dict(dataset=name,methods=list(METHODS),downstream=3*len(METHODS)))
        finally:
            gc.collect()
            torch.cuda.empty_cache()
        del gx,gy,x,y
        report(args.output)
    if args.run:
        rows=report(args.output)
        require(len(rows)==len(SETS)*len(METHODS)*3,'Incomplete seven-task matrix')
        write(args.output/'completed.json',dict(datasets=list(SETS),methods=list(METHODS),
                                               downstream_rows=len(rows)))


if __name__=='__main__':
    main()
