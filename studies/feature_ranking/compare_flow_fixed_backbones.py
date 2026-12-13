"""Fixed-C structural ablations using the joint AdaLN input and the original fit loop."""
import argparse
from pathlib import Path

import torch
from torch import nn
import numpy as np

from .compare_flow_fixed_c_512 import (
    C, POST, BASE_LR, core, fit, NormalizedProjection, H3Projection, stamp, read, write_json,
)
from .ranking_seed_sweep import generate_cases, digest

REF = Path('.tmp/flow-fixed-c-512-20261213/results')
HISTORY = {'A':Path('.tmp/flow-adaln-1024-20261213/results'),
           'F':Path('.tmp/flow-h3-1024-20261213/results')}
BASE = {'A':'joint', 'F':'scalar'}
LABEL = {'A':'AdaLN', 'B':'Residual', 'C':'SwiGLU', 'D':'RMSNorm', 'E':'Time MLP', 'F':'H3'}
WIDTH = 128


class BlockVariant(nn.ModuleList):
    """Keep the existing stem, output head and time modulation in the same positions."""
    def __init__(self, original, arm):
        assert arm in ('B','C') and len(original)==15
        layers=list(original)
        if arm=='C':
            # Preserve the normalized SiLU branch. A parallel value branch keeps width 128.
            layers[-1:-1]=[nn.Linear(WIDTH,WIDTH,bias=False) for _ in range(3)]
        super().__init__(layers)
        self.variant=arm

    def forward(self, inputs):
        time=inputs[:, -16:]
        h=self[1](self[0](inputs[:, :-16]))
        for k,i in enumerate((2,6,10)):
            skip=h
            h=self[i+1](self[i](h))
            gamma,beta=self[i+2](time).chunk(2,dim=-1)
            h=self[i+3](h*(1+gamma)+beta)
            if self.variant=='B':
                h=skip+h
            else:
                h=self[14+k](skip)*h
        return self[-1](h)


def make_model(dim, arm):
    if arm=='F':
        return H3Projection(dim,'scalar')
    model=NormalizedProjection(dim,'joint')
    if arm in ('B','C'):
        model.endpoint=BlockVariant(model.endpoint,arm)
    elif arm=='D':
        for i in (3,7,11):
            old=model.endpoint[i]
            assert isinstance(old,nn.LayerNorm) and not old.elementwise_affine
            model.endpoint[i]=nn.RMSNorm(WIDTH,eps=old.eps,elementwise_affine=False)
    elif arm=='E':
        model.time=nn.Sequential(nn.Linear(1,WIDTH),nn.SiLU(),nn.Linear(WIDTH,16))
    elif arm!='A':
        raise ValueError(arm)
    return model


def verify():
    for dim in (512,1024):
        ref=make_model(dim,'A')
        x,y,t=torch.randn(4,dim),torch.randn(4,1),torch.rand(4,1)
        main=ref.first_input(x,t,ref.gate,y)[:,:-16]
        for arm in LABEL:
            model=make_model(dim,arm)
            inputs=model.first_input(x,t,model.gate,y)
            assert model.endpoint[0].in_features==4*(dim+1)
            torch.testing.assert_close(inputs[:,:4*(dim+1)],main)
            torch.testing.assert_close(model.column_norm(),ref.column_norm())
            if arm!='F':
                for i in (0,2,4,6,8,10,12,-1):
                    for p,q in zip(ref.endpoint[i].parameters(),model.endpoint[i].parameters()):
                        torch.testing.assert_close(p,q,rtol=0,atol=0)
            if arm=='B':
                with torch.no_grad():
                    for i in (2,6,10):
                        model.endpoint[i].weight.zero_()
                        model.endpoint[i].bias.zero_()
                    expected=model.endpoint[-1](model.endpoint[1](model.endpoint[0](main)))
                    torch.testing.assert_close(model.endpoint(inputs),expected)
                model=make_model(dim,arm)
            if arm=='E':
                torch.testing.assert_close(model(x,y,t),ref(x,y,t))  # modulation starts at zero
            model(x,y,t).square().mean().backward()
            assert torch.isfinite(model.gate.grad).all() and model.gate.grad.norm()>0
            if arm=='C':
                assert all(model.endpoint[i].weight.grad.norm()>0 for i in (14,15,16))
            if arm=='D':
                assert all(isinstance(model.endpoint[i],nn.RMSNorm) for i in (3,7,11))
            print('CHECK',dim,arm,sum(p.numel() for p in model.endpoint.parameters())+
                  sum(p.numel() for p in model.time.parameters()))


def cases(task,seed,dim):
    data=list(generate_cases(seed,task,dim))[:2]
    for fold,case in enumerate(data):
        order=np.random.default_rng(15).permutation(case['train'])
        train,dev=order[128:],order[:128]
        assert len(train)==705 and len(dev)==128
        identity=dict(task=task,seed=seed,fold=fold,data_sha256=digest(case),
                      split_sha256=digest(dict(train=train,dev=dev)))
        key=f'{task}-seed{seed}-fold{fold}'
        old=read(REF/f'{key}-joint.json')['identity']
        assert identity['data_sha256']==old['big_sha256' if dim==1024 else 'data_sha256']
        assert identity['split_sha256']==old['split_sha256']
        yield key,case,train,dev,identity


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    verify()
    if args.check:
        return
    if args.out is None:
        parser.error('--out required')
    prior=read(REF/'manifest.json')
    cfg=prior['previous']
    assert cfg['steps']==[1500,3000,6000] and prior['c']==C and prior['warm_dropout']==.5 and prior['post_dropout']==0
    assert cfg['seeds']==[7,8,9] and cfg['folds']==[0,1] and cfg['lr']==BASE_LR and cfg['rho']==core.RHO
    assert cfg['torch']==str(torch.__version__) and cfg['numpy']==np.__version__ and cfg['gpu']==torch.cuda.get_device_name()
    assert prior['source']==stamp(Path(__file__).with_name('compare_flow_fixed_c_512.py'))
    for name,expected in cfg['sources'].items():
        file=Path('src/deep_regularization')/name if name=='feature_selection_data.py' else Path(__file__).with_name(name)
        assert stamp(file)==expected,name
    torch.cuda.set_per_process_memory_fraction(.25)
    args.out.mkdir(parents=True,exist_ok=True)
    meta=dict(prior=prior,arms=LABEL,dimensions=[512,1024],source=stamp(Path(__file__)))
    mpath=args.out/'manifest.json'
    if mpath.exists():
        assert read(mpath)==meta
    else:
        write_json(mpath,meta)
    for arms in ('ABC','DEF'):
        for seed in (8,9,7):
            for task in ('ring','xor'):
                for dim in (512,1024):
                    for key,case,train,dev,identity in cases(task,seed,dim):
                        perm=case['permutation']
                        x=torch.as_tensor(case['x'][:,perm],device='cuda',dtype=torch.float32)
                        y=torch.as_tensor(2*case['y']-1,device='cuda',dtype=torch.float32)[:,None]
                        for arm in arms:
                            if dim==512 and arm in BASE:
                                old=read(REF/f'{key}-{BASE[arm]}.json')
                                assert old['c']==C and all(old['identity'][k]==v for k,v in identity.items())
                                continue
                            label=f'{dim}-{key}-{arm}'
                            dest=args.out/f'{label}.json'
                            if dest.exists():
                                row=read(dest)
                                assert row['identity']==identity and row['arm']==arm and row['c']==C and row['dim']==dim
                                continue
                            print('START',label,flush=True)
                            model=make_model(dim,arm).cuda()
                            result=fit(model,x[train],y[train],x[dev],y[dev],perm,None)
                            if arm in BASE:
                                old=read(HISTORY[arm]/f'{key}-{BASE[arm]}.json')
                                assert old['identity']==identity
                                assert result['warm']['scores']==old['warmup']['scores']
                                assert result['warm']['dev']==old['warmup']['validation_mse']
                            write_json(dest,dict(dim=dim,arm=arm,c=C,identity=identity,**result))
                            print('DONE',label,result['warm']['truth_ranks'],'->',result['final']['truth_ranks'],
                                  result['final']['dev'],flush=True)
                            del model


if __name__=='__main__':
    main()
