"""Test an intermediate projected width, with the same starting effective input."""
import argparse
import csv
from pathlib import Path
from time import monotonic

import torch
from torch import nn

from . import compare_flow_g_pre_input_time as pair
from .compare_flow_adaln import NormalizedProjection

prior = pair.prior
base = pair.base
cases = pair.cases
ARM = 'G-pre-width6'
WIDE = 6
REFERENCES = (pair.parent.ARM,pair.ARMS[0])
INDEX = Path('docs/研究记录 Research Record/20261214-flow-g-pre-input-time/paired.csv')
INPUT_TIME_RUN = Path('.tmp/flow-g-pre-input-time-20261214/results/manifest.json')


class WidthSixG(NormalizedProjection):
    def __init__(self, dim):
        super().__init__(dim,'joint')
        self.endpoint=prior.ls.ResidualEndpoint(self.endpoint,'G')
        for i in prior.BLOCKS:
            old=self.endpoint[i]
            block=pair.parent.PreAdaLNBlock((old.before,old.norm,old.modulation,old.after),'G')
            block.scale=old.scale
            self.endpoint[i]=block

        stem=self.endpoint[0]
        widened=nn.Linear(dim*WIDE+4,stem.out_features)
        projection=self.column_projection.detach()
        complement=torch.linalg.qr(projection,mode='complete').Q[:,:,4:WIDE]
        # Keep the original spatial directions. The two new directions use
        # their RMS column norm, and start with zero downstream coefficients.
        basis_scale=projection.square().sum(dim=(1,2),keepdim=True).sqrt()/2
        self.column_projection=nn.Parameter(torch.cat((projection,complement*basis_scale),dim=-1))
        with torch.no_grad():
            blocks=widened.weight[:,:dim*WIDE].reshape(stem.out_features,dim,WIDE)
            blocks.zero_()
            blocks[:,:,:4].copy_(stem.weight[:,:dim*4].reshape(stem.out_features,dim,4))
            widened.weight[:,dim*WIDE:].copy_(stem.weight[:,dim*4:])
            widened.bias.copy_(stem.bias)
        self.endpoint[0]=widened

    @torch.no_grad()
    def column_norm(self):
        weight=self.endpoint[0].weight
        blocks=weight[:,:self.dimension*WIDE].reshape(weight.shape[0],self.dimension,WIDE).transpose(0,1)
        return (blocks @ self.column_projection.transpose(1,2)).norm(dim=(1,2))


def verify(dim):
    ref,model=pair.parent.make_model(dim),WidthSixG(dim)
    old,new=dict(ref.named_parameters()),dict(model.named_parameters())
    assert old.keys()==new.keys()
    for k in old.keys()-{'endpoint.0.weight','column_projection'}:
        torch.testing.assert_close(new[k],old[k],rtol=0,atol=0)
    assert sum(p.numel() for p in new.values())-sum(p.numel() for p in old.values())==272*dim
    stem=model.endpoint[0].weight
    complement=model.column_projection[:,:,4:]
    torch.testing.assert_close(ref.column_projection.transpose(1,2)@complement,
                               torch.zeros(dim,4,2),rtol=0,atol=4e-7)
    assert torch.all(complement.norm(dim=1)>0)
    x,y,t=torch.randn(5,dim),torch.randn(5,1),torch.rand(5,1)
    torch.testing.assert_close(model.first_input(x,t,model.gate,y)[:,-20:],
                               ref.first_input(x,t,ref.gate,y)[:,-20:],rtol=0,atol=0)
    torch.testing.assert_close(model.column_norm(),ref.column_norm())
    torch.testing.assert_close(model(x,y,t),ref(x,y,t),rtol=1e-5,atol=2e-6)
    model(x,y,t).square().mean().backward()
    grad=stem.grad[:,:dim*WIDE].reshape(stem.shape[0],dim,WIDE)
    assert torch.isfinite(grad).all() and grad[:,:,4:].norm()>0
    print('CHECK',dim,'matched initial prediction, A and Y; extra columns receive gradients',
          sum(p.numel() for p in new.values()),flush=True)


def protocol():
    previous=base.read(INPUT_TIME_RUN)
    assert previous==pair.protocol()
    input_time_stamp=base.stamp(INPUT_TIME_RUN)
    with INDEX.open(encoding='utf8') as f:
        rows={Path(r['path']).stem:r for r in csv.DictReader(f) if r['arm'] in REFERENCES}
    refs={}
    for label,dim,case,_,_,identity in cases():
        refs[label]={}
        for arm in REFERENCES:
            row=rows[f'{label}-{arm}']
            path=Path(row['path'])
            raw=base.read(path)
            assert raw['c']==previous['c'] and raw['dim']==dim and raw['identity']==identity and raw['arm']==arm
            expected=previous['previous'] if arm==REFERENCES[0] else input_time_stamp
            assert raw['manifest_sha256']==expected and base.stamp(path)==row['sha256']
            prior.check_result(raw,case['permutation'])
            assert raw['final']['truth_ranks']==[int(row['x1']),int(row['x2'])]
            refs[label][arm]=dict(path=path.as_posix(),sha256=row['sha256'])
    assert len(refs)==24 and all(len(v)==2 for v in refs.values())
    return dict(source=base.stamp(Path(__file__)),previous=input_time_stamp,index=base.stamp(INDEX),
                references=refs,arm=ARM,width=WIDE,
                **{k:previous[k] for k in ('gpu','torch','numpy','steps','lr','rho','c','dropout')})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path)
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for dim in pair.parent.matches.DIMS:
        verify(dim)
    meta=protocol()
    print('CHECK 48 old pairings, split and ranking verified',flush=True)
    if args.check:
        return
    if not args.out:
        p.error('--out required')
    assert torch.cuda.get_device_name()==meta['gpu']
    torch.cuda.set_per_process_memory_fraction(.25)
    args.out.mkdir(parents=True,exist_ok=True)
    manifest=args.out/'manifest.json'
    if manifest.exists():
        assert base.read(manifest)==meta
    else:
        base.write_json(manifest,meta)
    stamp=base.stamp(manifest)
    for label,dim,case,train,dev,identity in cases():
        perm=case['permutation']
        path=args.out/f'{label}-{ARM}.json'
        tags=dict(dim=dim,identity=identity,arm=ARM,c=meta['c'],manifest_sha256=stamp)
        if path.exists():
            raw=base.read(path)
            assert all(raw[k]==v for k,v in tags.items())
            prior.check_result(raw,perm)
            continue
        print('START',path.stem,flush=True)
        started=monotonic()
        x=torch.as_tensor(case['x'][:,perm],device='cuda',dtype=torch.float32)
        y=torch.as_tensor(2*case['y']-1,device='cuda',dtype=torch.float32)[:,None]
        model=WidthSixG(dim).cuda()
        result=base.fit(model,x[train],y[train],x[dev],y[dev],perm,None)
        prior.check_result(result,perm)
        base.write_json(path,dict(**tags,seconds=monotonic()-started,**result))
        print('DONE',path.stem,result['warm']['truth_ranks'],'->',result['final']['truth_ranks'],flush=True)
        del model


if __name__=='__main__':
    main()
