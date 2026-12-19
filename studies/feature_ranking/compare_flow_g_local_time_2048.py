"""Restore the four per-column time responses in G, holding the 4-wide input blocks."""
import argparse
import csv
from pathlib import Path
from time import monotonic

import torch
from torch import nn
import numpy as np

from . import compare_flow_gq_depth_time as prior
from .compare_flow_adaln import NormalizedProjection

base = prior.base
DIMS = (2048, 1024)
TASKS = ('ring', 'xor')
FOLDS = (0, 1)
SEEDS = (7, 8, 9)
ANCHOR = .5
ARM = 'G-local-time'
INDEX = Path('docs/研究记录 Research Record/20261214-flow-gq-depth-time/paired.csv')
PREVIOUS = Path('.tmp/flow-depth-time-20261214/results/manifest.json')


class LocalTimeG(NormalizedProjection):
    def __init__(self, dim):
        super().__init__(dim, 'joint')
        self.endpoint = prior.ls.ResidualEndpoint(self.endpoint, 'G')
        # Recover exactly the 32->4 initializer that G contracts at t=.5.
        gen = torch.Generator().manual_seed(23)
        raw = torch.randn(dim, 32, 4, generator=gen)
        self.column_projection = nn.Parameter(torch.linalg.qr(raw).Q.contiguous())
        self.register_buffer('anchor_response', self.time_response(torch.tensor([[ANCHOR]]))[0],
                             persistent=False)

    def time_response(self, t):
        return (-(t - self.time_knots).square() / .10).exp()

    def first_input(self, x, time, gate, label=None):
        spatial = torch.cat(((-(x.unsqueeze(-1)-self.spatial_knots).square()/.65).exp(),
                             x.unsqueeze(-1)), dim=-1)
        local = (spatial.unsqueeze(-1) * self.time_response(time)[:,None,None,:]).flatten(-2)
        x4 = torch.bmm((local * gate[:,None]).transpose(0,1), self.column_projection).transpose(0,1)
        if label is None:
            y4 = x.new_zeros(len(x),4)
        else:
            y_features = torch.cat(((-(label-self.spatial_knots).square()/.65).exp(),label),dim=1)
            y4 = y_features @ self.y_projection
        return torch.cat((x4.flatten(1),y4,self.time(time)),dim=1)

    @torch.no_grad()
    def column_norm(self):
        # Express A in the same eight spatial channels as G, at the same
        # reference time used by G's original initializer. All times share g.
        projection = self.column_projection.reshape(self.dimension,8,4,4)
        spatial_map = (projection * self.anchor_response[None,None,:,None]).sum(dim=2)
        blocks = self.endpoint[0].weight[:,:self.dimension*4].reshape(128,self.dimension,4).transpose(0,1)
        return (blocks @ spatial_map.transpose(1,2)).norm(dim=(1,2))


def verify(dim):
    g = prior.model_for(dim,'G')
    m = LocalTimeG(dim)
    gp,mp = dict(g.named_parameters()),dict(m.named_parameters())
    assert list(gp) == list(mp)
    assert m.column_projection.shape == (dim,32,4)
    for name in gp:
        if name != 'column_projection':
            torch.testing.assert_close(mp[name],gp[name],rtol=0,atol=0)
    x, y, t = torch.randn(4,dim),torch.randn(4,1),torch.full((4,1),ANCHOR)
    mid = m.first_input(x,t,m.gate,y)
    assert mid.shape == (4,4*(dim+1)+16)
    torch.testing.assert_close(mid,g.first_input(x,t,g.gate,y))
    torch.testing.assert_close(m(x,y,t),g(x,y,t))
    torch.testing.assert_close(m.column_norm(),g.column_norm(),rtol=0,atol=0)
    early = torch.full_like(t,.2)
    shifted = m.first_input(x,early,m.gate,y)
    assert not torch.allclose(mid[:,:dim*4],shifted[:,:dim*4])
    torch.testing.assert_close(shifted[:,-20:],g.first_input(x,early,g.gate,y)[:,-20:],rtol=0,atol=0)
    assert torch.count_nonzero(m.first_input(x,early,m.gate)[:,-20:-16]) == 0
    m(x,y,early).square().mean().backward()
    for p in (m.gate,m.column_projection,m.endpoint[0].weight):
        assert torch.isfinite(p.grad).all() and p.grad.norm()>0
    print('CHECK',dim,'initial X/Y/score match at t=.5, same stem and nonzero gradients',flush=True)


def cases():
    for dim in DIMS:
        for seed in SEEDS:
            for task in TASKS:
                for key,case,train,dev,identity in prior.cases(dim,task,seed):
                    yield f'{dim}-{key}',dim,case,train,dev,identity


def protocol():
    source = base.read(PREVIOUS)
    assert source == prior.protocol()
    with INDEX.open(encoding='utf-8-sig') as file:
        rows={Path(r['path']).stem:r for r in csv.DictReader(file)
              if r['arm']=='G' and int(r['dim']) in DIMS}
    references = {}
    for name,dim,case,_,_,identity in cases():
        row=rows[f'{name}-G']
        path=Path(row['path'])
        r=base.read(path)
        assert r['dim']==dim and r['arm']=='G' and r['identity']==identity==source['inputs'][name]
        assert r['c']==source['c'] and base.stamp(path)==row['sha256']
        prior.check_result(r,case['permutation'])
        assert r['final']['truth_ranks']==[int(row['x1']),int(row['x2'])]
        references[name]=dict(path=path.as_posix(),sha256=row['sha256'],identity=identity)
    assert len(references)==24
    return dict(source=base.stamp(Path(__file__)), previous=base.stamp(PREVIOUS),
                index=base.stamp(INDEX), references=references, anchor=ANCHOR, arm=ARM,
                **{key:source[key] for key in ('gpu','torch','numpy','steps','lr','rho','c','dropout')})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for dim in DIMS:
        verify(dim)
    meta=protocol()
    print('CHECK 24 archived baseline rankings and shared data/splits',flush=True)
    if args.check:
        return
    if not args.out:
        parser.error('--out required')
    assert meta['gpu']==torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.25)
    args.out.mkdir(parents=True,exist_ok=True)
    manifest=args.out/'manifest.json'
    if manifest.exists():
        assert base.read(manifest)==meta
    else:
        base.write_json(manifest,meta)
    stamp=base.stamp(manifest)
    for name,dim,case,train,dev,identity in cases():
        perm=case['permutation']
        ref=meta['references'][name]
        assert ref['identity']==identity and base.stamp(Path(ref['path']))==ref['sha256']
        dest=args.out/f'{name}-{ARM}.json'
        tags=dict(dim=dim,identity=identity,arm=ARM,c=meta['c'],reference=ref['sha256'],manifest_sha256=stamp)
        if dest.exists():
            result=base.read(dest)
            assert all(result[k]==v for k,v in tags.items())
            prior.check_result(result,perm)
            continue
        print('START',dest.stem,flush=True)
        started=monotonic()
        x=torch.as_tensor(case['x'][:,perm],device='cuda',dtype=torch.float32)
        y=torch.as_tensor(2*case['y']-1,device='cuda',dtype=torch.float32)[:,None]
        model=LocalTimeG(dim).cuda()
        result=base.fit(model,x[train],y[train],x[dev],y[dev],perm,None)
        prior.check_result(result,perm)
        base.write_json(dest,dict(**tags,seconds=monotonic()-started,**result))
        print('DONE',dest.stem,result['warm']['truth_ranks'],'->',result['final']['truth_ranks'],flush=True)
        del model


if __name__=='__main__':
    main()
