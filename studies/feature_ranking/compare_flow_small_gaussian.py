"""Compare three Gaussian X responses with and without a per-column projection."""
import argparse
import csv
from pathlib import Path
from time import monotonic

import torch
import numpy as np
from torch import nn

from . import compare_flow_without_a as fit
from . import compare_flow_g_pre_input_time as archive
from .compare_flow_adaln import NormalizedProjection

base = archive.base
recipe = fit.recipe
cases = fit.cases
ARMS = ('gaussian3-projected','gaussian3-direct')
CONTROLS = (archive.parent.ARM,archive.ARMS[0])
POSITIONS = (2,3,4,7)
PREVIOUS = Path('.tmp/flow-g-pre-input-time-20261214/results/manifest.json')
INDEX = Path('docs/研究记录 Research Record/20261214-flow-g-pre-input-time/paired.csv')


class SmallGaussianG(NormalizedProjection):
    def __init__(self, dim, direct):
        super().__init__(dim,'joint')
        original = archive.parent.make_model(dim)
        self.endpoint = original.endpoint
        self.direct = direct
        self.register_buffer('x_knots',self.spatial_knots[list(POSITIONS[:-1])],persistent=False)
        old = original.column_projection[:,list(POSITIONS)].detach()
        if direct:
            stem = self.endpoint[0]
            with torch.no_grad():
                w = stem.weight[:,:dim*4].reshape(128,dim,4).transpose(0,1)
                fused = w@old.transpose(1,2)
                stem.weight[:,:dim*4].copy_(fused.transpose(0,1).reshape(128,dim*4))
            del self.column_projection
        else:
            self.column_projection = nn.Parameter(old.contiguous())

    def x_basis(self, x):
        raw = x.unsqueeze(-1)
        return torch.cat(((-(raw-self.x_knots).square()/.65).exp(),raw),dim=-1)

    def first_input(self, x, time, gate, label=None):
        features = self.x_basis(x)*gate[:,None]
        if not self.direct:
            features = torch.bmm(features.transpose(0,1),self.column_projection).transpose(0,1)
        y4 = x.new_zeros(len(x),4)
        if label is not None:
            y8 = torch.cat(((-(label-self.spatial_knots).square()/.65).exp(),label),dim=1)
            y4 = y8@self.y_projection
        return torch.cat((features.flatten(1),y4,self.time(time)),dim=1)

    @torch.no_grad()
    def column_norm(self):
        if not self.direct:
            return super().column_norm()
        w = self.endpoint[0].weight[:,:self.dimension*4]
        return w.reshape(128,self.dimension,4).norm(dim=(0,2))


def verify():
    dim = 2048
    direct, projected = SmallGaussianG(dim,True), SmallGaussianG(dim,False)
    full = archive.DirectSpatialG(dim)
    x,y,t = torch.randn(7,dim),torch.randn(7,1),torch.rand(7,1)
    g = torch.rand(dim)
    a,b = [m.first_input(x,t,g,y) for m in (direct,projected)]
    assert a.shape==b.shape==(7,dim*4+20) and tuple(direct.gate.shape)==(dim,)
    torch.testing.assert_close(a[:,:dim*4].reshape(7,dim,4),direct.x_basis(x)*g[:,None])
    full_input = full.first_input(x,t,g,y)
    for index in set(range(8))-set(POSITIONS):
        full_input[:,:dim*8].reshape(7,dim,8)[:,:,index] = 0
    torch.testing.assert_close(direct.endpoint(a),projected.endpoint(b),rtol=1e-5,atol=1e-6)
    torch.testing.assert_close(direct.endpoint(a),full.endpoint(full_input),rtol=1e-5,atol=1e-6)
    torch.testing.assert_close(direct.column_norm(),projected.column_norm())
    for m in (direct,projected):
        pred = m(x,y,t)
        pred.square().mean().backward()
        assert torch.isfinite(m.gate.grad).all() and m.gate.grad.norm()>0
    assert projected.column_projection.grad.norm()>0
    counts = [sum(p.numel() for p in m.parameters()) for m in (direct,projected)]
    print('CHECK same initial effective matrix, A and predictions; parameter counts',counts,flush=True)


def protocol():
    prev = base.read(PREVIOUS)
    assert prev==archive.protocol()
    with INDEX.open(encoding='utf8') as file:
        rows = {(r['task'],int(r['seed']),int(r['fold']),r['arm']):r for r in csv.DictReader(file)
                if int(r['dim'])==2048 and r['arm'] in CONTROLS}
    refs = {}
    for name,dim,case,_,_,identity in cases():
        refs[name] = {}
        for arm in CONTROLS:
            row = rows[identity['task'],identity['seed'],identity['fold'],arm]
            path = Path(row['path'])
            q = base.read(path)
            assert base.stamp(path)==row['sha256'] and q['identity']==identity and q['dim']==dim
            assert q['arm']==arm and q['c']==prev['c']
            archive.prior.check_result(q,case['permutation'])
            assert q['final']['truth_ranks']==[int(row['x1']),int(row['x2'])]
            refs[name][arm] = dict(path=path.as_posix(),sha256=row['sha256'])
    assert len(refs)==12 and len(rows)==24
    return dict(source=base.stamp(Path(__file__)),previous=base.stamp(PREVIOUS),arms=list(ARMS),
                centers=[-.65,0.,.65],basis=[*POSITIONS],references=refs,
                **{k:prev[k] for k in ('gpu','torch','numpy','c','rho','lr','steps','dropout')})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    p.add_argument('--out',type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    verify()
    meta = protocol()
    if args.check:
        return
    if args.out is None:
        p.error('--out required')
    assert meta['gpu']==torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.25)
    args.out.mkdir(parents=True,exist_ok=True)
    manifest = args.out/'manifest.json'
    if manifest.exists():
        assert base.read(manifest)==meta
    else:
        base.write_json(manifest,meta)
    stamp = base.stamp(manifest)
    for name,dim,case,train,dev,identity in cases():
        perm = case['permutation']
        x = torch.as_tensor(case['x'][:,perm],dtype=torch.float32,device='cuda')
        y = torch.as_tensor(2*case['y']-1,dtype=torch.float32,device='cuda')[:,None]
        tx,ty,vx,vy = x[train],y[train],x[dev],y[dev]
        for arm in ARMS:
            path = args.out/f'{name}-{arm}.json'
            tags = dict(dim=dim,identity=identity,arm=arm,c=meta['c'],manifest_sha256=stamp)
            if path.exists():
                saved = base.read(path)
                assert all(saved[k]==v for k,v in tags.items())
                continue
            print('START',path.stem,flush=True)
            started = monotonic()
            model = SmallGaussianG(dim,arm=='gaussian3-direct').cuda()
            opt,x_mse = recipe.warmup(model,tx,ty,vx,1500,3000)
            times,noisy = recipe.label_noise(vy,691,4)
            warm = fit.readout(model,perm,vx,vy,times,noisy)
            result = fit.finish(model,opt,'adaptive',tx,ty,vx,vy,perm,warm,times,noisy)
            base.write_json(path,dict(**tags,warm=warm,x_validation_mse=x_mse,
                                      seconds=monotonic()-started,**result))
            print('DONE',path.stem,result['final']['gate']['truth_ranks'],
                  result['final']['effective']['truth_ranks'],flush=True)
            del model,opt


if __name__=='__main__':
    main()
