"""Sweep C on the raw-X stem and test 15 vs. 7 fixed Gaussian responses."""
import argparse
import csv
from copy import deepcopy
from pathlib import Path
from time import monotonic

import torch
import numpy as np
from torch import nn

from . import compare_flow_raw_x_stem as raw
from . import compare_flow_adaln as gaussian
from . import sweep_flow_g_c_2048 as scan

base = raw.base
recipe = raw.recipe
cases = raw.cases
GRID = (0.,.25,.5,.75)
EXTRA_CENTERS = (-.9,-.7,-.45,-.2,.2,.45,.7,.9)
ARCHIVE = Path('.tmp/flow-raw-x-stem-2048-20261214/results/manifest.json')
INDEX = Path('docs/研究记录 Research Record/20261214-flow-raw-x-stem-2048/paired.csv')
WIDE = 'gaussian15'


class MoreGaussianX(gaussian.NormalizedProjection):
    def __init__(self, dim):
        super().__init__(dim,'joint')
        parent = raw.paired.pairing.parent.make_model(dim)
        self.endpoint = parent.endpoint
        self.register_buffer('x_extra_knots',torch.tensor(EXTRA_CENTERS),persistent=False)
        with torch.no_grad():
            original = parent.column_projection.detach()
            added = original.new_zeros(dim,len(EXTRA_CENTERS),original.shape[-1])
            self.column_projection = nn.Parameter(torch.cat((original,added),dim=1))

    def first_input(self, x, time, gate, label=None):
        raw_x = x.unsqueeze(-1)
        original = (-(raw_x-self.spatial_knots).square()/.65).exp()
        extra = (-(raw_x-self.x_extra_knots).square()/.65).exp()
        features = torch.cat((original,raw_x,extra),dim=-1)
        projected = torch.bmm((features*gate[:,None]).transpose(0,1),
                              self.column_projection).transpose(0,1)
        y4 = x.new_zeros(len(x),4)
        if label is not None:
            y8 = torch.cat(((-(label-self.spatial_knots).square()/.65).exp(),label),dim=1)
            y4 = y8@self.y_projection
        return torch.cat((projected.flatten(1),y4,self.time(time)),dim=1)


def verify():
    ref = raw.paired.pairing.parent.make_model(raw.DIM)
    wide = MoreGaussianX(raw.DIM)
    x,t,y = torch.randn(5,raw.DIM),torch.rand(5,1),torch.randn(5,1)
    assert wide.column_projection.shape == (raw.DIM,16,4)
    assert wide.endpoint[0].in_features == ref.endpoint[0].in_features == raw.DIM*4+4
    for k,v in ref.state_dict().items():
        if k!='column_projection':
            torch.testing.assert_close(v,wide.state_dict()[k],rtol=0,atol=0)
    torch.testing.assert_close(wide.first_input(x,t,wide.gate,y),ref.first_input(x,t,ref.gate,y))
    torch.testing.assert_close(wide(x,y,t),ref(x,y,t))
    torch.testing.assert_close(wide.column_norm(),ref.column_norm())
    wide(x,y,t).square().mean().backward()
    grad = wide.column_projection.grad[:,8:]
    assert torch.isfinite(grad).all() and grad.norm()>0
    print('CHECK 16->4 starts with equivalent forward and A; extra Gaussian channels have gradients',flush=True)


def protocol():
    meta = base.read(ARCHIVE)
    assert meta == raw.protocol()
    stamp = base.stamp(ARCHIVE)
    with INDEX.open(encoding='utf8') as f:
        rows = {Path(r['path']).stem:r for r in csv.DictReader(f) if r['arm']=='raw' and r['score']=='effective'}
    refs = {}
    for name,dim,case,_,_,identity in cases():
        r = rows[f'{name}-{raw.ARM}']
        path = Path(r['path'])
        data = base.read(path)
        sha = base.stamp(path)
        assert data['manifest_sha256']==stamp and data['identity']==identity and data['dim']==dim
        assert data['arm']==raw.ARM and data['c']==meta['c'] and sha==r['sha256']
        for key in ('effective','gate'):
            assert raw.paired.ranking(np.array(data['final'][key]['scores']),case['permutation'])==data['final'][key]
        refs[name] = dict(raw_path=path.as_posix(),raw_sha256=sha,original=meta['references'][name])
    assert len(refs)==len(rows)==12
    return dict(source=base.stamp(Path(__file__)),archive=stamp,references=refs,
                picker='lowest validation denoising MSE, excluding C=0',
                grid=list(GRID),wide_centers=list(EXTRA_CENTERS),
                **{k:meta[k] for k in ('gpu','torch','numpy','steps','lr','rho','c','dropout')})


def fit_raw_grid(todo, name, case, x, y, vx, vy, old, tags):
    if not todo:
        return
    perm = case['permutation']
    model = raw.RawXG(raw.DIM).cuda()
    opt,x_mse = recipe.warmup(model,x,y,vx,1500,3000)
    times,noisy = recipe.label_noise(vy,691,4)
    warm = raw.paired.readout(model,perm,vx,vy,times,noisy)
    assert warm==old['warm'] and x_mse==old['x_validation_mse']
    state = deepcopy(model.state_dict())
    opt_state = deepcopy(opt.state_dict())
    truth = np.argsort(perm)[:2].tolist()
    for factor,path in todo:
        c = factor*recipe.C
        print('START',path.stem,flush=True)
        started = monotonic()
        model.load_state_dict(state)
        opt.load_state_dict(deepcopy(opt_state))
        points,effective = scan.follow(model,opt,x,y,perm,truth,c)
        final = raw.paired.readout(model,perm,vx,vy,times,noisy)
        assert final['effective']==effective
        scan.check_path(dict(points=points,c=c,warm=warm['effective'],final=effective),perm)
        base.write_json(path,dict(**tags,arm='raw',factor=factor,c=c,warm=warm,final=final,
                                  points=points,seconds=monotonic()-started))
        print('DONE',name,'raw',factor,final['gate']['truth_ranks'],effective['truth_ranks'],
              'dev',round(final['dev'],4),flush=True)


def fit_wide(path, case, x, y, vx, vy, tags):
    print('START',path.stem,flush=True)
    started = monotonic()
    perm = case['permutation']
    model = MoreGaussianX(raw.DIM).cuda()
    opt,x_mse = recipe.warmup(model,x,y,vx,1500,3000)
    times,noisy = recipe.label_noise(vy,691,4)
    warm = raw.paired.readout(model,perm,vx,vy,times,noisy)
    result = raw.paired.finish(model,opt,'adaptive',x,y,vx,vy,perm,warm,times,noisy)
    base.write_json(path,dict(**tags,arm=WIDE,c=recipe.C,warm=warm,x_validation_mse=x_mse,
                              seconds=monotonic()-started,**result))
    print('DONE',path.stem,result['final']['gate']['truth_ranks'],result['final']['effective']['truth_ranks'],
          'dev',round(result['final']['dev'],4),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--out',type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    verify()
    meta = protocol()
    if args.check:
        return
    if args.out is None:
        parser.error('--out required')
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
        ref = meta['references'][name]
        assert base.stamp(Path(ref['raw_path']))==ref['raw_sha256']
        tags = dict(dim=dim,identity=identity,raw_reference=ref['raw_sha256'],manifest_sha256=stamp)
        todo = []
        for factor in GRID:
            path = args.out/f'{name}-raw-c{factor:g}.json'
            if path.exists():
                done = base.read(path)
                assert done['factor']==factor and done['c']==factor*meta['c']
                assert all(done[k]==v for k,v in tags.items())
            else:
                todo.append((factor,path))
        wide = args.out/f'{name}-{WIDE}.json'
        if wide.exists():
            done = base.read(wide)
            assert done['arm']==WIDE and done['c']==meta['c']
            assert all(done[k]==v for k,v in tags.items())
        if not todo and wide.exists():
            continue
        perm = case['permutation']
        x = torch.as_tensor(case['x'][:,perm],dtype=torch.float32,device='cuda')
        y = torch.as_tensor(2*case['y']-1,dtype=torch.float32,device='cuda')[:,None]
        tx,ty,vx,vy = x[train],y[train],x[dev],y[dev]
        fit_raw_grid(todo,name,case,tx,ty,vx,vy,base.read(Path(ref['raw_path'])),tags)
        if not wide.exists():
            fit_wide(wide,case,tx,ty,vx,vy,tags)


if __name__=='__main__':
    main()
