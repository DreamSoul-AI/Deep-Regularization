"""Use a single raw X projection in the 2048-dimensional pre-G backbone."""
import argparse
import csv
from pathlib import Path
from time import monotonic

import torch
import numpy as np
from torch import nn

from . import compare_flow_without_a as paired

base = paired.base
recipe = paired.recipe
cases = paired.cases
DIM = 2048
ARM = 'raw-x-adaptive'
OLD = Path('.tmp/flow-without-a-2048-20261214/results/manifest.json')
INDEX = Path('docs/研究记录 Research Record/20261214-flow-without-a-2048/paired.csv')


class RawXG(paired.pairing.DirectSpatialG):
    def __init__(self, dim):
        super().__init__(dim)
        stem = self.endpoint[0]
        raw = nn.Linear(dim+4,stem.out_features)
        with torch.no_grad():
            raw.weight[:,:dim].copy_(stem.weight[:,:dim*8].reshape(128,dim,8)[:,:,7])
            raw.weight[:,dim:].copy_(stem.weight[:,dim*8:])
            raw.bias.copy_(stem.bias)
        self.endpoint[0] = raw

    def first_input(self, x, time, gate, label=None):
        y4 = x.new_zeros(len(x),4)
        if label is not None:
            y8 = torch.cat(((-(label-self.spatial_knots).square()/.65).exp(),label),dim=1)
            y4 = y8@self.y_projection
        return torch.cat((x*gate,y4,self.time(time)),dim=1)

    @torch.no_grad()
    def column_norm(self):
        return self.endpoint[0].weight[:,:self.dimension].norm(dim=0)


def verify():
    ref = paired.pairing.DirectSpatialG(DIM)
    model = RawXG(DIM)
    ref_params, model_params = dict(ref.named_parameters()),dict(model.named_parameters())
    assert ref_params.keys()==model_params.keys()
    for key in ref_params.keys()-{'endpoint.0.weight'}:
        torch.testing.assert_close(ref_params[key],model_params[key],rtol=0,atol=0)
    x,y,t = torch.randn(6,DIM),torch.randn(6,1),torch.rand(6,1)
    mask = torch.rand(DIM)
    ref_input = ref.first_input(x,t,mask,y)
    model_input = model.first_input(x,t,mask,y)
    assert model_input.shape==(6,DIM+20) and model.endpoint[0].in_features==DIM+4
    torch.testing.assert_close(model_input[:,:DIM],x*mask,rtol=0,atol=0)
    torch.testing.assert_close(model_input[:,DIM:],ref_input[:,-20:],rtol=0,atol=0)
    ref_input[:,:DIM*8].reshape(6,DIM,8)[:,:,:7].zero_()
    torch.testing.assert_close(model.endpoint(model_input),ref.endpoint(ref_input),rtol=1e-5,atol=2e-6)
    torch.testing.assert_close(model.column_norm(),model.endpoint[0].weight[:,:DIM].norm(dim=0))
    assert (model.column_norm()<=ref.column_norm()).all() and (model.column_norm()<ref.column_norm()).any()
    model(x,y,t).square().mean().backward()
    for weight in (model.gate,model.endpoint[0].weight,model.endpoint[2].modulation.weight):
        assert torch.isfinite(weight.grad).all() and weight.grad.norm()>0
    print('CHECK raw X weights fused from the original value coordinate; same Y/time and tail',
          'median A',ref.column_norm().median().item(),model.column_norm().median().item(),
          'parameters',sum(p.numel() for p in ref.parameters()),sum(p.numel() for p in model.parameters()),
          flush=True)


def protocol():
    previous = base.read(OLD)
    assert previous==paired.protocol()
    stamp = base.stamp(OLD)
    with INDEX.open(encoding='utf8') as f:
        indexed = {Path(r['source']).stem:r for r in csv.DictReader(f)
                   if r['arm']=='adaptive' and r['readout']=='effective'}
    refs = {}
    for name,dim,case,_,_,identity in cases():
        key = f'{name}-adaptive'
        row = indexed[key]
        path = Path(row['source'])
        raw = base.read(path)
        sha = base.stamp(path)
        assert sha==row['sha256'] and raw['identity']==identity and raw['dim']==dim
        assert raw['c']==previous['c'] and raw['manifest_sha256']==stamp and raw['archived_final_exact']
        for score in ('gate','effective'):
            final = raw['final'][score]
            assert paired.ranking(np.array(final['scores']),case['permutation'])==final
        refs[name] = dict(path=path.as_posix(),sha256=sha,identity=identity)
    assert len(refs)==len(indexed)==12
    return dict(source=base.stamp(Path(__file__)),previous=stamp,references=refs,arm=ARM,
                init='copy raw channel of original effective X weights',
                **{k:previous[k] for k in ('gpu','torch','numpy','steps','lr','rho','c','dropout')})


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
        ref = meta['references'][name]
        assert base.stamp(Path(ref['path']))==ref['sha256'] and identity==ref['identity']
        path = args.out/f'{name}-{ARM}.json'
        tags = dict(dim=dim,identity=identity,c=meta['c'],arm=ARM,reference=ref['sha256'],manifest_sha256=stamp)
        if path.exists():
            result = base.read(path)
            assert all(result[k]==v for k,v in tags.items())
            continue
        print('START',path.stem,flush=True)
        started = monotonic()
        perm = case['permutation']
        x = torch.as_tensor(case['x'][:,perm],dtype=torch.float32,device='cuda')
        y = torch.as_tensor(2*case['y']-1,dtype=torch.float32,device='cuda')[:,None]
        tx,ty,vx,vy = x[train],y[train],x[dev],y[dev]
        model = RawXG(dim).cuda()
        opt,x_mse = recipe.warmup(model,tx,ty,vx,1500,3000)
        times,noisy = recipe.label_noise(vy,691,4)
        warm = paired.readout(model,perm,vx,vy,times,noisy)
        result = paired.finish(model,opt,'adaptive',tx,ty,vx,vy,perm,warm,times,noisy)
        base.write_json(path,dict(**tags,seconds=monotonic()-started,x_validation_mse=x_mse,warm=warm,**result))
        print('DONE',path.stem,result['final']['gate']['truth_ranks'],
              result['final']['effective']['truth_ranks'],flush=True)
        del model,opt


if __name__=='__main__':
    main()
