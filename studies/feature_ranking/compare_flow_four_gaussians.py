"""Compare four symmetric Gaussian X responses plus raw X to the seven-response baseline."""
import argparse
from pathlib import Path

import torch
from torch import nn
import numpy as np

from . import compare_flow_g_pre_adaln as parent
from . import compare_flow_stem_interventions as paired
from . import compare_flow_frozen_a as prior
from .compare_flow_adaln import NormalizedProjection


base, recipe, core = prior.base, prior.recipe, prior.core
ARM = 'gaussian4-raw'
KEEP = (1,2,4,5,7)
ARCHIVE = Path('.tmp/flow-stem-interventions-20261215/results')
PROBE_STEPS = paired.PROBE_STEPS
OBSERVE_STEPS = paired.OBSERVE_STEPS


class FourGaussianG(NormalizedProjection):
    def __init__(self, dim):
        super().__init__(dim,'joint')
        original = parent.make_model(dim)
        self.endpoint = original.endpoint
        self.y_projection = original.y_projection
        self.column_projection = nn.Parameter(original.column_projection[:,KEEP,:].detach().contiguous())
        self.register_buffer('x_knots',self.spatial_knots[list(KEEP[:-1])],persistent=False)

    def first_input(self, x, time, gate, label=None):
        raw = x.unsqueeze(-1)
        spatial = torch.cat(((-(raw-self.x_knots).square()/.65).exp(),raw),dim=-1)
        x4 = torch.bmm((spatial*gate[:,None]).transpose(0,1),self.column_projection).transpose(0,1)
        y4 = x.new_zeros(len(x),4)
        if label is not None:
            y8 = torch.cat(((-(label-self.spatial_knots).square()/.65).exp(),label),dim=1)
            y4 = y8@self.y_projection
        return torch.cat((x4.flatten(1),y4,self.time(time)),dim=1)


def verify():
    dim = 8
    ref, model = parent.make_model(dim), FourGaussianG(dim)
    with torch.no_grad():
        ref.column_projection[:,sorted(set(range(8))-set(KEEP)),:] = 0
    x,y,t = torch.randn(7,dim),torch.randn(7,1),torch.rand(7,1)
    gate = torch.linspace(-.25,1.,dim)
    torch.testing.assert_close(model.first_input(x,t,gate,y),ref.first_input(x,t,gate,y))
    torch.testing.assert_close(model.column_norm(),ref.column_norm())
    assert model.column_projection.shape==(dim,5,4)
    assert model.endpoint[0].in_features==4*(dim+1)
    model(x,y,t).square().mean().backward()
    assert model.gate.grad.norm()>0 and model.column_projection.grad.norm()>0
    print('CHECK X row restriction, unchanged Y/time paths, Frobenius block and finite training gradients',flush=True)


def protocol():
    main = paired.ARCHIVE/'manifest.json'
    refs = base.read(main)
    assert refs==parent.protocol()
    old = base.read(ARCHIVE/'manifest.json')
    stamp,old_stamp = base.stamp(main),base.stamp(ARCHIVE/'manifest.json')
    sources = {}
    for name,dim,case,_,_,identity in parent.cases():
        previous = paired.ARCHIVE/f'{name}-{parent.ARM}.json'
        q = base.read(previous)
        previous_sha = base.stamp(previous)
        assert q['identity']==identity and q['manifest_sha256']==stamp and q['c']==recipe.C
        paired.check_result(q,case['permutation'])
        path = ARCHIVE/f'{name}-live.json'
        prior_live = base.read(path)
        assert prior_live['identity']==identity and prior_live['manifest_sha256']==old_stamp
        assert prior_live['reference']==previous_sha and old['refs'][name]['sha256']==previous_sha
        assert prior_live['final']['effective']['scores']==q['final']['scores']
        sources[name] = dict(path=path.as_posix(),sha256=base.stamp(path),identity=identity)
    assert len(sources)==24
    return dict(source=base.stamp(Path(__file__)),reference=old_stamp,refs=sources,
                basis=list(KEEP),centers=[-1.5,-.65,.65,1.5],observe=list(OBSERVE_STEPS),
                probes=list(PROBE_STEPS),**{k:refs[k] for k in ('c','rho','lr','gpu','torch','numpy','steps','dropout')})


def threshold(a):
    return (recipe.C/(a+1e-8)).clamp(*core.SOFT_PENALTY_BOUNDS)/core.RHO


def run_branch(model,opt,tx,ty,vx,vy,perm,t,yt):
    points, probes = [], []
    cols = np.argsort(perm)[:2].tolist()

    @torch.no_grad()
    def observe(step,z,dual,old_z,old_dual):
        a = model.column_norm()
        g = model.gate.detach()
        cut = threshold(a)
        scores = g.abs()*a
        order = scores.argsort(descending=True,stable=True)
        ranks = (order.argsort()[cols]+1).tolist()
        p = dict(step=step,ranks=ranks,g=g[cols].tolist(),a=a[cols].tolist(),threshold=cut[cols].tolist(),
                 threshold_median=cut.median().item(),active_z=int(z.count_nonzero()) if step else None)
        if step:
            assert torch.equal(z.ne(0),(g+old_dual).abs()>cut)
        points.append(p)
        if step in PROBE_STEPS:
            probes.append(dict(step=step,**prior.permutation_probe(model,vx,vy,perm)))

    core.fit_label_segment_cuda(model,tx,ty,opt,recipe.constant(opt),torch.Generator().manual_seed(77),
                               prior.STEPS,c=recipe.C,objective=core.clean_y_objective,raw_features=True,
                               observe=observe,observed_steps=OBSERVE_STEPS)
    final = prior.paired.readout(model,perm,vx,vy,t,yt)
    assert points[-1]['ranks']==final['effective']['truth_ranks']
    assert tuple(p['step'] for p in points)==OBSERVE_STEPS and tuple(p['step'] for p in probes)==PROBE_STEPS
    return dict(final=final,points=points,probes=probes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    verify()
    meta = protocol()
    if args.check:
        return
    if not args.out:
        p.error('--out required')
    assert torch.cuda.get_device_name()==meta['gpu']
    assert str(torch.__version__)==meta['torch'] and np.__version__==meta['numpy']
    torch.cuda.set_per_process_memory_fraction(.25)
    args.out.mkdir(parents=True,exist_ok=True)
    manifest = args.out/'manifest.json'
    if manifest.exists():
        assert base.read(manifest)==meta
    else:
        base.write_json(manifest,meta)
    stamp = base.stamp(manifest)
    cases = sorted(parent.cases(),key=lambda item:(-item[1],item[5]['task'],item[5]['seed'],item[5]['fold']))
    for name,dim,case,train,dev,identity in cases:
        source = meta['refs'][name]
        assert source['identity']==identity and base.stamp(Path(source['path']))==source['sha256']
        tags = dict(dim=dim,identity=identity,arm=ARM,reference=source['sha256'],manifest_sha256=stamp)
        dest = args.out/f'{name}-{ARM}.json'
        if dest.exists():
            saved = base.read(dest)
            assert all(saved[k]==v for k,v in tags.items())
            continue
        print('START',name,flush=True)
        perm = case['permutation']
        x = torch.as_tensor(case['x'][:,perm],dtype=torch.float32,device='cuda')
        y = torch.as_tensor(2*case['y']-1,dtype=torch.float32,device='cuda')[:,None]
        tx,ty,vx,vy = x[train],y[train],x[dev],y[dev]
        model = FourGaussianG(dim).cuda()
        opt,x_mse = recipe.warmup(model,tx,ty,vx,1500,3000)
        t,yt = recipe.label_noise(vy,691,4)
        warm = prior.paired.readout(model,perm,vx,vy,t,yt)
        result = run_branch(model,opt,tx,ty,vx,vy,perm,t,yt)
        assert result['points'][0]['ranks']==warm['effective']['truth_ranks']
        base.write_json(dest,dict(**tags,warm=warm,x_validation_mse=x_mse,**result))
        print('DONE',name,result['final']['effective']['truth_ranks'],
              'warm median',result['points'][0]['threshold_median'],'first active',result['points'][1]['active_z'],flush=True)
        del model,opt


if __name__=='__main__':
    main()
