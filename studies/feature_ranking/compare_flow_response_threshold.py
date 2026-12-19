"""Use empirical stem-response RMS in the ADMM threshold at a matched median."""
import argparse
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch
import numpy as np

from . import compare_flow_threshold_components as components
from .compare_flow_response_norm import response_norm


prior = components.prior
base, core, recipe = prior.base, prior.core, prior.recipe
ARCHIVE = Path('.tmp/flow-threshold-components-2048-20261215/results')
ARMS = ('live', 'response-rms')
PROBE_STEPS = (0, 256, 512, 1024, 1536, 2048, 2560, 3328, 4096, 4704, 5120, 6000)


@torch.no_grad()
def training_moments(model, x):
    moments = []
    for values in x.T.split(128):
        raw = values.unsqueeze(-1).double()
        phi = torch.cat(((-(raw-model.spatial_knots.double()).square()/.65).exp(), raw), dim=-1)
        moments.append(phi.transpose(1, 2) @ phi / len(x))
    return torch.cat(moments)


@torch.no_grad()
def rms_from_moments(model, moments):
    dim = model.dimension
    first = model.endpoint[0].weight
    width = model.column_projection.shape[-1]
    w = first[:, :dim*width].reshape(first.shape[0], dim, width).transpose(0, 1)
    matrix = (w @ model.column_projection.transpose(1, 2)).double()
    return ((matrix @ moments)*matrix).sum(dim=(1, 2)).clamp_min(0).sqrt()


def match_median(nominal, target):
    return nominal*(target/nominal.median())


def check():
    components.check()
    model = prior.paired.pairing.parent.make_model(8)
    x = torch.rand((17,8), generator=torch.Generator().manual_seed(29))*2-1
    expected = response_norm(model, x)
    actual = rms_from_moments(model, training_moments(model, x))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    nominal = components.threshold(actual, recipe.C)
    cut = match_median(nominal, 0.75)
    torch.testing.assert_close(cut.median(), cut.new_tensor(.75))
    torch.testing.assert_close(cut/cut.median(), nominal/nominal.median())
    print('CHECK cached response matches prior RMS; rescaling preserves threshold ratios', flush=True)


def protocol():
    archive = ARCHIVE/'manifest.json'
    parent = components.protocol()
    assert base.read(archive)==parent
    stamp = base.stamp(archive)
    refs = {}
    for name in parent['refs']:
        path = ARCHIVE/f'{name}.json'
        result = base.read(path)
        assert result['manifest_sha256']==stamp and result['arms'][0]['arm']=='live'
        assert tuple(p['step'] for p in result['arms'][0]['points'])==prior.STAGE_STEPS
        refs[name] = dict(path=path.as_posix(), sha256=base.stamp(path))
    assert len(refs)==6 and set(PROBE_STEPS)<=set(prior.STAGE_STEPS)
    return dict(source=base.stamp(Path(__file__)), archive=stamp, refs=refs,
                arms=list(ARMS), probe_steps=list(PROBE_STEPS),
                **{k:parent[k] for k in ('core','gpu','torch','numpy','c','rho','lr','steps','dropout')})


def run_branch(model, opt, arm, x, y, vx, vy, perm, t, yt, moments, live_points):
    cols = np.argsort(perm)[:2].tolist()
    trace = {key:x.new_empty((prior.STEPS,model.dimension)) for key in ('gate','task_grad','total_grad')}
    trace['lr'] = x.new_empty(prior.STEPS)
    updates, points, probes = [], [], []

    @torch.no_grad()
    def update(m, z, u, c, *, soft_threshold=True):
        assert soft_threshold
        ref_median = live_points[len(updates)+1]['median']
        a = m.column_norm()
        rms = rms_from_moments(m, moments)
        if arm=='live':
            cut = components.threshold(a, c)
        else:
            nominal = components.threshold(rms.float(), c)
            cut = match_median(nominal, ref_median)
        torch.testing.assert_close(cut.median(),cut.new_tensor(ref_median),rtol=1e-6,atol=0)
        center = m.gate+u
        if arm=='live':
            prior.paired.original_update(m,z,u,c)
        else:
            components.update_with_threshold(m,z,u,c,cut)
        assert torch.equal(z.ne(0),center.abs()>cut)
        min_penalty, max_penalty = core.SOFT_PENALTY_BOUNDS
        updates.append(dict(median=cut.median().item(), threshold=cut[cols].tolist(),
                            z=z[cols].tolist(),active_z=int(z.count_nonzero()),
                            outside_original_bounds=int(((cut<min_penalty/core.RHO)|(cut>max_penalty/core.RHO)).sum()),
                            a=a[cols].tolist(),rms=rms[cols].tolist()))

    @torch.no_grad()
    def observe(step, z, u, old_z, old_u):
        gate = model.gate.detach()
        a = model.column_norm()
        scores = a*gate.abs()
        order = scores.argsort(descending=True,stable=True)
        ranks = (order.argsort()[cols]+1).tolist()
        strongest_noise = next(j for j in order[:3].tolist() if j not in cols)
        point = dict(step=step,g=gate[cols].tolist(),ranks=ranks,
                     margin=(scores[cols].min()-scores[strongest_noise]).item())
        if step:
            point.update(updates[-1])
        points.append(point)
        if step in PROBE_STEPS:
            probes.append(dict(step=step, **prior.permutation_probe(model,vx,vy,perm)))

    with patch.object(core,'update_ratio_admm',update):
        core.fit_label_segment_cuda(model,x,y,opt,recipe.constant(opt),torch.Generator().manual_seed(77),
                                   prior.STEPS,c=recipe.C,objective=core.clean_y_objective,raw_features=True,
                                   gate_trace=trace,observe=observe,observed_steps=prior.STAGE_STEPS)
    assert len(updates)==len(live_points)-1 and tuple(p['step'] for p in probes)==PROBE_STEPS
    final = prior.paired.readout(model,perm,vx,vy,t,yt)
    assert points[-1]['ranks']==final['effective']['truth_ranks']
    gate = trace['gate'][:,cols].cpu()
    assert torch.isfinite(gate).all()
    torch.testing.assert_close(trace['lr'],torch.full_like(trace['lr'],recipe.BASE_LR),rtol=0,atol=0)
    return dict(arm=arm,final=final,points=points,gate_trace=gate.tolist(),probes=probes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    check()
    meta = protocol()
    if args.check:
        return
    if not args.out:
        parser.error('--out required')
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
    frozen_root = components.ARCHIVE
    for name,dim,case,train,dev,identity in prior.paired.cases():
        if name not in meta['refs']:
            continue
        reference = meta['refs'][name]
        path = Path(reference['path'])
        assert base.stamp(path)==reference['sha256']
        archived = base.read(path)
        frozen = base.read(frozen_root/f'{name}.json')
        assert archived['identity']==frozen['identity']==identity
        tags = dict(dim=dim,identity=identity,reference=reference['sha256'],manifest_sha256=stamp)
        dest = args.out/f'{name}.json'
        if dest.exists():
            saved = base.read(dest)
            assert all(saved[k]==v for k,v in tags.items()) and tuple(a['arm'] for a in saved['arms'])==ARMS
            continue
        perm = case['permutation']
        x = torch.as_tensor(case['x'][:,perm],dtype=torch.float32,device='cuda')
        y = torch.as_tensor(2*case['y']-1,dtype=torch.float32,device='cuda')[:,None]
        tx,ty,vx,vy = x[train],y[train],x[dev],y[dev]
        print('WARM',name,flush=True)
        model = prior.paired.pairing.parent.make_model(dim).cuda()
        opt, xmse = recipe.warmup(model,tx,ty,vx,1500,3000)
        t,yt = recipe.label_noise(vy,691,4)
        assert prior.paired.readout(model,perm,vx,vy,t,yt)==frozen['warm']
        assert xmse==frozen['x_validation_mse']
        moments = training_moments(model,tx)
        torch.testing.assert_close(rms_from_moments(model,moments),response_norm(model,tx),rtol=1e-8,atol=1e-9)
        state,opt_state = deepcopy(model.state_dict()),deepcopy(opt.state_dict())
        live = archived['arms'][0]
        arms = []
        for arm in ARMS:
            print('START',name,arm,flush=True)
            model.load_state_dict(state)
            opt.load_state_dict(deepcopy(opt_state))
            result = run_branch(model,opt,arm,tx,ty,vx,vy,perm,t,yt,moments,live['points'])
            if arm=='live':
                assert result['final']==live['final'] and result['gate_trace']==live['gate_trace']
                assert result['probes'][0]==dict(step=0,**frozen['warm_probe'])
                assert result['probes'][-1]==dict(step=prior.STEPS,**frozen['arms'][0]['probe'])
            arms.append(result)
            print('DONE',name,arm,result['final']['effective']['truth_ranks'],flush=True)
        assert arms[0]['points'][0]==arms[1]['points'][0] and arms[0]['probes'][0]==arms[1]['probes'][0]
        base.write_json(dest,dict(**tags,arms=arms))
        del model,opt,state,opt_state


if __name__=='__main__':
    main()
