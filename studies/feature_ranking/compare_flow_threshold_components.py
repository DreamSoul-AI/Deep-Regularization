"""Separate the median and cross-column ratios of the adaptive ADMM threshold."""
import argparse
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch
import numpy as np

from . import compare_flow_frozen_a as prior

base, core, recipe = prior.base, prior.core, prior.recipe
ARMS = ('live', 'median-only', 'ratios-only')
ARCHIVE = Path('.tmp/flow-frozen-a-2048-20261215/final')
N_STEPS = prior.STEPS


def threshold(a, c):
    return (c/(a+1e-8)).clamp(*core.SOFT_PENALTY_BOUNDS)/core.RHO


def update_with_threshold(model, z, dual, c, cut):
    center = model.gate+dual
    shrunk = center.sign()*(center.abs()-cut).clamp_min(0)
    coefficient = (c/core.RHO)*shrunk.abs().sum()/(shrunk.norm()+1e-8).pow(3).clamp_min(1e-10)
    z.copy_(shrunk*core.cubic_scale(coefficient))
    dual.add_(model.gate-z)


def check():
    from types import SimpleNamespace

    gate = torch.tensor([.5,-.8,1.2,.9])
    a = torch.tensor([2.,.25,1.,1.5])
    zeros = torch.zeros_like(gate)
    model = SimpleNamespace(gate=gate, column_norm=lambda: a)
    expected_z, expected_u = zeros.clone(), zeros.clone()
    prior.paired.original_update(model,expected_z,expected_u,recipe.C)
    z, u = zeros.clone(), zeros.clone()
    update_with_threshold(model,z,u,recipe.C,threshold(a,recipe.C))
    torch.testing.assert_close(z,expected_z,rtol=0,atol=0)
    torch.testing.assert_close(u,expected_u,rtol=0,atol=0)


def protocol():
    old = base.read(ARCHIVE/'manifest.json')
    assert old == prior.protocol()
    stamp = base.stamp(ARCHIVE/'manifest.json')
    refs = {}
    for name, _, _, _, _, identity in prior.paired.cases():
        if identity['task']!='xor':
            continue
        path = ARCHIVE/f'{name}.json'
        q = base.read(path)
        assert q['identity']==identity and q['manifest_sha256']==stamp and q['arms'][0]['arm']=='live'
        refs[name] = dict(path=path.as_posix(),sha256=base.stamp(path))
    assert len(refs)==6
    return dict(source=base.stamp(Path(__file__)),archive=stamp,refs=refs,arms=list(ARMS),
                median='torch.median across columns',anchor='clipped thresholds at Y warm endpoint',
                **{k:old[k] for k in ('core','gpu','torch','numpy','c','rho','lr','steps','dropout')})


def branch(model,opt,arm,x,y,vx,vy,perm,t,yt,warm_cut,live_medians):
    fixed_median = warm_cut.median()
    fixed_ratios = warm_cut/fixed_median
    updates, points = [], []
    cols = np.argsort(perm)[:2].tolist()
    trace = {key:x.new_empty((N_STEPS,model.dimension)) for key in ('gate','task_grad','total_grad')}
    trace['lr'] = x.new_empty(N_STEPS)

    @torch.no_grad()
    def update(m,z,u,c,*,soft_threshold=True):
        assert soft_threshold
        nominal = threshold(m.column_norm(),c)
        if arm=='live':
            cut = nominal
        elif arm=='median-only':
            cut = live_medians[len(updates)]*fixed_ratios
        else:
            cut = fixed_median*(nominal/nominal.median())
        center = m.gate+u
        if arm=='live':
            prior.paired.original_update(m,z,u,c)
        else:
            update_with_threshold(m,z,u,c,cut)
        assert torch.equal(z.ne(0),center.abs()>cut)
        updates.append(dict(median=cut.median().item(), q10_q90_ratio=(cut.quantile(.9)/cut.quantile(.1)).item(),
                            threshold=cut[cols].tolist(), center=center[cols].tolist(), z=z[cols].tolist(),
                            active_z=int(z.count_nonzero()), above_original_cap=int((cut>core.SOFT_PENALTY_BOUNDS[1]/core.RHO).sum()),
                            ratio_error=(cut/cut.median()-fixed_ratios).abs().max().item()))

    @torch.no_grad()
    def observe(step,z,u,old_z,old_u):
        a = model.column_norm()
        gate = model.gate.detach()
        scores = a*gate.abs()
        order = scores.argsort(descending=True,stable=True)
        rank = order.argsort()[cols]+1
        rival = next(j for j in order[:3].tolist() if j not in cols)
        point = dict(step=step,g=gate[cols].tolist(),a=a[cols].tolist(),ranks=rank.tolist(),
                     truth_scores=scores[cols].tolist(),rival=scores[rival].item())
        if step:
            point.update(updates[-1])
        points.append(point)

    with patch.object(core,'update_ratio_admm',update):
        core.fit_label_segment_cuda(model,x,y,opt,recipe.constant(opt),torch.Generator().manual_seed(77),
                                   N_STEPS,c=recipe.C,objective=core.clean_y_objective,raw_features=True,
                                   gate_trace=trace,observe=observe,observed_steps=prior.STAGE_STEPS)
    assert tuple(p['step'] for p in points)==prior.STAGE_STEPS and len(updates)==len(points)-1
    final = prior.paired.readout(model,perm,vx,vy,t,yt)
    assert points[-1]['ranks']==final['effective']['truth_ranks']
    task, total, gates = (trace[k][:,cols].cpu() for k in ('task_grad','total_grad','gate'))
    assert all(torch.isfinite(v).all() for v in (task,total,gates))
    return dict(arm=arm,final=final,points=points,gate_trace=gates.tolist(),
                task_grad=task.tolist(),admm_grad=(total-task).tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    check()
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
    for name,dim,case,train,dev,identity in prior.paired.cases():
        if identity['task']!='xor':
            continue
        reference = meta['refs'][name]
        assert base.stamp(Path(reference['path']))==reference['sha256']
        archived = base.read(Path(reference['path']))
        dest = args.out/f'{name}.json'
        tags = dict(dim=dim,identity=identity,reference=reference['sha256'],manifest_sha256=stamp)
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
        assert prior.paired.readout(model,perm,vx,vy,t,yt)==archived['warm']
        assert xmse==archived['x_validation_mse']
        warm_cut = threshold(model.column_norm(),recipe.C)
        state,opt_state = deepcopy(model.state_dict()),deepcopy(opt.state_dict())
        results = []
        schedule = None
        for arm in ARMS:
            print('START',name,arm,flush=True)
            model.load_state_dict(state)
            opt.load_state_dict(deepcopy(opt_state))
            result = branch(model,opt,arm,tx,ty,vx,vy,perm,t,yt,warm_cut,schedule)
            if arm=='live':
                assert result['final']==archived['arms'][0]['final']
                schedule = [p['median'] for p in result['points'][1:]]
            results.append(result)
            print('DONE',name,arm,result['final']['effective']['truth_ranks'],flush=True)
        assert all(a['points'][0]==results[0]['points'][0] for a in results)
        base.write_json(dest,dict(**tags,warm_median=warm_cut.median().item(),arms=results))
        del model,opt,state,opt_state


if __name__=='__main__':
    main()
