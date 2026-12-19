"""Compare live and frozen threshold A from the same XOR warm state."""
import argparse
from copy import deepcopy
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import numpy as np

from . import compare_flow_without_a as paired

base, core, recipe = paired.base, paired.core, paired.recipe
ARMS = ('live', 'frozen', 'off')
STEPS = 6000
STAGE_STEPS = (0, *sorted({*recipe.POST, *range(32, STEPS, 32)}))
PROBE_SEED = 1215


def update_frozen(model, z, dual, c, *, a0, soft_threshold=True):
    proxy = SimpleNamespace(gate=model.gate, column_norm=lambda: a0)
    paired.original_update(proxy, z, dual, c, soft_threshold=soft_threshold)


@torch.no_grad()
def permutation_probe(model, x, y, perm):
    """Permute the two columns together, preserving their joint input distribution."""
    rng = torch.Generator().manual_seed(PROBE_SEED)
    inverse = np.argsort(perm)
    noise_pairs = torch.randperm(len(inverse)-2, generator=rng)[:16].reshape(8, 2)+2
    pairs = torch.cat((torch.tensor([[0, 1]]), noise_pairs)).tolist()
    noise = torch.randn((4, len(x), 1), generator=rng).to(y)
    times = torch.zeros_like(noise)
    x_all = x.repeat(len(noise), 1)
    y_all = y.repeat(len(noise), 1)

    def mse(values):
        return (model(values, noise.flatten(0, 1), times.flatten(0, 1))-y_all
                ).square().mean().item()

    clean = mse(x_all)
    estimates = []
    permutations = [torch.randperm(len(x), generator=rng).to(x.device) for _ in range(8)]
    for pair in pairs:
        cols = inverse[pair].tolist()
        perturbed = x_all.clone()
        deltas = []
        for order in permutations:
            perturbed[:, cols] = x[order][:, cols].repeat(len(noise), 1)
            deltas.append(mse(perturbed)-clean)
        estimates.append(dict(pair=[i+1 for i in pair], deltas=deltas))
    return dict(t=0, baseline_mse=clean, truth=estimates[0], noise=estimates[1:])


def protocol():
    p = paired.protocol()
    archive_path = Path('.tmp/flow-without-a-2048-20261214/results/manifest.json')
    assert base.read(archive_path) == p
    archive_stamp = base.stamp(archive_path)
    refs = {}
    for name, ref in p['references'].items():
        if '-xor-' not in name:
            continue
        path = archive_path.parent / f'{name}-adaptive.json'
        raw = base.read(path)
        assert raw['archived_final_exact'] and raw['manifest_sha256']==archive_stamp
        assert raw['identity']==ref['identity'] and raw['reference']==ref['sha256']
        refs[name] = dict(path=path.as_posix(), sha256=base.stamp(path), identity=ref['identity'])
    assert len(refs)==6
    return dict(source=base.stamp(Path(__file__)), archive=archive_stamp, core=p['core'],
                refs=refs, arms=list(ARMS), probe_seed=PROBE_SEED, steps_observed=list(STAGE_STEPS),
                **{k:p[k] for k in ('c','rho','lr','gpu','torch','numpy','steps','dropout')})


def run_branch(model, opt, arm, x, y, vx, vy, perm, t, yt, a0):
    tracked = np.argsort(perm)[:3].tolist()
    points = []
    trace = {k: x.new_empty((STEPS, model.dimension)) for k in ('gate','task_grad','total_grad')}
    trace['lr'] = x.new_empty(STEPS)

    @torch.no_grad()
    def observe(step, z, dual, old_z, old_dual):
        gate = model.gate.detach()
        a = model.column_norm()
        score = gate.abs()*a
        order = score.argsort(descending=True, stable=True)
        ranks = order.argsort()+1
        strongest_noise = next(j for j in order[:3].tolist() if j not in tracked[:2])
        cols = tracked + [strongest_noise]
        point = dict(step=step, ids=(perm[cols]+1).tolist(), g=gate[cols].tolist(),
                     a=a[cols].tolist(), ranks=ranks[cols].tolist(),
                     score=score[cols].tolist(),
                     gate_rank=(gate.abs().argsort(descending=True,stable=True).argsort()[cols]+1).tolist())
        if step and arm!='off':
            used = a0 if arm=='frozen' else a
            threshold = (recipe.C/(used+1e-8)).clamp(*core.SOFT_PENALTY_BOUNDS)/core.RHO
            center = gate + old_dual
            assert torch.equal(center.abs()>threshold,z.ne(0))
            point.update(z=z[cols].tolist(), center=center[cols].tolist(), threshold=threshold[cols].tolist(),
                         active_z=int(z.count_nonzero()))
        points.append(point)

    updater = partial(update_frozen, a0=a0) if arm=='frozen' else paired.original_update
    strength = 0. if arm=='off' else recipe.C
    with patch.object(core,'update_ratio_admm',updater):
        core.fit_label_segment_cuda(
            model,x,y,opt,recipe.constant(opt),torch.Generator().manual_seed(77),STEPS,c=strength,
            objective=core.clean_y_objective,raw_features=True,gate_trace=trace,
            observe=observe,observed_steps=STAGE_STEPS)
    assert [p['step'] for p in points]==list(STAGE_STEPS)
    final = paired.readout(model,perm,vx,vy,t,yt)
    assert points[-1]['ranks'][:2]==final['effective']['truth_ranks']
    assert points[-1]['gate_rank'][:2]==final['gate']['truth_ranks']
    task = trace['task_grad'][:, tracked].cpu()
    total = trace['total_grad'][:, tracked].cpu()
    torch.testing.assert_close(trace['lr'],torch.full_like(trace['lr'],recipe.BASE_LR),rtol=0,atol=0)
    assert torch.isfinite(task).all() and torch.isfinite(total).all()
    assert arm!='off' or torch.equal(task,total)
    gate = trace['gate'][:, tracked].cpu()
    assert torch.isfinite(gate).all()
    return dict(arm=arm,c=strength,final=final,points=points,gate_trace=gate.tolist(),
                task_grad=task.tolist(),admm_grad=(total-task).tolist())


def check():
    a0 = torch.tensor([.4,2.])
    model = SimpleNamespace(gate=torch.ones(2), column_norm=lambda: a0.flip(0))
    z, u = torch.zeros(2), torch.zeros(2)
    update_frozen(model,z,u,recipe.C,a0=a0)
    assert z.ne(0).tolist()==[False,True]
    paired.original_update(model,z,torch.zeros_like(u),recipe.C)
    assert z.ne(0).tolist()==[True,False]
    print('CHECK frozen update uses the warm threshold scale',flush=True)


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
    for name,dim,case,train,dev,identity in paired.cases():
        if identity['task']!='xor':
            continue
        ref = meta['refs'][name]
        assert base.stamp(Path(ref['path']))==ref['sha256'] and ref['identity']==identity
        archive = base.read(Path(ref['path']))
        dest = args.out/f'{name}.json'
        tags = dict(dim=dim,identity=identity,reference=ref['sha256'],manifest_sha256=stamp)
        if dest.exists():
            saved = base.read(dest)
            assert all(saved[k]==v for k,v in tags.items()) and tuple(a['arm'] for a in saved['arms'])==ARMS
            continue
        print('WARM',name,flush=True)
        perm = case['permutation']
        x = torch.as_tensor(case['x'][:,perm],dtype=torch.float32,device='cuda')
        y = torch.as_tensor(2*case['y']-1,dtype=torch.float32,device='cuda')[:,None]
        tx,ty,vx,vy = x[train],y[train],x[dev],y[dev]
        model = paired.pairing.parent.make_model(dim).cuda()
        opt, x_mse = recipe.warmup(model,tx,ty,vx,1500,3000)
        t,yt = recipe.label_noise(vy,691,4)
        warm = paired.readout(model,perm,vx,vy,t,yt)
        assert warm==archive['warm']
        probe = permutation_probe(model,vx,vy,perm)
        a0 = model.column_norm().clone()
        state, opt_state = deepcopy(model.state_dict()), deepcopy(opt.state_dict())
        arms = []
        for arm in ARMS:
            print('START',name,arm,flush=True)
            model.load_state_dict(state)
            opt.load_state_dict(deepcopy(opt_state))
            result = run_branch(model,opt,arm,tx,ty,vx,vy,perm,t,yt,a0)
            if arm=='live':
                assert result['final']==archive['final']
            result['probe'] = permutation_probe(model,vx,vy,perm)
            arms.append(result)
            print('DONE',name,arm,result['final']['effective']['truth_ranks'],flush=True)
        assert all(a['points'][0]==arms[0]['points'][0] for a in arms)
        base.write_json(dest,dict(**tags,warm=warm,x_validation_mse=x_mse,warm_probe=probe,arms=arms))
        del model,opt,state,opt_state


if __name__=='__main__':
    main()
