"""Remove A from the 2048 pre-G thresholds and compare both ranking readouts."""
import argparse
from copy import deepcopy
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch

import torch
import numpy as np

from . import compare_flow_g_pre_input_time as pairing
from . import compare_flow_fixed_c_512 as recipe
from .check_flow_fisher_init import ranking

base = pairing.base
core = recipe.core
original_update = core.update_ratio_admm
ARMS = ('uniform','adaptive')


def cases():
    for name, dim, case, train, dev, identity in pairing.cases():
        if dim == 2048:
            yield name, dim, case, train, dev, identity


def update_without_a(model, z, dual, c, *, soft_threshold=True):
    gate = model.gate
    proxy = SimpleNamespace(gate=gate, column_norm=lambda: torch.ones_like(gate))
    original_update(proxy, z, dual, c, soft_threshold=soft_threshold)


def threshold(arm, a):
    scale = a + 1e-8 if arm == 'adaptive' else torch.ones_like(a)
    return (recipe.C / scale).clamp(*core.SOFT_PENALTY_BOUNDS) / core.RHO


def verify():
    g = torch.tensor([.5,.8,1.2])
    a = torch.tensor([2.,.25,1.])
    torch.testing.assert_close(threshold('uniform',a),torch.full_like(a,recipe.C/core.RHO))
    z, u = torch.zeros_like(g), torch.zeros_like(g)
    model = SimpleNamespace(gate=g,column_norm=lambda:a)
    update_without_a(model,z,u,recipe.C)
    assert torch.equal(z.ne(0),g>threshold('uniform',a))
    torch.testing.assert_close(u,g-z)
    original_update(model,z,torch.zeros_like(g),recipe.C)
    assert torch.equal(z.ne(0),g>threshold('adaptive',a))
    print('CHECK only A is removed from the proximal threshold',flush=True)


def protocol():
    meta = pairing.protocol()
    refs = {k:v for k,v in meta['references'].items() if k.startswith('2048-')}
    assert len(refs)==12
    return dict(source=base.stamp(Path(__file__)), parent_manifest=meta['previous'],
                core=base.stamp(Path(core.__file__)), arms=list(ARMS), references=refs,
                update_interval=core.PROX_INTERVAL, **{k:meta[k] for k in
                    ('gpu','torch','numpy','steps','lr','rho','c','dropout')})


@torch.no_grad()
def readout(model, perm, vx, vy, times, noisy):
    mse = torch.stack([(model(vx,yt,t)-vy).square().mean() for yt,t in zip(noisy,times)]).mean().item()
    g = model.gate.detach().abs().cpu().numpy()
    a = model.column_norm().cpu().numpy()
    return dict(dev=mse, gate=ranking(g,perm), effective=ranking(a*g,perm), a=a.tolist())


def finish(model,opt,arm,x,y,vx,vy,perm,warm,times,noisy):
    points = []
    truth = np.argsort(perm)[:2].tolist()

    @torch.no_grad()
    def observe(step,z,dual,old_z,old_dual):
        g = model.gate.detach()
        a = model.column_norm()
        score = a*g.abs()
        order = np.argsort(-score.cpu().numpy(),kind='stable')
        rivals = truth+[next(j for j in order if j not in truth)]
        item = dict(step=step,active_z=int(z.count_nonzero()),ids=(perm[rivals]+1).tolist(),
                    ranks=(np.argsort(order)[rivals]+1).tolist(),
                    gate_ranks=ranking(g.abs().cpu().numpy(),perm)['truth_ranks'],
                    g=g[rivals].cpu().tolist(),a=a[rivals].cpu().tolist(),score=score[rivals].cpu().tolist())
        if step:
            expected = (g+old_dual).abs()>threshold(arm,a)
            assert torch.equal(expected,z.ne(0))
            item.update(z=z[rivals].cpu().tolist(),threshold=threshold(arm,a)[rivals].cpu().tolist())
        points.append(item)

    updater = update_without_a if arm=='uniform' else original_update
    with patch.object(core,'update_ratio_admm',updater):
        core.fit_label_segment_cuda(
            model,x,y,opt,recipe.constant(opt),torch.Generator().manual_seed(77),6000,c=recipe.C,
            objective=core.clean_y_objective,raw_features=True,observe=observe,observed_steps=(0,*recipe.POST))
    final = readout(model,perm,vx,vy,times,noisy)
    assert [p['step'] for p in points]==[0,*sorted(recipe.POST)]
    assert points[0]['ranks'][:2]==warm['effective']['truth_ranks']
    assert points[-1]['ranks'][:2]==final['effective']['truth_ranks']
    assert points[-1]['gate_ranks']==final['gate']['truth_ranks']
    return dict(final=final,points=points)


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
        ref_path = Path(ref['path'])
        archived = base.read(ref_path)
        assert ref['identity']==identity==archived['identity'] and base.stamp(ref_path)==ref['sha256']
        common = dict(dim=dim,identity=identity,c=meta['c'],reference=ref['sha256'],manifest_sha256=stamp)
        todo = []
        for arm in ARMS:
            path = args.out/f'{name}-{arm}.json'
            if path.exists():
                raw = base.read(path)
                assert raw['arm']==arm and all(raw[k]==v for k,v in common.items())
            else:
                todo.append((arm,path))
        if not todo:
            continue
        print('WARM',name,flush=True)
        perm = case['permutation']
        x = torch.as_tensor(case['x'][:,perm],dtype=torch.float32,device='cuda')
        y = torch.as_tensor(2*case['y']-1,dtype=torch.float32,device='cuda')[:,None]
        tx,ty,vx,vy=x[train],y[train],x[dev],y[dev]
        model = pairing.parent.make_model(dim).cuda()
        opt,x_mse = recipe.warmup(model,tx,ty,vx,1500,3000)
        times,noisy = recipe.label_noise(vy,691,4)
        warm = readout(model,perm,vx,vy,times,noisy)
        assert warm['effective']['scores']==archived['warm']['scores']
        assert warm['dev']==archived['warm']['dev'] and x_mse==archived['x_validation_mse']
        initial_model, initial_opt = deepcopy(model.state_dict()), deepcopy(opt.state_dict())
        for arm,path in todo:
            print('START',path.stem,flush=True)
            started = monotonic()
            model.load_state_dict(initial_model)
            opt.load_state_dict(deepcopy(initial_opt))
            result = finish(model,opt,arm,tx,ty,vx,vy,perm,warm,times,noisy)
            final = result['final']
            exact = final['effective']['scores']==archived['final']['scores'] if arm=='adaptive' else None
            assert arm!='adaptive' or final['effective']['truth_ranks']==archived['final']['truth_ranks']
            base.write_json(path,dict(**common,arm=arm,warm=warm,seconds=monotonic()-started,
                                     archived_final_exact=exact,**result))
            print('DONE',path.stem,final['gate']['truth_ranks'],final['effective']['truth_ranks'],
                  'adaptive-source-match',exact,flush=True)
        del model,opt,initial_model,initial_opt


if __name__=='__main__':
    main()
