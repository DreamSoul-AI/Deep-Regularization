"""Pair the 2048 XOR X encoders before and after matching the threshold median."""
import argparse
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch
import numpy as np

from . import compare_flow_four_gaussians as four
from . import compare_flow_response_threshold as response
from . import compare_flow_threshold_components as thresholds
from .ranking_seed_sweep import digest, generate_cases


base, prior, core, recipe = four.base, four.prior, four.core, four.recipe
DIM = 2048
OLD_SEEDS, NEW_SEEDS = (7,8,9), (10,11,12)
ARMS = ('seven', 'four', 'four-matched')
SEVEN = response.ARCHIVE
FOUR = Path('.tmp/flow-four-gaussians-20261215/results')
STEPS, PROBES = four.OBSERVE_STEPS, four.PROBE_STEPS
UPDATES = prior.STAGE_STEPS[1:]


def cases():
    for seed in OLD_SEEDS+NEW_SEEDS:
        for fold,case in enumerate(list(generate_cases(seed,'xor',DIM))[:2]):
            order = np.random.default_rng(15).permutation(case['train'])
            train,dev = order[128:],order[:128]
            assert len(train)==705 and len(dev)==128
            identity = dict(task='xor',seed=seed,fold=fold,data_sha256=digest(case),
                            split_sha256=digest(dict(train=train,dev=dev)))
            yield f'{DIM}-xor-seed{seed}-fold{fold}',case,train,dev,identity


def original_schedule(data):
    assert data['arms'][0]['arm']=='live'
    points = data['arms'][0]['points'][1:]
    assert tuple(p['step'] for p in points)==UPDATES==(*range(32,6000,32),6000)
    out = [p['median'] for p in points]
    assert np.isfinite(out).all() and min(out)>0
    return out


def protocol():
    seven = base.read(SEVEN/'manifest.json')
    four_meta = base.read(FOUR/'manifest.json')
    assert seven==thresholds.protocol() and four_meta==four.protocol()
    stamps = {arm:base.stamp(root/'manifest.json') for arm,root in [('seven',SEVEN),('four',FOUR)]}
    refs = {}
    for name,case,_,_,identity in cases():
        refs[name] = dict(identity=identity)
        if identity['seed'] not in OLD_SEEDS:
            continue
        paths = dict(seven=SEVEN/f'{name}.json',four=FOUR/f'{name}-{four.ARM}.json',
                     probes=four.ARCHIVE/f'{name}-live.json')
        data = {k:base.read(p) for k,p in paths.items()}
        for key in paths:
            assert data[key]['identity']==identity
            refs[name][key] = dict(path=paths[key].as_posix(),sha256=base.stamp(paths[key]))
        assert data['seven']['manifest_sha256']==stamps['seven']
        assert data['four']['manifest_sha256']==stamps['four']
        assert data['probes']['final']==data['seven']['arms'][0]['final']
        assert len(original_schedule(data['seven']))==188
    return dict(source=base.stamp(Path(__file__)),archives=stamps,refs=refs,arms=list(ARMS),
                new_seeds=list(NEW_SEEDS),threshold_steps=list(UPDATES),observe=list(STEPS),probes=list(PROBES),
                **{k:four_meta[k] for k in ('gpu','torch','numpy','c','rho','lr','steps','dropout')})


def branch(model,opt,arm,tx,ty,vx,vy,perm,t,yt,*,schedule=None):
    updates,points,probes = [],[],[]
    cols = np.argsort(perm)[:2].tolist()

    @torch.no_grad()
    def update(m,z,u,c,*,soft_threshold=True):
        assert soft_threshold
        cut = thresholds.threshold(m.column_norm(),c)
        nominal_median = cut.median().item()
        ratio_error = 0.
        center = m.gate+u
        if schedule is None:
            prior.paired.original_update(m,z,u,c)
        else:
            ratios = cut/nominal_median
            target = schedule[len(updates)]
            cut = response.match_median(cut,target)
            torch.testing.assert_close(cut.median(),cut.new_tensor(target),rtol=1e-6,atol=0)
            torch.testing.assert_close(cut/cut.median(),ratios,rtol=1e-6,atol=0)
            ratio_error = (cut/cut.median()-ratios).abs().max().item()
            thresholds.update_with_threshold(m,z,u,c,cut)
        assert torch.equal(z.ne(0),center.abs()>cut)
        bounds = core.SOFT_PENALTY_BOUNDS
        updates.append(dict(median=cut.median().item(),nominal_median=nominal_median,
                            ratio_error=ratio_error,cut=cut[cols].tolist(),z=z[cols].tolist(),
                            active_z=int(z.count_nonzero()),outside_original_bounds=int(
                                ((cut<bounds[0]/core.RHO)|(cut>bounds[1]/core.RHO)).sum())))

    @torch.no_grad()
    def observe(step,z,u,old_z,old_u):
        g = model.gate.detach()
        a = model.column_norm()
        score = g.abs()*a
        order = score.argsort(descending=True,stable=True)
        point = dict(step=step,g=g[cols].tolist(),a=a[cols].tolist(),ranks=(order.argsort()[cols]+1).tolist())
        if step:
            point.update(updates[-1])
        points.append(point)
        if step in PROBES:
            probes.append(dict(step=step,**prior.permutation_probe(model,vx,vy,perm)))

    with patch.object(core,'update_ratio_admm',update):
        core.fit_label_segment_cuda(model,tx,ty,opt,recipe.constant(opt),torch.Generator().manual_seed(77),
                                   prior.STEPS,c=recipe.C,objective=core.clean_y_objective,raw_features=True,
                                   observe=observe,observed_steps=STEPS)
    assert len(updates)==len(UPDATES) and tuple(p['step'] for p in points)==STEPS
    assert tuple(p['step'] for p in probes)==PROBES
    final = prior.paired.readout(model,perm,vx,vy,t,yt)
    assert points[-1]['ranks']==final['effective']['truth_ranks']
    return dict(arm=arm,final=final,points=points,probes=probes,updates=updates)


def references(ref):
    archive = {}
    for arm in ('seven','four','probes'):
        target = Path(ref[arm]['path'])
        assert base.stamp(target)==ref[arm]['sha256']
        archive[arm] = base.read(target)
    seven = dict(archive['probes'],arm='seven',schedule=original_schedule(archive['seven']))
    return seven,dict(archive['four'],arm='four')


def run_pair(name,case,train,dev,identity,refs):
    perm = case['permutation']
    x = torch.as_tensor(case['x'][:,perm],dtype=torch.float32,device='cuda')
    y = torch.as_tensor(2*case['y']-1,dtype=torch.float32,device='cuda')[:,None]
    tx,ty,vx,vy = x[train],y[train],x[dev],y[dev]
    t,yt = recipe.label_noise(vy,691,4)
    rng_inputs = tx,ty,vx,vy,perm,t,yt
    if 'seven' in refs:
        seven,old_four = references(refs)
        schedule = seven['schedule']
    else:
        print('SEVEN',name,flush=True)
        model = four.parent.make_model(DIM).cuda()
        opt,xmse = recipe.warmup(model,tx,ty,vx,1500,3000)
        seven = branch(model,opt,'seven',*rng_inputs)
        schedule = [p['median'] for p in seven['updates']]
        del model,opt
        old_four = None
    assert len(schedule)==len(UPDATES)
    print('WARM FOUR',name,flush=True)
    model = four.FourGaussianG(DIM).cuda()
    opt,xmse = recipe.warmup(model,tx,ty,vx,1500,3000)
    warm = prior.paired.readout(model,perm,vx,vy,t,yt)
    if old_four is None:
        state,opt_state = deepcopy(model.state_dict()),deepcopy(opt.state_dict())
        print('FOUR',name,flush=True)
        four_result = branch(model,opt,'four',*rng_inputs)
        model.load_state_dict(state)
        opt.load_state_dict(opt_state)
        assert prior.paired.readout(model,perm,vx,vy,t,yt)==warm
        del state,opt_state
    else:
        assert warm==old_four['warm'] and xmse==old_four['x_validation_mse']
        four_result = old_four
    print('MATCHED',name,flush=True)
    matched = branch(model,opt,'four-matched',*rng_inputs,schedule=schedule)
    assert matched['probes'][0]==four_result['probes'][0]
    assert matched['points'][0]['ranks']==four_result['points'][0]['ranks']
    assert matched['points'][0]['g']==four_result['points'][0]['g']
    return dict(identity=identity,dim=DIM,schedule=schedule,arms=[seven,four_result,matched])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    four.verify()
    thresholds.check()
    meta = protocol()
    print('CHECK six original schedules and twelve paired splits',flush=True)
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
    for name,case,train,dev,identity in cases():
        dest = args.out/f'{name}.json'
        if dest.exists():
            saved = base.read(dest)
            assert saved['manifest_sha256']==stamp and saved['identity']==identity
            continue
        result = run_pair(name,case,train,dev,identity,meta['refs'][name])
        base.write_json(dest,dict(manifest_sha256=stamp,**result))
        print('DONE',name,*(a['final']['effective']['truth_ranks'] for a in result['arms']),flush=True)


if __name__=='__main__':
    main()
