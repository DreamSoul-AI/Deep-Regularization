"""Fixed C, staged C, time sampling and learning-rate controls for 2048 XOR."""
import argparse
from copy import deepcopy
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import torch
import numpy as np

from . import compare_flow_xor_scaling_grid as grid


base, core, recipe, prior = grid.base, grid.core, grid.recipe, grid.prior
ARCHIVE = Path('.tmp/flow-xor-scaling-grid-20261215/results')
DEV_SEEDS = (13,14)
FIXED = {'half': .5, 'original': 1., 'double': 2.}
INTERVENTIONS = ('staged-c', 'low-t', 'lr-decay')
STEPS = (0,32,512,1024,2048,2560,3072,3328,4096,5120,6000)
PROBES = (0,1024,2048,3328,4096,5120,6000)
PROX_STEPS = (*range(32,6000,32),6000)
ORIGINAL_PATHS = core.cached_training_paths


def validation_split(case):
    order = np.random.default_rng(15).permutation(case['train'])
    train,dev = order[128:],order[:128]
    assert len(train)==705 and len(dev)==128
    return train,dev


def cases(cohort):
    if cohort=='evaluation':
        for key,dim,case,train,dev,extra,identity in grid.cases():
            if dim==2048:
                yield key,case,train,dev,extra,identity
        return
    for seed in DEV_SEEDS:
        extra = grid.additional_rows(seed)
        for fold,case in enumerate(list(grid.generate_cases(seed,'xor',2048))[:2]):
            train,dev = validation_split(case)
            identity = dict(task='xor',seed=seed,fold=fold,data_sha256=grid.digest(case),
                            split_sha256=grid.digest(dict(train=train,dev=dev)))
            yield f'2048-xor-seed{seed}-fold{fold}',case,train,dev,extra,identity


def inputs(case,train,dev,extra,n):
    perm = case['permutation']
    fit_x,fit_y = case['x'][train][:,perm],case['y'][train]
    if n==2820:
        fit_x = np.concatenate((fit_x,extra[0][:,perm]))
        fit_y = np.concatenate((fit_y,extra[1]))
    assert len(fit_y)==n
    return fit_x,fit_y,case['x'][dev][:,perm],case['y'][dev]


def protocol():
    prior_manifest = ARCHIVE/'manifest.json'
    archived = base.read(prior_manifest)
    assert archived==grid.protocol()
    old_stamp = base.stamp(prior_manifest)
    sources = {}
    for cohort in ('development','evaluation'):
        for key,case,train,dev,extra,identity in cases(cohort):
            for n in grid.ROWS:
                x,y,vx,vy = inputs(case,train,dev,extra,n)
                tag = f'{key}-n{n}'
                data = dict(cohort=cohort,identity=identity,n=n,fit_sha256=grid.digest(dict(x=x,y=y)),
                            dev_sha256=grid.digest(dict(x=vx,y=vy)))
                if cohort=='evaluation':
                    path = ARCHIVE/f'{tag}.json'
                    record = base.read(path)
                    assert all(record[k]==data[k] for k in ('identity','fit_sha256','dev_sha256'))
                    assert record['rows']==n and record['manifest_sha256']==old_stamp
                    data['reference'] = dict(path=path.as_posix(),sha256=base.stamp(path))
                sources[tag] = data
    assert len(sources)==44
    return dict(source=base.stamp(Path(__file__)),archive=old_stamp,sources=sources,dev_seeds=list(DEV_SEEDS),
                fixed=FIXED,interventions=list(INTERVENTIONS),probes=list(PROBES),observe=list(STEPS),
                **{k:archived[k] for k in ('steps','lr','rho','c','dropout','gpu','torch','numpy')})


def map_low_t(t):
    return torch.where(t<=.5,t*.5,.25+(t-.5)*1.5)


def low_t_paths(x,y,rng,steps,*,return_noise=False):
    rows,times,noises = [],[],[]
    for _ in range(steps):
        rows.append(torch.randint(len(x),(256,),generator=rng))
        times.append(torch.rand((256,1),generator=rng))
        noises.append(torch.randn((256,1),generator=rng))
    row_ids,times,noises = (torch.stack(values).to(x.device) for values in (rows,times,noises))
    clean = y[row_ids]
    if return_noise:
        return row_ids,times,noises,clean
    times = map_low_t(times)
    return row_ids,times,torch.lerp(noises,clean,times),clean


def c_at(arm,c,step):
    return c*(.25+.75*min(step/2048,1.)) if arm=='staged-c' else c


class GentleDecay:
    def __init__(self,optimizer):
        self.lr = optimizer.param_groups[0]['lr']
        self.step_count = 0

    def step(self):
        self.step_count += 1
        if self.step_count>3000 and (self.step_count%32==0 or self.step_count==6000):
            self.lr.fill_(recipe.BASE_LR*(1-.5*(self.step_count-3000)/3000))


def verify():
    t = torch.tensor([0.,.25,.5,.75,1.])
    torch.testing.assert_close(map_low_t(t),torch.tensor([0.,.125,.25,.625,1.]))
    x,y = torch.zeros(23,2),torch.arange(23,dtype=torch.float32)[:,None]
    def rng():
        return torch.Generator().manual_seed(77)

    ids,t,noises,clean = low_t_paths(x,y,rng(),3,return_noise=True)
    old = ORIGINAL_PATHS(x,y,rng(),3)
    for a,b in zip((ids,t,torch.lerp(noises,clean,t),clean),old,strict=True):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    for a,b in zip(low_t_paths(x,y,rng(),3),(ids,map_low_t(t),torch.lerp(noises,clean,map_low_t(t)),clean),strict=True):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    assert c_at('staged-c',1.,0)==.25 and c_at('staged-c',1.,2048)==c_at('staged-c',1.,6000)==1.
    from types import SimpleNamespace
    lr = torch.tensor(recipe.BASE_LR)
    scheduler = GentleDecay(SimpleNamespace(param_groups=[dict(lr=lr)]))
    for step in range(1,6001):
        scheduler.step()
        if step==3000:
            torch.testing.assert_close(lr,torch.tensor(.001),rtol=0,atol=0)
    torch.testing.assert_close(lr,torch.tensor(.0005),rtol=0,atol=0)


def branch(model,opt,arm,c,tx,ty,vx,vy,perm,t,yt):
    points,probes,updates = [],[],[]
    cols = np.argsort(perm)[:2].tolist()
    scheduler = GentleDecay(opt) if arm=='lr-decay' else recipe.constant(opt)
    capture_lr = opt.param_groups[0]['lr']

    @torch.no_grad()
    def update(m,z,u,passed,*,soft_threshold=True):
        assert passed==c and soft_threshold
        step = PROX_STEPS[len(updates)]
        strength = c_at(arm,c,step)
        support = z.ne(0)
        a = m.column_norm()
        cut = (strength/(a+1e-8)).clamp(*core.SOFT_PENALTY_BOUNDS)/core.RHO
        accepted = (m.gate+u).abs()>cut
        prior.paired.original_update(m,z,u,strength)
        assert torch.equal(accepted,z.ne(0))
        updates.append(dict(step=step,c=strength,median_threshold=cut.median().item(),
                            active_z=int(z.count_nonzero()),truth_z=z[cols].tolist(),
                            support_flips=int((z.ne(0)!=support).sum()),
                            truth_flips=int((z[cols].ne(0)!=support[cols]).sum()),lr=capture_lr.item()))

    @torch.no_grad()
    def observe(step,z,u,old_z,old_u):
        g,a = model.gate.detach(),model.column_norm()
        score = g.abs()*a
        order = score.argsort(descending=True,stable=True)
        rival = next(j for j in order[:3].tolist() if j not in cols)
        point = dict(step=step,g=g[cols].tolist(),a=a[cols].tolist(),ranks=(order.argsort()[cols]+1).tolist(),
                     margin=(score[cols].min()-score[rival]).item())
        if step:
            assert updates[-1]['step']==step
            point.update(updates[-1])
        points.append(point)
        if step in PROBES:
            probes.append(dict(step=step,**prior.permutation_probe(model,vx,vy,perm)))

    paths = low_t_paths if arm=='low-t' else ORIGINAL_PATHS
    with patch.object(core,'update_ratio_admm',update),patch.object(core,'cached_training_paths',paths):
        core.fit_label_segment_cuda(model,tx,ty,opt,scheduler,torch.Generator().manual_seed(77),prior.STEPS,c=c,
                                   objective=core.clean_y_objective,raw_features=True,observe=observe,observed_steps=STEPS)
    final = prior.paired.readout(model,perm,vx,vy,t,yt)
    assert tuple(p['step'] for p in points)==STEPS and tuple(p['step'] for p in probes)==PROBES
    assert tuple(p['step'] for p in updates)==PROX_STEPS and updates[-1]['c']==c
    assert final['effective']['truth_ranks']==points[-1]['ranks']
    return dict(final=final,points=points,probes=probes,updates=updates)


def run_cases(out,meta,stamp,cohort,c_star):
    for key,case,train,dev,extra,_ in cases(cohort):
        for n in grid.ROWS:
            tag = f'{key}-n{n}'
            source = meta['sources'][tag]
            config = {arm:recipe.C*scale for arm,scale in FIXED.items()}
            if cohort=='evaluation':
                config.update({arm:c_star for arm in INTERVENTIONS})
            previous = source.get('reference')
            todo = []
            for arm,c in config.items():
                path = out/f'{tag}-{arm}.json'
                tags = dict(**source,arm=arm,c=c,manifest_sha256=stamp)
                if path.exists():
                    q = base.read(path)
                    assert all(q[k]==v for k,v in tags.items())
                    continue
                # Verify one baseline by replay, then reuse the other frozen runs.
                if previous and arm=='original' and tag!='2048-xor-seed7-fold0-n705':
                    old_path = Path(previous['path'])
                    assert base.stamp(old_path)==previous['sha256']
                    q = base.read(old_path)
                    base.write_json(path,dict(**tags,reused=True,**{k:q[k] for k in ('final','points','probes')}))
                else:
                    todo.append((arm,c,path,tags))
            if not todo:
                continue
            print('WARM',tag,cohort,flush=True)
            x,y,vx,vy = inputs(case,train,dev,extra,n)
            assert grid.digest(dict(x=x,y=y))==source['fit_sha256']
            assert grid.digest(dict(x=vx,y=vy))==source['dev_sha256']
            device = dict(dtype=torch.float32,device='cuda')
            tx,ty = torch.as_tensor(x,**device),torch.as_tensor(2*y-1,**device)[:,None]
            vx,vy = torch.as_tensor(vx,**device),torch.as_tensor(2*vy-1,**device)[:,None]
            perm = case['permutation']
            model = grid.parent.make_model(2048).cuda()
            opt,xmse = recipe.warmup(model,tx,ty,vx,1500,3000)
            state,opt_state = deepcopy(model.state_dict()),deepcopy(opt.state_dict())
            t,yt = recipe.label_noise(vy,691,4)
            warm = prior.paired.readout(model,perm,vx,vy,t,yt)
            warm_probe = dict(step=0,**prior.permutation_probe(model,vx,vy,perm))
            for arm,c,path,tags in todo:
                start = monotonic()
                model.load_state_dict(state)
                opt.load_state_dict(deepcopy(opt_state))
                result = branch(model,opt,arm,c,tx,ty,vx,vy,perm,t,yt)
                assert result['points'][0]['ranks']==warm['effective']['truth_ranks'] and result['probes'][0]==warm_probe
                if previous and arm=='original':
                    q = base.read(Path(previous['path']))
                    assert result['final']==q['final']
                seconds = monotonic()-start
                base.write_json(path,dict(**tags,reused=False,warm=warm,x_validation_mse=xmse,seconds=seconds,**result))
                print('DONE',tag,arm,result['final']['effective']['truth_ranks'],round(seconds,1),flush=True)
            del model,opt,state,opt_state


def select_c(out,meta,stamp):
    mse = {}
    for arm in FIXED:
        values = []
        for key,source in meta['sources'].items():
            if source['cohort']!='development':
                continue
            q = base.read(out/f'{key}-{arm}.json')
            assert q['manifest_sha256']==stamp and q['arm']==arm and q['cohort']=='development'
            values.append(q['final']['dev'])
        assert len(values)==8 and np.isfinite(values).all()
        mse[arm] = float(np.mean(values))
    arm = min(mse,key=lambda name:(mse[name],name!='original',FIXED[name]))
    return dict(arm=arm,c=recipe.C*FIXED[arm],mean_dev_mse=mse,manifest_sha256=stamp)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    p.add_argument('--out',type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    verify()
    meta = protocol()
    print('CHECK 8 independent development and 36 evaluation cells; exact noise replay and schedule boundaries',flush=True)
    if args.check:
        return
    if not args.out:
        p.error('--out required')
    assert torch.cuda.get_device_name()==meta['gpu'] and str(torch.__version__)==meta['torch'] and np.__version__==meta['numpy']
    torch.cuda.set_per_process_memory_fraction(.25)
    args.out.mkdir(parents=True,exist_ok=True)
    manifest = args.out/'manifest.json'
    if manifest.exists():
        assert base.read(manifest)==meta
    else:
        base.write_json(manifest,meta)
    stamp = base.stamp(manifest)
    run_cases(args.out,meta,stamp,'development',None)
    choice = select_c(args.out,meta,stamp)
    selection = args.out/'selection.json'
    if selection.exists():
        assert base.read(selection)==choice
    else:
        base.write_json(selection,choice)
    print('LOCK',choice,flush=True)
    run_cases(args.out,meta,stamp,'evaluation',choice['c'])


if __name__=='__main__':
    main()
