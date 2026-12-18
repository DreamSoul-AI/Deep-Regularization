"""Paired, single-use gate-initialization pilot for the original conditional MLP."""
import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch

from . import mlp50_inputs, fm_xor_p2 as train

ref, flow = train.ref, train.flow
ROOT = ref.ROOT
OUT = ROOT / 'results/studies/fm_gate_energy_20261214'
PLAN = ROOT / 'docs/plans/PLAN_20261214_FM_GATE_ENERGY.md'
DEV = (121901, 121902)
CHECK = (121911, 121912, 121913, 121914, 121921, 121922)
BUDGET = 1800


def energy(x, y):
    """Sum squared off-diagonal signed cross-moments via an n-by-n Gram."""
    a = np.asarray(x, dtype=np.float64)
    labels = np.asarray(y, dtype=np.float64).reshape(-1, 1)
    assert len(labels) == len(a) and a.ndim == 2 and np.isfinite(a).all()
    a = (a-a.mean(0))/np.maximum(a.std(0), 1e-10)
    b = a*(labels-labels.mean())
    q = (b * ((a @ a.T) @ b)).sum(0) - ((b*a).sum(0))**2
    return np.maximum(q / len(a), 0.)


def gates(q):
    delta = q - np.median(q)
    z = delta / max(1.4826*np.median(abs(delta)), 1e-10)
    return (1. + 2.*np.clip((z-3.)/3., 0., 1.)).astype('f4')


def top(score, k):
    assert np.isfinite(score).all()
    order = np.argsort(-score, kind='stable')
    assert score[order[k-1]] > score[order[k]], 'Tie at selection boundary'
    return order[:k].tolist()


def case(seed):
    return ('xor', 1024, 2) if seed in DEV else (
        ('xor', 2048, 2) if seed < 121920 else ('ring+xor', 512, 4))


def data(seed):
    task, dim, _ = case(seed)
    return mlp50_inputs.fold_inputs(task, seed, 0, dim, permute=True)


def streams(dim):
    return ref.schedule(705, dim, 3000, 6000, 256)


def init(dim):
    torch.default_generator.manual_seed(0)
    return flow.ConditionalLabelEndpoint(dim)


def design():
    assert torch.cuda.is_available() and (flow.X_STEPS,flow.WARMUP_STEPS,flow.ADMM_STEPS,
        flow.RHO,flow.PROX_INTERVAL,flow.BATCH,flow.PENALTIES['xor']) == (
        1500,3000,6000,.03,32,256,.021935347467660904)
    files = [PLAN, Path(__file__), *(Path(m.__file__) for m in (mlp50_inputs, train, ref, flow))]
    dims = (512, 1024, 2048)
    return dict(sources={p.relative_to(ROOT).as_posix():ref.sha(p) for p in files},
                inputs={str(s):ref.digest(data(s)) for s in DEV+CHECK},
                starts={str(d):ref.digest(init(d).state_dict()) for d in dims},
                streams={str(d):ref.digest(streams(d)) for d in dims},
                dev=list(DEV), check=list(CHECK), gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__), numpy=np.__version__, budget=BUDGET)


def selftest():
    rng = np.random.default_rng(870)
    x = rng.normal(size=(71, 17))
    y = rng.choice([-1,1], 71)
    a = (x-x.mean(0))/x.std(0)
    e = (a*(y-y.mean())[:,None]).T @ a
    np.fill_diagonal(e, 0)
    np.testing.assert_allclose(energy(x,y), (e**2).sum(1)/len(x), rtol=1e-11)
    p = rng.permutation(x.shape[1])
    np.testing.assert_allclose(energy(x[:,p],-y), energy(x,y)[p], rtol=1e-11)
    assert np.array_equal(gates(np.ones(20)),np.ones(20))
    assert np.all(gates(np.arange(20)) >= 1.)
    assert gates(np.r_[np.arange(30),1000])[-1] == 3.
    assert top(np.array([.1, .3, .8]), 2) == [2,1]
    for s in DEV+CHECK:
        a = data(s)
        assert a['x'].shape == (705,case(s)[1])
        assert len(np.unique(np.concatenate([a[i] for i in ('fit','dev','test')]))) == 1000
    print('Formula, permutation, bounds, data and split checks passed', flush=True)


def run():
    cfg = ref.read(OUT/'design.json')
    assert design() == cfg
    lock = ref.sha(OUT/'design.json')
    with (OUT/'run.lock').open('x') as f:
        f.write(lock+'\n')
    start = time.monotonic()
    state = dict(design=lock, status='running', snapshots={}, endpoints={}, files={}, steps=0)

    def tick(label):
        state.update(elapsed=round(time.monotonic()-start,3), current=label)
        ref.save(OUT/'state.json',state)
        print(label,state['elapsed'],flush=True)
        if state['elapsed'] > BUDGET:
            raise TimeoutError(label)

    def store(name, **arr):
        with (OUT/name).open('xb') as f:
            np.savez(f, **arr)
        state['files'][name] = ref.sha(OUT/name)

    def fit_pair(seed):
        tag = str(seed)
        task, d, k = case(seed)
        a = data(seed)
        assert cfg['inputs'][tag] == ref.digest(a)
        q = energy(a['x'],a['y'])
        g = gates(q)
        store(f'{tag}_start.npz', q=q, gate=g)
        state['endpoints'][tag] = {'stat':top(q,k)}
        raw = streams(d)
        assert ref.digest(raw) == cfg['streams'][str(d)]
        mask = ref.mask(raw['u'],3000,'fixed').cuda()
        draws = {key:value.cuda() for key,value in raw.items()}
        x,y = (torch.from_numpy(a[i]).cuda() for i in ('x','y'))
        space = flow.spatial_basis(x)
        shared = init(d)
        assert ref.digest(shared.state_dict()) == cfg['starts'][str(d)]
        shared.cuda()
        tick(tag+'/x')
        flow.pretrain_x(shared, x)
        assert shared.gate.eq(1).all()
        state['steps'] += 1500
        same = ref.digest(shared.state_dict())
        state['snapshots'][tag] = same
        for arm in ('base','energy'):
            key = tag+'_'+arm
            branch = copy.deepcopy(shared)
            if arm == 'energy':
                with torch.no_grad():
                    branch.gate.copy_(torch.from_numpy(g))
            def snapshot(stage, model):
                with torch.no_grad():
                    gate = model.gate.detach().cpu().numpy()
                    norm = model.column_norm().cpu().numpy()
                    assert np.isfinite(gate*norm).all()
                    store(key+'_'+stage+'.npz',gate=gate,norm=norm)
                    if stage=='final':
                        state['endpoints'][tag][arm] = top(abs(gate)*norm,k)
                    tick(key+'/'+stage)
            net = train.fit(branch,space,y,draws,mask,'fixed',snapshot)
            assert ref.digest(shared.state_dict()) == same
            weights = {name:v.cpu() for name,v in net.state_dict().items()}
            assert all(torch.isfinite(w).all() for w in weights.values())
            path = OUT/(key+'.pt')
            with path.open('xb') as f:
                torch.save(weights,f)
            state['files'][path.name] = ref.sha(path)
            state['steps'] += 9000
            del branch, net, weights
            tick(key+'/locked')

    try:
        with torch.cuda.stream(torch.cuda.Stream()):
            for stage, group in [('dev',DEV),('check',CHECK)]:
                for seed in group:
                    fit_pair(seed)
                lockfile = OUT/(stage+'_locked.json')
                ref.save(lockfile, {str(s):state['endpoints'][str(s)] for s in group})
                state['files'][lockfile.name] = ref.sha(lockfile)
                scores = {}
                for seed in group:
                    cols, k = data(seed)['columns'],case(seed)[2]
                    scores[str(seed)] = {arm:int((cols[picks]<k).sum())
                        for arm,picks in state['endpoints'][str(seed)].items()}
                state[stage] = scores
                tick(stage+'/scored')
                if stage == 'dev':
                    state['advance'] = sum(r['energy']-r['base'] for r in scores.values())>0
                    if not state['advance']:
                        break
        assert all(ref.sha(OUT/n)==h for n,h in state['files'].items())
        assert state['steps']==(156000 if state['advance'] else 39000)
        assert cfg==design() and lock==ref.sha(OUT/'design.json')
        tick('verified')
        state['status']='done'
    except BaseException as exc:
        state.update(status='failed',error=repr(exc))
        raise
    finally:
        ref.save(OUT/'state.json',state)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['freeze','run'])
    action=parser.parse_args().action
    if not __debug__:
        raise RuntimeError('Checks required')
    torch.set_num_threads(1)
    if action=='freeze':
        selftest()
        cfg=design()
        OUT.mkdir()
        ref.save(OUT/'design.json',cfg)
        print(ref.sha(OUT/'design.json'),flush=True)
    else:
        run()
