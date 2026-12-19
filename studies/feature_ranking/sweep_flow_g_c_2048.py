"""Compare paired 2048-column G and G-Time ranking paths from the same warm state."""
import argparse
from copy import deepcopy
from pathlib import Path

import torch
import numpy as np

from . import compare_flow_gq_depth_time as prior
from .check_adamw_admm_lr import constant
from .check_flow_fisher_init import score_model
from .compare_grouped_flow import warmup

base = prior.base
DIM = 2048
ARMS = ('G', 'G-Time')
GRID = (0, .25, .5, 1, 2, 4)
OLDER = Path('.tmp/flow-depth-time-20261214/results')
STEPS = 6000


def scheduled():
    for seed in (7, 8, 9):
        for task in ('xor', 'ring'):
            for key, case, train, dev, identity in prior.cases(DIM, task, seed):
                for arm in ARMS:
                    yield key, case, train, dev, identity, arm


def check_prior():
    old_manifest = OLDER/'manifest.json'
    meta = base.read(old_manifest)
    assert meta == prior.protocol()
    references = {}
    for key, case, _, _, identity, arm in scheduled():
        path = OLDER / f'{DIM}-{key}-{arm}.json'
        ref = base.read(path)
        assert ref['identity'] == identity and ref['arm'] == arm and ref['dim'] == DIM
        assert ref['manifest_sha256'] == base.stamp(old_manifest) and ref['c'] == base.C
        prior.check_result(ref, case['permutation'])
        references[path.stem] = base.stamp(path)
    assert len(references) == 24
    return dict(source=base.stamp(Path(__file__)), prior=base.stamp(old_manifest),
                references=references, arms=list(ARMS), grid=list(GRID), c=base.C,
                gpu=meta['gpu'], steps=meta['steps'], lr=meta['lr'], rho=meta['rho'],
                dropout=meta['dropout'])


@torch.no_grad()
def readout(model, permutation, truth):
    return score_model(model, permutation), {
        name: (1 + value.argsort(descending=True, stable=True).argsort()[truth]).tolist()
        for name, value in [('abs_g',model.gate.abs()), ('a',model.column_norm())]
    }


def follow(model, optimizer, x, y, perm, truth, c):
    points = []

    @torch.no_grad()
    def observe(step, z, dual, old_z, old_dual):
        gate = model.gate.detach()
        col_norm = model.column_norm()
        scores = gate.abs() * col_norm
        order = np.argsort(-scores.cpu().numpy(), kind='stable')
        rival = next(j for j in order if perm[j] >= 2)
        columns = [*truth, rival]
        values = dict(g=gate, a=col_norm, score=scores)
        if c and step:
            thresholds = (c/(col_norm+1e-8)).clamp(*base.core.SOFT_PENALTY_BOUNDS)/base.core.RHO
            values.update(threshold=thresholds, prox_input=gate+old_dual, z=z)
        points.append(dict(step=step, ranks=(np.argsort(order)[columns]+1).tolist(),
                           ids=(perm[columns]+1).tolist(),
                           active_z=int(z.count_nonzero()) if c and step else None,
                           **{name: value[columns].cpu().tolist() for name,value in values.items()}))

    base.core.fit_label_segment_cuda(
        model, x, y, optimizer, constant(optimizer), torch.Generator().manual_seed(77),
        STEPS,c=c,objective=base.core.clean_y_objective,raw_features=True,
        observe=observe,observed_steps=(0,*base.POST))
    return points, readout(model,perm,truth)[0]


def check_path(raw, perm):
    points = raw['points']
    c = raw['c']
    assert [p['step'] for p in points] == [0,*sorted(base.POST)]
    for point, key in ((points[0],'warm'),(points[-1],'final')):
        score = np.asarray(raw[key]['scores'])
        assert score.shape == perm.shape and np.all(np.isfinite(score)&(score>=0))
        order = np.argsort(-score,kind='stable')
        ranks = np.argsort(order) + 1
        assert list(perm[order[:2]]+1) == raw[key]['top2_features']
        indices = np.argsort(perm)[np.array(point['ids'])-1]
        assert ranks[indices].tolist() == point['ranks']
        assert point['ranks'][:2] == raw[key]['truth_ranks']
        assert score[indices].tolist() == point['score']
    for p in points:
        assert p['ids'][:2] == [1,2] and 3 <= p['ids'][2] <= DIM
        assert np.allclose(np.abs(p['g'])*p['a'],p['score'],rtol=1e-6,atol=1e-10)
        if c and p['step']:
            threshold = np.clip(c/(np.array(p['a'])+1e-8),*base.core.SOFT_PENALTY_BOUNDS)/base.core.RHO
            assert np.allclose(p['threshold'],threshold,rtol=1e-6)
            assert np.array_equal(np.abs(p['prox_input'])>p['threshold'],np.array(p['z'])!=0)
        else:
            assert p['active_z'] is None and 'threshold' not in p


def branch(out, case, train, dev, arm, tag, ref, identity, manifest_sha256):
    perm = case['permutation']
    paths = [(m,out/f'{tag}-c{m:g}.json') for m in GRID]
    todo = []
    for m,path in paths:
        if path.exists():
            result = base.read(path)
            assert result['manifest_sha256']==manifest_sha256 and result['identity']==identity
            assert result['multiplier']==m and result['c']==m*base.C and result['arm']==arm
            assert result['warm']['scores']==ref['warm']['scores']
            check_path(result,perm)
        else:
            todo.append((m,path))
    if not todo:
        return

    x = torch.as_tensor(case['x'][:,perm],device='cuda',dtype=torch.float32)
    y = torch.as_tensor(2*case['y']-1,device='cuda',dtype=torch.float32)[:,None]
    model=prior.model_for(DIM,arm).cuda()
    fit_x,fit_y=x[train],y[train]
    truth=np.argsort(perm)[:2].tolist()
    print('WARM',tag,flush=True)
    optimizer,xmse=warmup(model,fit_x,fit_y,x[dev],1500,3000)
    warm,factors=readout(model,perm,truth)
    assert warm['scores']==ref['warm']['scores'] and xmse==ref['x_validation_mse']
    params=deepcopy(model.state_dict())
    state=deepcopy(optimizer.state_dict())
    print('MATCH',tag,warm['truth_ranks'],factors,flush=True)
    for m,path in todo:
        c=m*base.C
        print('START',path.stem,flush=True)
        if m==1:
            points, final=ref['points'],ref['final']
        else:
            model.load_state_dict(params)
            optimizer.load_state_dict(deepcopy(state))
            points,final=follow(model,optimizer,fit_x,fit_y,perm,truth,c)
        raw=dict(dim=DIM,identity=identity,arm=arm,multiplier=m,c=c,warm=warm,
                 warm_factors=factors,final=final,points=points,manifest_sha256=manifest_sha256,reused=(m==1))
        check_path(raw,perm)
        base.write_json(path,raw)
        if m==1:
            print('REUSED',path.stem,final['truth_ranks'],flush=True)
        else:
            print('DONE',path.stem,final['truth_ranks'],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    meta=check_prior()
    if args.check:
        print('Verified 24 reference results and fixed pairing')
        return
    if not args.out:
        parser.error('--out is required')
    assert torch.cuda.get_device_name()==meta['gpu']
    torch.cuda.set_per_process_memory_fraction(.25)
    args.out.mkdir(exist_ok=True,parents=True)
    manifest=args.out/'manifest.json'
    if manifest.exists():
        assert base.read(manifest)==meta
    else:
        base.write_json(manifest,meta)
    for key,case,train,dev,identity,arm in scheduled():
        tag=f'{DIM}-{key}-{arm}'
        path=OLDER/f'{tag}.json'
        assert base.stamp(path)==meta['references'][tag]
        branch(args.out,case,train,dev,arm,tag,base.read(path),identity,base.stamp(manifest))


if __name__=='__main__':
    main()
