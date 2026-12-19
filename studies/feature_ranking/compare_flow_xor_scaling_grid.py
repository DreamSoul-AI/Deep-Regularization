"""Scale one fixed pre-AdaLN XOR recipe across dimensions, label rows and data splits."""
import argparse
from pathlib import Path
from time import monotonic

import torch
import numpy as np

from src.deep_regularization.feature_selection_data import generate_dataset
from . import compare_flow_frozen_a as prior
from . import compare_flow_g_pre_adaln as parent
from .ranking_seed_sweep import digest, generate_cases


base, recipe, core = prior.base, prior.recipe, prior.core
DIMS = (32,128,512,1024,2048)
SEEDS = (7,8,9,10,11,12)
FOLDS = (0,1,2)
ROWS = (705,2820)
STEPS = (0,32,1024,3328,4096,5120,6000)
PROBES = (0,3328,6000)
OLDER = Path('.tmp/flow-g-pre-adaln-20261214/results')
MATCHED = Path('.tmp/flow-gaussian-threshold-matched-20261215/results')


def additional_rows(seed):
    # Keep the 705 original training rows and generate one independent supplement
    # per data seed. Slice the same supplement across every feature dimension.
    extra_seed = int(np.random.SeedSequence([seed,2820,2048]).generate_state(1)[0])
    np.random.seed(extra_seed)
    x,_,y = generate_dataset('xor',ROWS[1]-ROWS[0],512)
    rng = np.random.default_rng(np.random.SeedSequence([extra_seed,1536]))
    x = np.column_stack((x,rng.random((len(x),2048-512))))
    return 2*x-1,y


def cases():
    for seed in SEEDS:
        extra = additional_rows(seed)
        wide_cases = list(generate_cases(seed,'xor',max(DIMS)))[:len(FOLDS)]
        for dim in DIMS:
            for fold,wide in zip(FOLDS,wide_cases,strict=True):
                # Historical noise depends on the generated width. Restrict one
                # full feature pool and its permutation to each requested width.
                perm = wide['permutation'][wide['permutation']<dim]
                assert len(perm)==dim
                case = dict(wide,x=wide['x'][:,:dim],permutation=perm,support=np.flatnonzero(perm<2))
                order = np.random.default_rng(15).permutation(case['train'])
                train,dev = order[128:],order[:128]
                assert len(train)==ROWS[0] and len(dev)==128
                assert len(np.intersect1d(train,dev))==0
                key = f'{dim}-xor-seed{seed}-fold{fold}'
                identity = dict(task='xor',seed=seed,fold=fold,data_sha256=digest(case),
                                split_sha256=digest(dict(train=train,dev=dev)))
                yield key,dim,case,train,dev,extra,identity


def known_reference(key,dim,identity):
    if identity['fold'] not in (0,1):
        return None
    if dim!=2048:
        return None
    path = MATCHED/f'{key}.json'
    q = base.read(path)
    assert q['identity']==identity and q['dim']==dim
    assert q['manifest_sha256']==base.stamp(path.parent/'manifest.json')
    assert q['arms'][0]['arm']=='seven'
    return dict(path=path.as_posix(),sha256=base.stamp(path))


def protocol():
    configs = [base.read(p/'manifest.json') for p in (OLDER,MATCHED)]
    keys = ('steps','lr','rho','c','dropout','gpu','torch','numpy')
    assert all(configs[0][k]==configs[1][k] for k in keys)
    refs = {}
    for name,dim,case,train,dev,extra,identity in cases():
        ref = known_reference(name,dim,identity)
        perm = case['permutation']
        train_data = case['x'][train][:,perm]
        add_x,add_y = extra
        xs = np.concatenate((train_data,add_x[:,:dim][:,perm]))
        ys = np.concatenate((case['y'][train],add_y))
        assert len(xs)==ROWS[1] and np.array_equal(xs[:ROWS[0]],train_data)
        refs[name] = dict(dim=dim,identity=identity,
                          dev_sha256=digest(dict(x=case['x'][dev][:,perm],y=case['y'][dev])),
                          fit_small_sha256=digest(dict(x=train_data,y=case['y'][train])),
                          fit_large_sha256=digest(dict(x=xs,y=ys)),reference=ref)
    assert len(refs)==90 and sum(v['reference'] is not None for v in refs.values())==12
    return dict(source=base.stamp(Path(__file__)),model=base.stamp(Path(parent.__file__)),
                core=base.stamp(Path(core.__file__)),dims=list(DIMS),seeds=list(SEEDS),folds=list(FOLDS),
                rows=list(ROWS),steps_observed=list(STEPS),probes=list(PROBES),refs=refs,
                **{k:configs[0][k] for k in keys})


def fit(model,tx,ty,vx,vy,perm):
    opt,xmse = recipe.warmup(model,tx,ty,vx,1500,3000)
    t,yt = recipe.label_noise(vy,691,4)
    warm = prior.paired.readout(model,perm,vx,vy,t,yt)
    truth = np.argsort(perm)[:2].tolist()
    points,probes = [],[]

    @torch.no_grad()
    def observe(step,z,dual,old_z,old_dual):
        g = model.gate.detach()
        a = model.column_norm()
        scores = a*g.abs()
        ranks = (scores.argsort(descending=True,stable=True).argsort()[truth]+1).tolist()
        points.append(dict(step=step,ranks=ranks,g=g[truth].tolist(),a=a[truth].tolist(),
                           active_z=int(z.count_nonzero()) if step else None))
        if step in PROBES:
            probes.append(dict(step=step,**prior.permutation_probe(model,vx,vy,perm)))

    core.fit_label_segment_cuda(model,tx,ty,opt,recipe.constant(opt),torch.Generator().manual_seed(77),
                               prior.STEPS,c=recipe.C,objective=core.clean_y_objective,raw_features=True,
                               observe=observe,observed_steps=STEPS)
    final = prior.paired.readout(model,perm,vx,vy,t,yt)
    assert warm['effective']['truth_ranks']==points[0]['ranks']
    assert final['effective']['truth_ranks']==points[-1]['ranks']
    return dict(x_validation_mse=xmse,warm=warm,final=final,points=points,probes=probes)


def reuse(ref):
    path = Path(ref['path'])
    assert base.stamp(path)==ref['sha256']
    arm = base.read(path)['arms'][0]
    return {k:arm[k] for k in ('final','points','probes')}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for dim in (min(DIMS),max(DIMS)):
        parent.verify(dim)
    meta = protocol()
    print('CHECK 90 paired cell identities, nested training data and 12 reusable controls',flush=True)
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
    for name,dim,case,train,dev,extra,identity in cases():
        ref = meta['refs'][name]
        perm = case['permutation']
        for rows in ROWS:
            path = args.out/f'{name}-n{rows}.json'
            tags = dict(dim=dim,identity=identity,rows=rows,manifest_sha256=stamp,dev_sha256=ref['dev_sha256'],
                        fit_sha256=ref['fit_small_sha256' if rows==ROWS[0] else 'fit_large_sha256'])
            if path.exists():
                raw = base.read(path)
                assert all(raw[k]==v for k,v in tags.items())
                continue
            if rows==ROWS[0] and ref['reference']:
                result = reuse(ref['reference'])
                base.write_json(path,dict(**tags,reference=ref['reference'],**result))
                print('REUSED',path.stem,result['final']['effective']['truth_ranks'],flush=True)
                continue
            start = monotonic()
            print('START',path.stem,flush=True)
            fit_x,fit_y = case['x'][train][:,perm], case['y'][train]
            if rows==ROWS[1]:
                add_x,add_y = extra
                fit_x = np.concatenate((fit_x,add_x[:,:dim][:,perm]))
                fit_y = np.concatenate((fit_y,add_y))
            assert tags['fit_sha256']==digest(dict(x=fit_x,y=fit_y))
            assert len(fit_x)==rows
            tx,ty = torch.as_tensor(fit_x,dtype=torch.float32,device='cuda'),torch.as_tensor(2*fit_y-1,dtype=torch.float32,device='cuda')[:,None]
            vx,vy = torch.as_tensor(case['x'][dev][:,perm],dtype=torch.float32,device='cuda'),torch.as_tensor(2*case['y'][dev]-1,dtype=torch.float32,device='cuda')[:,None]
            model = parent.make_model(dim).cuda()
            result = fit(model,tx,ty,vx,vy,perm)
            elapsed = monotonic()-start
            base.write_json(path,dict(**tags,reference=None,seconds=elapsed,**result))
            print('DONE',path.stem,result['final']['effective']['truth_ranks'],round(elapsed,1),flush=True)
            del model


if __name__=='__main__':
    main()
