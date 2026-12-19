"""Fixed-C G/Q depth and time-encoder ablation, with paired legacy controls."""
import argparse
import csv
from pathlib import Path
from time import monotonic

import torch
from torch import nn
import numpy as np

from . import compare_flow_g_time_only as q
from .compare_flow_g_norm import base, ls, check_prior
from .report_flow_fixed_backbones import check_result

RECORD = Path('docs/研究记录 Research Record/20261213-flow-g-direct/paired.csv')
Q_ROOT = Path('.tmp/flow-g-time-only-20261213/results')
DIMS = (2048, 1024, 512)
ARMS = ('G', 'Q', 'G-FFN', 'Q-FFN', 'G-Time', 'Q-Time')
BLOCKS = (2, 3, 4)


def model_for(dim, arm):
    assert arm in ARMS
    model = ls.make_model(dim, 'G') if arm[0] == 'G' else q.make_model(dim)
    # Match initial values of the new parameters between G and Q, independent of
    # the random draws used to construct Q's three zero-initialized time gates.
    if arm.endswith('-FFN'):
        torch.manual_seed(1401)
        for i in BLOCKS:
            block = model.endpoint[i]
            assert isinstance(block.after, nn.SiLU)
            block.after = nn.Sequential(block.after, nn.Linear(128, 128))
    elif arm.endswith('-Time'):
        torch.manual_seed(1402)
        model.time = nn.Sequential(nn.Linear(1, 128), nn.SiLU(), nn.Linear(128, 16))
    return model


def verify_models(dim):
    additions = {}
    for letter in 'GQ':
        reference = model_for(dim, letter)
        x, y, t = torch.randn(7, dim), torch.randn(7, 1), torch.rand(7, 1)
        ref = dict(reference.named_parameters())
        for suffix in ('-FFN', '-Time'):
            arm = letter + suffix
            model = model_for(dim, arm)
            params = dict(model.named_parameters())
            for k,v in ref.items():
                if not (suffix == '-Time' and k.startswith('time.')):
                    torch.testing.assert_close(v, params[k], rtol=0, atol=0)
            extra = {k:v for k,v in params.items() if k not in ref}
            assert sum(p.numel() for p in extra.values()) == (49536 if suffix == '-FFN' else 2320)
            if letter == 'G':
                additions[suffix] = extra
            else:
                torch.testing.assert_close(extra, additions[suffix], rtol=0, atol=0)
            for i in BLOCKS:
                b = model.endpoint[i]
                assert isinstance(b.norm, nn.LayerNorm if letter == 'G' else nn.RMSNorm)
                assert b.before.in_features == b.before.out_features == 128
                assert hasattr(b, 'scale') == (letter == 'G')
                assert hasattr(b, 'time_gate') == (letter == 'Q')
            assert model.endpoint[0].in_features == 4*(dim+1)
            if suffix == '-Time':
                torch.testing.assert_close(model(x,y,t), reference(x,y,t), rtol=0, atol=0)
                # At initialization all time modulation weights are zero. Probe a
                # nonzero path on this throwaway CPU model to check the gradient.
                with torch.no_grad():
                    model.endpoint[2].modulation.weight.normal_(0, .01)
            model(x,y,t).square().mean().backward()
            for p in [model.gate, *extra.values()]:
                assert torch.isfinite(p.grad).all() and p.grad.norm()>0
    print('CHECK',dim,'matched initial weights, norm, shape and gradients',flush=True)


def cases(dim, task, seed):
    if dim != 2048:
        yield from base.cases(task, seed, dim)
        return
    data = list(base.generate_cases(seed, task, dim))[:2]
    for case, (key, old, train, dev, anchor) in zip(data,base.cases(task,seed,512),strict=True):
        for k in ('train','test','y'):
            assert np.array_equal(case[k],old[k])
        assert np.array_equal(case['x'][:,:512],old['x'])
        assert np.array_equal(np.sort(case['permutation']), np.arange(dim))
        identity = dict(anchor, data_sha256=base.digest(case))
        yield key,case,train,dev,identity


def legacy():
    result = {}
    with RECORD.open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['arm'] in ('G','Q'):
                result[Path(r['path']).stem] = r
    assert len(result) == 48
    return result


def protocol():
    cfg = check_prior()
    meta = base.read(Q_ROOT / 'manifest.json')
    assert meta['prior'] == base.stamp(q.PRIOR / 'manifest.json')
    assert meta['source'] == base.stamp(Path(q.__file__)) and meta['c'] == base.C
    assert base.read(q.PRIOR / 'manifest.json')['source'] == base.stamp(Path(q.parent.__file__))
    inputs = {}
    old = legacy()
    for dim in DIMS:
        for task in ('ring','xor'):
            for seed in cfg['seeds']:
                for key,case,_,_,identity in cases(dim,task,seed):
                    inputs[f'{dim}-{key}'] = identity
                    if dim == 2048:
                        continue
                    for arm in 'GQ':
                        row = old[f'{dim}-{key}-{arm}']
                        file = Path(row['path'])
                        assert base.stamp(file) == row['sha256']
                        raw = base.read(file)
                        assert raw['identity']==identity and raw['arm']==arm and raw['c']==base.C
                        check_result(raw,case['permutation'])
                        assert raw['final']['truth_ranks']==[int(row['x1']),int(row['x2'])]
    assert len(inputs)==36
    print('CHECK 48 reused controls and 36 data/split identities',flush=True)
    return dict(source=base.stamp(Path(__file__)), prior=base.stamp(Q_ROOT/'manifest.json'),
                controls=base.stamp(RECORD), gpu=cfg['gpu'], torch=cfg['torch'], numpy=cfg['numpy'],
                steps=cfg['steps'], lr=cfg['lr'], rho=cfg['rho'], c=base.C, dropout=[.5,0],
                arms=list(ARMS), inputs=inputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for dim in DIMS:
        verify_models(dim)
    meta=protocol()
    if args.check:
        return
    if not args.out:
        parser.error('--out required')
    assert torch.cuda.get_device_name() == meta['gpu']
    torch.cuda.set_per_process_memory_fraction(.25)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest=args.out/'manifest.json'
    if manifest.exists():
        assert base.read(manifest)==meta
    else:
        base.write_json(manifest,meta)
    tag=base.stamp(manifest)
    for dim in DIMS:
        for seed in (7,8,9):
            for task in ('ring','xor'):
                for key,case,train,dev,identity in cases(dim,task,seed):
                    assert identity == meta['inputs'][f'{dim}-{key}']
                    perm=case['permutation']
                    x=torch.as_tensor(case['x'][:,perm],device='cuda',dtype=torch.float32)
                    y=torch.as_tensor(2*case['y']-1,device='cuda',dtype=torch.float32)[:,None]
                    for arm in (ARMS if dim==2048 else ARMS[2:]):
                        label=f'{dim}-{key}-{arm}'
                        dest=args.out/f'{label}.json'
                        info=dict(dim=dim,arm=arm,c=base.C,identity=identity,manifest_sha256=tag)
                        if dest.exists():
                            old=base.read(dest)
                            assert all(old[k]==v for k,v in info.items())
                            check_result(old,perm)
                            continue
                        print('START',label,flush=True)
                        start=monotonic()
                        model=model_for(dim,arm).cuda()
                        result=base.fit(model,x[train],y[train],x[dev],y[dev],perm,None)
                        check_result(result,perm)
                        if arm.startswith('Q'):
                            result['final_time_gate']=q.effective_gate(model).cpu().tolist()
                        else:
                            result['final_scales']=[model.endpoint[i].scale.detach().cpu().tolist() for i in BLOCKS]
                        raw=dict(**info,seconds=monotonic()-start,**result)
                        tmp=dest.with_suffix('.part')
                        base.write_json(tmp,raw)
                        tmp.replace(dest)
                        print('DONE',label,result['warm']['truth_ranks'],'->',result['final']['truth_ranks'],
                              round(raw['seconds'],2),flush=True)
                        del model


if __name__=='__main__':
    main()
