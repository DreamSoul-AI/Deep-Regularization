"""R: keep G's AdaLN and replace its static LayerScale by Q's affine time gate."""
import argparse
from pathlib import Path

import torch
from torch import nn

from . import compare_flow_g_time_only as direct
from .compare_flow_g_norm import INIT, base, ls

Q_ROOT = Path('.tmp/flow-g-time-only-20261213/results')


def make_model(dim):
    model = direct.parent.make_model(dim, 'O')
    for i in (2, 3, 4):
        model.endpoint[i] = direct.DirectTimeBlock(model.endpoint[i])
    return model


def verify():
    for dim in (1024, 512):
        g, r, q = ls.make_model(dim, 'G'), make_model(dim), direct.make_model(dim)
        gp, rp = dict(g.named_parameters()), dict(r.named_parameters())
        assert gp.keys() - rp.keys() == {f'endpoint.{i}.scale' for i in (2,3,4)}
        assert rp.keys() - gp.keys() == {f'endpoint.{i}.time_gate.{k}' for i in (2,3,4)
                                         for k in ('weight','bias')}
        for k in gp.keys() & rp.keys():
            torch.testing.assert_close(gp[k], rp[k], rtol=0, atol=0)
        torch.testing.assert_close(r.state_dict(), q.state_dict(), rtol=0, atol=0)
        assert (direct.effective_gate(r) == INIT).all()
        x, y, t = torch.randn(8,dim), torch.randn(8,1), torch.rand(8,1)
        torch.testing.assert_close(g(x,y,t), r(x,y,t), rtol=0, atol=0)
        r(x,y,t).square().mean().backward()
        assert r.gate.grad.norm() > 0
        for i in (2,3,4):
            assert isinstance(r.endpoint[i].norm, nn.LayerNorm)
            assert isinstance(q.endpoint[i].norm, nn.RMSNorm)
            assert isinstance(r.endpoint[i].after, nn.SiLU)
            assert r.endpoint[i].time_gate.weight.grad.norm() > 0
        print('CHECK',dim,'identical initial G/R outputs and R/Q parameters')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    verify()
    cfg = direct.parent.check_prior()
    qpath = Q_ROOT / 'manifest.json'
    qmeta = base.read(qpath)
    assert qmeta['source'] == base.stamp(Path(direct.__file__))
    assert qmeta['prior'] == base.stamp(direct.PRIOR / 'manifest.json')
    assert base.read(direct.PRIOR / 'manifest.json')['source'] == base.stamp(Path(direct.parent.__file__))
    if args.check:
        return
    if not args.out:
        parser.error('--out required')
    assert cfg['gpu'] == torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.25)
    args.out.mkdir(parents=True, exist_ok=True)
    meta = dict(arm='R', init=INIT, c=base.C, prior=base.stamp(qpath),
                source=base.stamp(Path(__file__)), times=direct.TIMES)
    manifest = args.out / 'manifest.json'
    if manifest.exists():
        assert base.read(manifest) == meta
    else:
        base.write_json(manifest, meta)
    for dim in (1024,512):
        for seed in (9,8,7):
            for task in ('xor','ring'):
                for key, case, train, dev, identity in base.cases(task,seed,dim):
                    label = f'{dim}-{key}-R'
                    tags = dict(dim=dim, arm='R', c=base.C, identity=identity)
                    for arm, folder in [('G',direct.parent.PRIOR), ('Q',Q_ROOT)]:
                        path = folder / f'{dim}-{key}-{arm}.json'
                        ref = base.read(path)
                        assert ref['identity']==identity and ref['arm']==arm and ref['c']==base.C
                        tags[arm + '_sha256'] = base.stamp(path)
                    dest = args.out / f'{label}.json'
                    if dest.exists():
                        row = base.read(dest)
                        assert all(row[k]==v for k,v in tags.items())
                        continue
                    print('START',label,flush=True)
                    perm = case['permutation']
                    x = torch.as_tensor(case['x'][:,perm],device='cuda',dtype=torch.float32)
                    y = torch.as_tensor(2*case['y']-1,device='cuda',dtype=torch.float32)[:,None]
                    model = make_model(dim).cuda()
                    result = base.fit(model,x[train],y[train],x[dev],y[dev],perm,None)
                    gates = direct.effective_gate(model).cpu().tolist()
                    base.write_json(dest,dict(**tags,final_time_gate=gates,**result))
                    print('DONE',label,result['warm']['truth_ranks'],'->',result['final']['truth_ranks'],
                          result['final']['dev'],flush=True)
                    del model


if __name__ == '__main__':
    main()
