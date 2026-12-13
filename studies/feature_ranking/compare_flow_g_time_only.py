"""Q: replace P's factorized residual scale by a single affine time gate."""
import argparse
from pathlib import Path

import torch
from torch import nn

from . import compare_flow_g_norm as parent
from .compare_flow_g_norm import base, INIT

PRIOR = Path('.tmp/flow-g-norm-20261213/results')
TIMES = [0., .25, .5, .75, 1.]


class DirectTimeBlock(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.before, self.norm = block.before, block.norm
        self.modulation, self.after = block.modulation, block.after
        self.time_gate = block.time_gate
        nn.init.constant_(self.time_gate.bias, INIT)

    def forward(self, h, t):
        gamma, beta = self.modulation(t).chunk(2, dim=-1)
        branch = self.after(self.norm(self.before(h)) * (1 + gamma) + beta)
        return h + self.time_gate(t) * branch


def make_model(dim):
    model = parent.make_model(dim, 'P')
    for i in (2, 3, 4):
        model.endpoint[i] = DirectTimeBlock(model.endpoint[i])
    return model


@torch.no_grad()
def effective_gate(model):
    t = model.gate.new_tensor(TIMES)[:, None]
    e = model.time(t)
    return torch.stack([model.endpoint[i].time_gate(e) for i in (2, 3, 4)])


def verify():
    for dim in (1024, 512):
        p, q = parent.make_model(dim, 'P'), make_model(dim)
        old, new = dict(p.named_parameters()), dict(q.named_parameters())
        assert old.keys() - new.keys() == {f'endpoint.{i}.scale' for i in (2,3,4)}
        assert not new.keys() - old.keys()
        for k, v in new.items():
            if not k.endswith('time_gate.bias'):
                torch.testing.assert_close(v, old[k], rtol=0, atol=0)
        assert (effective_gate(q) == INIT).all()
        assert all(isinstance(q.endpoint[i].norm, nn.RMSNorm) for i in (2,3,4))
        x, y, t = torch.randn(8,dim), torch.randn(8,1), torch.rand(8,1)
        torch.testing.assert_close(p(x,y,t), q(x,y,t), rtol=0, atol=0)
        q(x,y,t).square().mean().backward()
        assert q.gate.grad.norm() > 0
        for i in (2,3,4):
            assert q.endpoint[i].time_gate.weight.grad.norm() > 0
        print('CHECK', dim, 'identical initial outputs, P -> Q',
              sum(v.numel() for v in old.values()), sum(v.numel() for v in new.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    verify()
    cfg = parent.check_prior()
    prior = PRIOR / 'manifest.json'
    assert base.read(prior)['source'] == base.stamp(Path(parent.__file__))
    if args.check:
        return
    if not args.out:
        parser.error('--out required')
    assert cfg['gpu'] == torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.25)
    args.out.mkdir(parents=True,exist_ok=True)
    meta = dict(arm='Q', init=INIT, c=base.C, prior=base.stamp(prior),
                source=base.stamp(Path(__file__)), times=TIMES)
    manifest = args.out / 'manifest.json'
    if manifest.exists():
        assert base.read(manifest) == meta
    else:
        base.write_json(manifest, meta)
    for dim in (1024,512):
        for seed in (9,8,7):
            for task in ('xor','ring'):
                for key, case, train, dev, identity in base.cases(task,seed,dim):
                    label = f'{dim}-{key}-Q'
                    refpath = PRIOR / f'{dim}-{key}-P.json'
                    ref = base.read(refpath)
                    assert ref['arm']=='P' and ref['identity']==identity and ref['c']==base.C
                    tags = dict(dim=dim, arm='Q', c=base.C, identity=identity, p_sha256=base.stamp(refpath))
                    dest = args.out / f'{label}.json'
                    if dest.exists():
                        row = base.read(dest)
                        assert all(row[k] == v for k,v in tags.items())
                        continue
                    print('START',label,flush=True)
                    perm = case['permutation']
                    x = torch.as_tensor(case['x'][:,perm],device='cuda',dtype=torch.float32)
                    y = torch.as_tensor(2*case['y']-1,device='cuda',dtype=torch.float32)[:,None]
                    model = make_model(dim).cuda()
                    result = base.fit(model,x[train],y[train],x[dev],y[dev],perm,None)
                    gates = effective_gate(model).cpu().tolist()
                    base.write_json(dest,dict(**tags,final_time_gate=gates,**result))
                    print('DONE',label,result['warm']['truth_ranks'],'->',result['final']['truth_ranks'],
                          result['final']['dev'],flush=True)
                    del model


if __name__ == '__main__':
    main()
