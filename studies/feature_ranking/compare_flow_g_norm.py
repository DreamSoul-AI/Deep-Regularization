"""Two-by-two normalization and time-gate experiment on the original single-layer G."""
import argparse
from pathlib import Path

import torch
from torch import nn

from . import compare_flow_layerscale as ls
from .compare_flow_layerscale import base, WIDTH, INIT

PRIOR = Path('.tmp/flow-layerscale-20261213/results')
ARMS = {'N': 'G + RMSNorm', 'O': 'G + time gate', 'P': 'G + RMSNorm + time gate'}


class TimeGatedBlock(nn.Module):
    """Use G's original weights. Only gate its residual before addition."""
    def __init__(self, block):
        super().__init__()
        assert block.single and isinstance(block.after, nn.SiLU)
        self.before, self.norm, self.modulation = block.before, block.norm, block.modulation
        self.after, self.scale = block.after, block.scale
        self.time_gate = nn.Linear(16, WIDTH)
        nn.init.zeros_(self.time_gate.weight)
        nn.init.zeros_(self.time_gate.bias)

    def forward(self, h, t):
        gamma, beta = self.modulation(t).chunk(2, dim=-1)
        branch = self.after(self.norm(self.before(h)) * (1 + gamma) + beta)
        return h + self.scale * ((1 + self.time_gate(t)) * branch)


def make_model(dim, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    model = ls.make_model(dim, 'G')
    for i in (2, 3, 4):
        block = model.endpoint[i]
        if arm in ('N', 'P'):
            assert not block.norm.elementwise_affine
            block.norm = nn.RMSNorm(WIDTH, eps=block.norm.eps, elementwise_affine=False)
        if arm in ('O', 'P'):
            model.endpoint[i] = TimeGatedBlock(block)
    return model


def verify():
    for dim in (1024, 512):
        models = {'G': ls.make_model(dim, 'G'), **{a: make_model(dim, a) for a in ARMS}}
        x, y, t = torch.randn(8, dim), torch.randn(8, 1), torch.rand(8, 1)
        ref = models['G']
        for arm, model in models.items():
            params = dict(model.named_parameters())
            original = dict(ref.named_parameters())
            for key, p in original.items():
                torch.testing.assert_close(params[key], p, rtol=0, atol=0)
            extras = set(params) - set(original)
            assert len(extras) == (6 if arm in 'OP' else 0)
            assert all('.time_gate.' in key for key in extras)
            torch.testing.assert_close(model.column_norm(), ref.column_norm(), rtol=0, atol=0)
            model(x, y, t).square().mean().backward()
            assert torch.isfinite(model.gate.grad).all() and model.gate.grad.norm() > 0
            for i in (2, 3, 4):
                block = model.endpoint[i]
                assert isinstance(block.norm, nn.RMSNorm if arm in 'NP' else nn.LayerNorm)
                assert isinstance(block.after, nn.SiLU) and isinstance(block.before, nn.Linear)
                assert block.scale.shape == (128,) and (block.scale == INIT).all()
                assert block.scale.grad.norm() > 0
                if arm in 'OP':
                    assert block.time_gate.weight.grad.norm() > 0
            print('CHECK', dim, arm, sum(p.numel() for p in model.parameters()))
        with torch.no_grad():
            for a, b in [('G', 'O'), ('N', 'P')]:
                torch.testing.assert_close(models[a](x,y,t), models[b](x,y,t), rtol=0, atol=0)
                block = models[b].endpoint[2]
                block.time_gate.bias.fill_(-1)
                h = torch.randn(8, WIDTH)
                torch.testing.assert_close(block(h, torch.randn(8,16)), h, rtol=0, atol=0)


def check_prior():
    cfg = ls.check_prior()
    prev = base.read(PRIOR / 'manifest.json')
    assert prev['source'] == base.stamp(Path(ls.__file__))
    assert prev['prior'] == base.stamp(ls.PRIOR / 'manifest.json')
    assert prev['init'] == INIT and prev['c'] == base.C
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    verify()
    cfg = check_prior()
    if args.check:
        return
    if not args.out:
        parser.error('--out required')
    assert cfg['gpu'] == torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.25)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = dict(arms=ARMS, init=INIT, c=base.C, prior=base.stamp(PRIOR / 'manifest.json'),
                    source=base.stamp(Path(__file__)), dimensions=[1024, 512])
    path = args.out / 'manifest.json'
    if path.exists():
        assert base.read(path) == manifest
    else:
        base.write_json(path, manifest)
    for arms in ("N", "OP"):
        for dim in (1024, 512):
            for seed in (8, 9, 7):
                for task in ('xor', 'ring'):
                    for key, case, train, dev, identity in base.cases(task, seed, dim):
                        perm = case['permutation']
                        x = torch.as_tensor(case['x'][:, perm], device='cuda', dtype=torch.float32)
                        y = torch.as_tensor(2 * case['y'] - 1, device='cuda', dtype=torch.float32)[:, None]
                        for arm in arms:
                            label = f'{dim}-{key}-{arm}'
                            dest = args.out / f'{label}.json'
                            if dest.exists():
                                row = base.read(dest)
                                assert row['identity'] == identity and row['arm'] == arm
                                assert row['c'] == base.C and row['dim'] == dim
                                continue
                            print('START', label, flush=True)
                            model = make_model(dim, arm).cuda()
                            result = base.fit(model, x[train], y[train], x[dev], y[dev], perm, None)
                            scales = [model.endpoint[i].scale.detach().cpu().tolist()
                                      for i in (2, 3, 4)]
                            base.write_json(dest, dict(dim=dim, arm=arm, c=base.C, identity=identity,
                                                       final_scales=scales, **result))
                            print('DONE', label, result['warm']['truth_ranks'], '->',
                                  result['final']['truth_ranks'], result['final']['dev'], flush=True)
                            del model


if __name__ == '__main__':
    main()
