"""Matched LayerScale and two-layer FFN tests under the existing fixed-C protocol."""
import argparse
from pathlib import Path

import torch
from torch import nn
import numpy as np

from . import compare_flow_fixed_backbones as base

PRIOR = Path('.tmp/flow-fixed-backbones-20261213/results')
ARMS = {'G': 'Residual + LayerScale', 'H': 'Pre-AdaLN FFN', 'I': 'Pre-AdaLN FFN + LayerScale'}
WIDTH = base.WIDTH
INIT = 0.1


class ResidualBlock(nn.Module):
    def __init__(self, layers, arm):
        super().__init__()
        linear, self.norm, self.modulation, activation = layers
        self.single = arm == 'G'
        self.before = linear if self.single else nn.Identity()
        self.after = activation if self.single else nn.Sequential(
            nn.Linear(WIDTH, 2 * WIDTH), activation, nn.Linear(2 * WIDTH, WIDTH))
        self.scale = nn.Parameter(torch.full((WIDTH,), INIT)) if arm != 'H' else None

    def forward(self, h, t):
        gamma, beta = self.modulation(t).chunk(2, dim=-1)
        y = self.after(self.norm(self.before(h)) * (1 + gamma) + beta)
        return h + (self.scale * y if self.scale is not None else y)


class ResidualEndpoint(nn.ModuleList):
    """Keep the original stem and the swappable X/Y prediction head."""
    def __init__(self, original, arm):
        layers = list(original)
        blocks = [ResidualBlock(layers[i:i + 4], arm) for i in (2, 6, 10)]
        super().__init__([*layers[:2], *blocks, layers[-1]])

    def forward(self, inputs):
        h = self[1](self[0](inputs[:, :-16]))
        for k in (2, 3, 4):
            h = self[k](h, inputs[:, -16:])
        return self[-1](h)


def make_model(dim, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    model = base.make_model(dim, 'A')
    model.endpoint = ResidualEndpoint(model.endpoint, arm)
    return model


def verify():
    for dim in (512, 1024):
        models = {a: make_model(dim, a) for a in ARMS}
        ref = base.make_model(dim, 'B')
        x, y, t = torch.randn(8, dim), torch.randn(8, 1), torch.rand(8, 1)
        for a, model in models.items():
            print('CHECK', dim, a, sum(p.numel() for p in model.parameters()))
            torch.testing.assert_close(model.column_norm(), ref.column_norm(), rtol=0, atol=0)
            assert model.endpoint[0].in_features == 4 * (dim + 1)
            model(x, y, t).square().mean().backward()
            assert torch.isfinite(model.gate.grad).all() and model.gate.grad.norm() > 0
            if a == 'H':
                continue
            scales = [model.endpoint[i].scale for i in (2, 3, 4)]
            assert len({s.data_ptr() for s in scales}) == 3
            with torch.no_grad():
                for s in scales:
                    assert s.shape == (128,) and (s == INIT).all()
                    assert torch.isfinite(s.grad).all() and s.grad.norm() > 0
                    s.fill_(1)
                target = ref if a == 'G' else models['H']
                torch.testing.assert_close(model(x, y, t), target(x, y, t), rtol=0, atol=0)
                for s in scales:
                    s.zero_()
                # Check only the residual network, before the outer flow denoising skip.
                features = model.first_input(x, t, model.gate, y)
                stem = model.endpoint[1](model.endpoint[0](features[:, :-16]))
                torch.testing.assert_close(model.endpoint(features), model.endpoint[-1](stem))


def check_prior():
    manifest = base.read(PRIOR / 'manifest.json')
    assert manifest['source'] == base.stamp(Path(base.__file__))
    prior = manifest['prior']
    assert prior['source'] == base.stamp(Path(base.__file__).with_name('compare_flow_fixed_c_512.py'))
    cfg = prior['previous']
    assert (prior['c'], prior['warm_dropout'], prior['post_dropout']) == (base.C, .5, 0)
    assert cfg['steps'] == [1500, 3000, 6000] and cfg['lr'] == base.BASE_LR and cfg['rho'] == base.core.RHO
    assert cfg['seeds'] == [7, 8, 9] and cfg['folds'] == [0, 1]
    assert cfg['torch'] == str(torch.__version__) and cfg['numpy'] == np.__version__
    for name, expected in cfg['sources'].items():
        src = Path('src/deep_regularization') / name if name == 'feature_selection_data.py' else Path(__file__).with_name(name)
        assert base.stamp(src) == expected, name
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
    for dim in (1024, 512):
        for seed in (8, 9, 7):
            for task in ('xor', 'ring'):
                for key, case, train, dev, identity in base.cases(task, seed, dim):
                    perm = case['permutation']
                    x = torch.as_tensor(case['x'][:, perm], device='cuda', dtype=torch.float32)
                    y = torch.as_tensor(2 * case['y'] - 1, device='cuda', dtype=torch.float32)[:, None]
                    for arm in ARMS:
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
                                  for i in (2, 3, 4)] if arm != 'H' else []
                        base.write_json(dest, dict(dim=dim, arm=arm, c=base.C, identity=identity,
                                                   final_scales=scales, **result))
                        print('DONE', label, result['warm']['truth_ranks'], '->',
                              result['final']['truth_ranks'], result['final']['dev'], flush=True)
                        del model


if __name__ == '__main__':
    main()
