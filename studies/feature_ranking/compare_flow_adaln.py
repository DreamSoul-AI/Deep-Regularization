"""Matched 1024-feature time conditioning study. Keep the original fit and ranking."""
import argparse
from hashlib import sha256
from pathlib import Path

import torch
import numpy as np
from torch import nn

from .check_flow_fisher_init import write_json
from .compare_gaussian_flow_projected_time import GlobalTimeProjection, read
from .compare_grouped_flow import WIDTH, fit
from .ranking_seed_sweep import digest, generate_cases

ARMS = ('hidden', 'joint', 'both', 'ln')


class TimeMLP(nn.ModuleList):
    """Keep index 0 for A and index -1 for the temporary X pretraining head."""
    def __init__(self, original, arm, dimension):
        stem = original[0]
        self.use_input_time = arm in ('ln', 'both')
        self.adaptive = arm != 'ln'
        if not self.use_input_time:
            # Copy the same X weights and the surviving Y slots. No time weights.
            width = dimension * 4 + (4 if arm == 'joint' else 32)
            stem = nn.Linear(width, WIDTH)
            with torch.no_grad():
                stem.weight.copy_(original[0].weight[:, :width])
                stem.bias.copy_(original[0].bias)
        layers = [stem, original[1]]
        for index in (2, 4, 6):
            layers.extend([original[index], nn.LayerNorm(WIDTH, elementwise_affine=not self.adaptive)])
            if self.adaptive:
                modulation = nn.Linear(16, 2 * WIDTH)
                nn.init.zeros_(modulation.weight)
                nn.init.zeros_(modulation.bias)
                layers.append(modulation)
            layers.append(original[index + 1])
        super().__init__([*layers, original[-1]])

    def forward(self, inputs):
        # The Fourier embedding travels as a side input when the stem excludes t.
        e = inputs[:, -16:]
        h = self[1](self[0](inputs if self.use_input_time else inputs[:, :-16]))
        i = 2
        for _ in range(3):
            h = self[i + 1](self[i](h))
            i += 2
            if self.adaptive:
                gamma, beta = self[i](e).chunk(2, dim=-1)
                h = h * (1 + gamma) + beta
                i += 1
            h = self[i](h)
            i += 1
        return self[-1](h)


class NormalizedProjection(GlobalTimeProjection):
    def __init__(self, dimension, arm):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(dimension)
        self.arm = arm
        self.endpoint = TimeMLP(self.endpoint, arm, dimension)
        if arm == 'joint':
            # Independent extra projection, drawn using the X initialization rule.
            gen = torch.Generator().manual_seed(23)
            raw = torch.randn(dimension + 1, 32, 4, generator=gen)[-1]
            temporal = (-(.5 - self.time_knots).square() / .10).exp()
            self.y_projection = nn.Parameter((torch.linalg.qr(raw).Q.reshape(8, 4, 4)
                                              * temporal[None, :, None]).sum(dim=1))

    def first_input(self, x, time, gate, label=None):
        if self.arm != 'joint':
            return super().first_input(x, time, gate, label)
        # Y shares the feature encoding rule but never an X gate or X weights.
        values = torch.cat((x, torch.zeros_like(time) if label is None else label), dim=1)
        raw = values.unsqueeze(-1)
        features = torch.cat(((-(raw - self.spatial_knots).square() / .65).exp(), raw), dim=-1)
        x4 = torch.bmm((features[:, :-1] * gate[:, None]).transpose(0, 1),
                       self.column_projection).transpose(0, 1)
        y4 = x.new_zeros(len(x), 4) if label is None else features[:, -1] @ self.y_projection
        return torch.cat((x4.flatten(1), y4, self.time(time)), dim=1)

    @torch.no_grad()
    def column_norm(self):
        # Strip all non-X channels regardless of where the time embedding enters.
        block = self.endpoint[0].weight[:, :self.dimension * 4]
        block = block.reshape(WIDTH, self.dimension, 4).transpose(0, 1)
        return (block @ self.column_projection.transpose(1, 2)).norm(dim=(1, 2))


def verify():
    dim = 7
    ref = GlobalTimeProjection(dim)
    models = {arm: NormalizedProjection(dim, arm) for arm in ARMS}
    x, y, t = torch.randn(9, dim), torch.randn(9, 1), torch.rand(9, 1)
    torch.testing.assert_close(models['ln'](x, y, t), models['both'](x, y, t))
    for arm, model in models.items():
        torch.testing.assert_close(model.column_norm(), ref.column_norm())
        assert model.endpoint[0].in_features == dim * 4 + dict(joint=4, hidden=32, both=48, ln=48)[arm]
        a = model.first_input(x, t, model.gate, y)
        torch.testing.assert_close(a[:, :dim*4], ref.first_input(x, t, ref.gate, y)[:, :dim*4])
        b = model.first_input(x + 1, t, torch.zeros(dim), y)
        assert not b[:, :dim*4].count_nonzero()
        torch.testing.assert_close(a[:, dim*4:], b[:, dim*4:])
        assert not model.first_input(x, t, model.gate)[:, dim*4:-16].count_nonzero()
        model(x, y, t).square().mean().backward()
        assert model.gate.grad.norm() > 0
        if arm == 'joint':
            assert model.y_projection.grad.norm() > 0
        if arm in ('hidden', 'joint'):
            shifted = torch.cat((a[:, :-16], model.time(1 - t)), dim=1)
            torch.testing.assert_close(model.endpoint(a), model.endpoint(shifted))
            with torch.no_grad():
                for i in (4, 8, 12):
                    assert model.endpoint[i].weight.grad.norm() > 0
                    # sin(2*pi*t) changes sign under t -> 1-t, cos does not.
                    model.endpoint[i].weight[0, 8] = 1.
                assert not torch.allclose(model.endpoint(a), model.endpoint(shifted))
    print('Verified time paths, initial equivalence, gradients, X scores and Y protection')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    verify()
    if args.check:
        return
    if args.out is None or args.previous is None:
        parser.error('Provide --out and --previous')
    prev = read(args.previous / 'manifest.json')
    cfg = prev['previous']['control']
    dim = cfg['x_dimension']
    assert dim == 1024 and prev['experiment'] == 'global_time_project4'
    assert torch.cuda.get_device_name() == cfg['gpu'] and str(torch.__version__) == cfg['torch']
    assert np.__version__ == cfg['numpy']
    torch.cuda.set_per_process_memory_fraction(.25)
    for name, stamp in prev['sources'].items():
        assert sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() == stamp, name
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = dict(previous=prev, arms=list(ARMS), source_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    path = args.out / 'manifest.json'
    if path.exists():
        assert read(path) == manifest
    else:
        write_json(path, manifest)
    for seed in cfg['seeds']:
        for task in ('ring', 'xor'):
            for fold, case in enumerate(generate_cases(seed, task, dim)):
                if fold not in cfg['folds']:
                    continue
                order = np.random.default_rng(15).permutation(case['train'])
                train, dev = order[128:], order[:128]
                identity = dict(task=task, seed=seed, fold=fold, data_sha256=digest(case),
                                split_sha256=digest(dict(train=train, dev=dev)))
                key = f'{task}-seed{seed}-fold{fold}'
                baseline = args.previous / f'{key}-global-time.json'
                assert read(baseline)['identity'] == identity
                reference = sha256(baseline.read_bytes()).hexdigest()
                permutation = case['permutation']
                x = torch.as_tensor(case['x'][:, permutation], device='cuda', dtype=torch.float32)
                y = torch.as_tensor(2 * case['y'] - 1, device='cuda', dtype=torch.float32)[:, None]
                for arm in ARMS:
                    dest = args.out / f'{key}-{arm}.json'
                    if dest.exists():
                        old = read(dest)
                        assert old['identity'] == identity and old['arm'] == arm and old['baseline_sha256'] == reference
                        continue
                    print(key, arm, flush=True)
                    model = NormalizedProjection(dim, arm).cuda()
                    result = fit(model, x[train], y[train], x[dev], y[dev], permutation, cfg['steps'])
                    write_json(dest, dict(identity=identity, arm=arm, baseline_sha256=reference,
                                          input_width=model.endpoint[0].in_features, **result))
                    choice = result['candidates'][result['selected']]
                    print('SELECTED', key, arm, result['warmup']['truth_ranks'], '->',
                          choice['truth_ranks'], choice['validation_mse'], flush=True)


if __name__ == '__main__':
    main()
