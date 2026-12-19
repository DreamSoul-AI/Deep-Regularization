"""H3-inspired time conditioning for the 1024-column joint-input ranking study."""
import argparse
from hashlib import sha256
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
import numpy as np

from .compare_flow_adaln import NormalizedProjection
from .compare_grouped_flow import WIDTH, fit
from .compare_gaussian_flow_column_projection import read
from .check_flow_fisher_init import write_json
from .ranking_seed_sweep import digest, generate_cases

ARMS = ('sinusoidal', 'scalar')
CONDITION = 64
FF_WIDTH = 344


class TimeCondition(nn.Module):
    """Unscaled t as in H3. Compress the shared time MLP to 128 -> 64."""
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.register_buffer('freqs', 10000. ** (-torch.arange(16, dtype=torch.float32) / 16))
        self.out = nn.Linear(WIDTH, CONDITION)
        self.proj = nn.Linear(32 if arm == 'sinusoidal' else 1, WIDTH)

    def forward(self, time):
        if self.arm == 'sinusoidal':
            phase = time * self.freqs
            time = torch.cat([phase.cos(), phase.sin()], dim=-1)
        return self.out(F.silu(self.proj(time)))


class GatedResidual(nn.Module):
    """Adapt only the feed-forward branch. This gate does not rank features."""
    def __init__(self):
        super().__init__()
        self.rms = nn.RMSNorm(WIDTH, eps=1e-5)
        self.modulation = nn.Linear(CONDITION, 3 * WIDTH)
        self.expand = nn.Linear(WIDTH, 2 * FF_WIDTH, bias=False)
        self.reduce = nn.Linear(FF_WIDTH, WIDTH, bias=False)

    def forward(self, x, activated_time):
        shift, scale, residual_gate = self.modulation(activated_time).chunk(3, dim=-1)
        h = self.rms(x) * (1 + scale) + shift
        value, gate = self.expand(h).chunk(2, dim=-1)
        return x + residual_gate * self.reduce(value * F.silu(gate))


class ConditionedHead(nn.ModuleList):
    def __init__(self, stem, head, arm):
        # Construct common weights before the arm-specific projection. Index 0
        # defines the ranking blocks. Index -1 is replaced during X pretraining.
        super().__init__([stem, GatedResidual(), GatedResidual(),
                          nn.RMSNorm(WIDTH, eps=1e-5), nn.Linear(CONDITION, 2 * WIDTH),
                          TimeCondition(arm), head])

    def forward(self, inputs):
        h = self[0](inputs[:, :-1])
        condition = F.silu(self[5](inputs[:, -1:]))
        h = self[1](h, condition)
        h = self[2](h, condition)
        shift, scale = self[4](condition).chunk(2, dim=-1)
        return self[-1](self[3](h) * (1 + scale) + shift)


class H3Projection(NormalizedProjection):
    def __init__(self, dimension, encoding):
        super().__init__(dimension, 'joint')
        self.time = nn.Identity()  # pass one separate t, no legacy Fourier tail
        self.endpoint = ConditionedHead(self.endpoint[0], self.endpoint[-1], encoding)


def verify():
    dim = 9
    ref = NormalizedProjection(dim, 'joint')
    x = torch.randn(10, dim)
    y = torch.randn(10, 1)
    t = torch.linspace(0, 1, 10)[:, None]
    models = [H3Projection(dim, arm) for arm in ARMS]
    for name, p in models[0].named_parameters():
        if not name.startswith('endpoint.5.proj.'):
            torch.testing.assert_close(p, models[1].get_parameter(name))
    for model in models:
        inputs = model.first_input(x, t, model.gate, y)
        torch.testing.assert_close(inputs[:, :-1], ref.first_input(x, t, ref.gate, y)[:, :-16])
        torch.testing.assert_close(inputs[:, -1:], t)
        torch.testing.assert_close(model.column_norm(), ref.column_norm())
        assert model.endpoint[0].in_features == (dim+1)*4
        assert not model.first_input(x, t, model.gate)[:, -5:-1].count_nonzero()
        protected = model.first_input(x, t, torch.zeros(dim), y)
        assert not protected[:, :dim*4].count_nonzero()
        torch.testing.assert_close(protected[:, -5:], inputs[:, -5:])
        assert not torch.allclose(model.endpoint(inputs), model.endpoint(model.first_input(x, 1-t, model.gate, y)))
        model(x, y, t).square().mean().backward()
        for p in (model.gate, model.y_projection, model.endpoint[5].proj.weight, model.endpoint[4].weight):
            assert torch.isfinite(p.grad).all() and p.grad.norm() > 0
        for block in (model.endpoint[1], model.endpoint[2]):
            assert all(g.norm() > 0 for g in block.modulation.weight.grad.chunk(3))
            with torch.no_grad():
                block.modulation.weight[-WIDTH:].zero_()
                block.modulation.bias[-WIDTH:].zero_()
                h = torch.randn(10, WIDTH)
                torch.testing.assert_close(h, block(h, torch.randn(10, CONDITION)))
    print('Checked joint stem, identical shared weights, Y protection, time gradients, residual identity')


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
    cfg = prev['previous']['previous']['control']
    assert cfg['x_dimension'] == 1024 and cfg['steps'] == [1500, 3000, 6000]
    assert torch.cuda.get_device_name() == cfg['gpu'] and str(torch.__version__) == cfg['torch']
    assert np.__version__ == cfg['numpy']
    torch.cuda.set_per_process_memory_fraction(.25)
    sources = {**prev['previous']['sources'], 'compare_flow_adaln.py': prev['source_sha256']}
    for name, stamp in sources.items():
        assert sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() == stamp, name
    manifest = dict(previous=prev, arms=list(ARMS), source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                    width=WIDTH, ff_width=FF_WIDTH, condition=CONDITION, blocks=2, input_width=4100)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / 'manifest.json'
    if path.exists():
        assert read(path) == manifest
    else:
        write_json(path, manifest)
    for seed in cfg['seeds']:
        for task in ('ring', 'xor'):
            for fold, case in enumerate(generate_cases(seed, task, 1024)):
                if fold not in cfg['folds']:
                    continue
                order = np.random.default_rng(15).permutation(case['train'])
                train, dev = order[128:], order[:128]
                identity = dict(task=task, seed=seed, fold=fold, data_sha256=digest(case),
                                split_sha256=digest(dict(train=train, dev=dev)))
                key = f'{task}-seed{seed}-fold{fold}'
                baseline = args.previous / f'{key}-joint.json'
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
                    model = H3Projection(1024, arm).cuda()
                    result = fit(model, x[train], y[train], x[dev], y[dev], permutation, cfg['steps'])
                    write_json(dest, dict(identity=identity, arm=arm, baseline_sha256=reference,
                                          input_width=model.endpoint[0].in_features, **result))
                    choice = result['candidates'][result['selected']]
                    print('SELECTED', key, arm, result['warmup']['truth_ranks'], '->',
                          choice['truth_ranks'], choice['validation_mse'], flush=True)


if __name__ == '__main__':
    main()
