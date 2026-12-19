"""Add a parameter-free LayerNorm between the linear layer and SiLU in pre-G."""
import argparse
from pathlib import Path
from time import monotonic

import torch
from torch import nn

from . import compare_flow_g_pre_input_time as pairing

parent = pairing.parent
base = pairing.base
prior = pairing.prior
cases = pairing.cases
BASE_ARM = parent.ARM
ARM = 'G-pre-double-norm'


class DoubleNormBlock(parent.PreAdaLNBlock):
    def __init__(self, block):
        super().__init__((block.before, block.norm, block.modulation, block.after), 'G')
        self.scale = block.scale
        self.middle_norm = nn.LayerNorm(block.norm.normalized_shape,
                                        eps=block.norm.eps, elementwise_affine=False)

    def forward(self, h, t):
        gamma, beta = self.modulation(t).chunk(2, dim=-1)
        normalized = self.norm(h) * (1 + gamma) + beta
        branch = self.middle_norm(self.before(normalized))
        return h + self.scale * self.after(branch)


def make_model(dim):
    model = parent.make_model(dim)
    for i in prior.BLOCKS:
        model.endpoint[i] = DoubleNormBlock(model.endpoint[i])
    return model


def verify(dim):
    ref, model = parent.make_model(dim), make_model(dim)
    torch.testing.assert_close(model.state_dict(), ref.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(model.column_norm(), ref.column_norm(), rtol=0, atol=0)
    x, y, t = torch.randn(5, dim), torch.randn(5, 1), torch.rand(5, 1)
    torch.testing.assert_close(model.first_input(x, t, model.gate, y),
                               ref.first_input(x, t, ref.gate, y), rtol=0, atol=0)
    for i in prior.BLOCKS:
        block = model.endpoint[i]
        h, time = torch.randn(5, 128), torch.randn(5, 16)
        with torch.no_grad():
            block.modulation.bias.copy_(torch.randn_like(block.modulation.bias))
            gamma, beta = block.modulation(time).chunk(2, dim=-1)
            branch = block.before(block.norm(h) * (1 + gamma) + beta)
            branch = nn.functional.layer_norm(branch, (128,), eps=block.norm.eps)
            expected = h + block.scale * block.after(branch)
            torch.testing.assert_close(block(h, time), expected, rtol=0, atol=0)
            assert not torch.allclose(block(h, time), parent.PreAdaLNBlock.forward(block, h, time))
    model(x, y, t).square().mean().backward()
    for p in (model.gate, model.endpoint[2].before.weight, model.endpoint[2].modulation.weight):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0
    print('CHECK', dim, 'same parameters, entry and A; active second norm and finite gradients', flush=True)


def protocol():
    info = pairing.protocol()
    info['pairing_source'] = info.pop('source')
    del info['arms'], info['encoder_seed']
    return dict(info, arm=ARM, source=base.stamp(Path(__file__)),
                order=['AdaLN', 'Linear', 'LayerNorm', 'SiLU', 'LayerScale', 'add'],
                second_norm_affine=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for dim in parent.matches.DIMS:
        verify(dim)
    meta = protocol()
    print('CHECK 24 verified pre-G pairs', flush=True)
    if args.check:
        return
    if not args.out:
        parser.error('--out required')
    assert torch.cuda.get_device_name() == meta['gpu']
    torch.cuda.set_per_process_memory_fraction(.25)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / 'manifest.json'
    if manifest.exists():
        assert base.read(manifest) == meta
    else:
        base.write_json(manifest, meta)
    stamp = base.stamp(manifest)
    for name, dim, case, train, dev, identity in cases():
        perm = case['permutation']
        ref = meta['references'][name]
        assert ref['identity'] == identity and base.stamp(Path(ref['path'])) == ref['sha256']
        path = args.out / f'{name}-{ARM}.json'
        tags = dict(dim=dim, identity=identity, arm=ARM, c=meta['c'],
                    reference=ref['sha256'], manifest_sha256=stamp)
        if path.exists():
            result = base.read(path)
            assert all(result[k] == v for k, v in tags.items())
            prior.check_result(result, perm)
            continue
        print('START', path.stem, flush=True)
        started = monotonic()
        x = torch.as_tensor(case['x'][:, perm], dtype=torch.float32, device='cuda')
        y = torch.as_tensor(2 * case['y'] - 1, dtype=torch.float32, device='cuda')[:, None]
        model = make_model(dim).cuda()
        result = base.fit(model, x[train], y[train], x[dev], y[dev], perm, None)
        prior.check_result(result, perm)
        base.write_json(path, dict(**tags, seconds=monotonic()-started, **result))
        print('DONE', path.stem, result['warm']['truth_ranks'], '->',
              result['final']['truth_ranks'], flush=True)
        del model


if __name__ == '__main__':
    main()
