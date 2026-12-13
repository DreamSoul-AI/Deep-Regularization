"""1024 Ring ranking and same-weight gate interventions with optional LayerNorm."""
import argparse
from pathlib import Path
from time import monotonic

import torch
import numpy as np
from torch import nn
from torch.nn.utils.parametrizations import weight_norm

from . import compare_flow_g_pre_input_time as pairing
from .check_flow_fisher_init import label_noise

parent = pairing.parent
base = pairing.base
prior = pairing.prior
ARMS = ('layer-norm', 'no-norm', 'weight-norm')
DIM = 1024
LEVELS = (1., .5, 0.)


def cases():
    for name, dim, case, train, dev, identity in pairing.cases():
        if dim == DIM and identity['task'] == 'ring':
            yield name, dim, case, train, dev, identity


def make_model(arm):
    model = parent.make_model(DIM)
    for i in prior.BLOCKS:
        block = model.endpoint[i]
        if arm != 'layer-norm':
            block.norm = nn.Identity()
        if arm == 'weight-norm':
            weight_norm(block.before, dim=0)
    return model


def verify():
    x, y, t = torch.randn(4, DIM), torch.randn(4, 1), torch.rand(4, 1)
    control, stripped, weighted = [make_model(arm) for arm in ARMS]
    torch.testing.assert_close(control.state_dict(), stripped.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(stripped(x, y, t), weighted(x, y, t))
    for model in (stripped, weighted):
        torch.testing.assert_close(model.column_norm(), control.column_norm(), rtol=0, atol=0)
        assert model.endpoint[0].weight.shape == (128, 4100)
        model(x, y, t).square().mean().backward()
        assert torch.isfinite(model.gate.grad).all() and model.gate.grad.norm() > 0
        for i in prior.BLOCKS:
            a, b = control.endpoint[i], model.endpoint[i]
            torch.testing.assert_close(a.before.weight, b.before.weight)
            torch.testing.assert_close(a.modulation.weight, b.modulation.weight, rtol=0, atol=0)
            with torch.no_grad():
                b.modulation.weight[0, 0] = .4
                h, time = torch.randn(4, 128), torch.randn(4, 16)
                assert not torch.allclose(b(h, time), b(h, time + 1))
            assert torch.isfinite(b.modulation.weight.grad).all() and b.modulation.weight.grad.norm() > 0
    count = [sum(p.numel() for p in model.parameters()) for model in (control, stripped, weighted)]
    assert count == [687457, 687457, 687841]
    for model in (control, stripped, weighted):
        original = [model.endpoint[i].norm for i in prior.BLOCKS]
        measured = probe(model, x, y, np.arange(DIM), (1, 2, 3))
        assert len(measured) == 6 and all(np.isfinite(p['rms_zero']) for p in measured)
        assert all(model.endpoint[i].norm is norm for i, norm in zip(prior.BLOCKS, original, strict=True))
    print('CHECK parameter counts, aligned effective weights, same A and live time modulation', count,
          flush=True)


@torch.no_grad()
def probe(model, x, y, perm, selected):
    """Hold a fitted model's weights, all other gates, and the noisy label draws fixed."""
    times, noisy = label_noise(y, 691, 4)
    time, y_t = times.flatten(0, 1), noisy.flatten(0, 1)
    x = x.repeat(len(times), 1)
    inverse = np.argsort(perm)
    norms = [model.endpoint[i].norm for i in prior.BLOCKS]
    fitted = model.gate.detach()
    rows = []
    try:
        for norm in ('on', 'off'):
            for i in prior.BLOCKS:
                module = nn.LayerNorm(128, elementwise_affine=False) if norm == 'on' else nn.Identity()
                model.endpoint[i].norm = module
            learned = model.predict_from_basis(x, y_t, time, gate=fitted)
            for col in selected:
                j = inverse[col - 1]
                predictions = []
                for level in LEVELS:
                    gate = fitted.clone()
                    gate[j] = level
                    predictions.append(model.predict_from_basis(x, y_t, time, gate=gate))
                y_base, y_half, y_zero = predictions
                changes = [float((right - left).square().mean().sqrt())
                           for left, right in ((y_base, y_half), (y_base, y_zero), (learned, y_zero))]
                rows.append(dict(norm=norm, feature=int(col), fitted_gate=float(fitted[j]),
                                 rms_half=changes[0], rms_zero=changes[1], rms_fitted_to_zero=changes[2]))
    finally:
        for i, module in zip(prior.BLOCKS, norms, strict=True):
            model.endpoint[i].norm = module
    return rows


def protocol():
    old = pairing.protocol()
    refs = {k:v for k,v in old['references'].items() if k.startswith('1024-ring-')}
    assert len(refs) == 6
    return dict(source=base.stamp(Path(__file__)), reference_manifest=old['previous'], references=refs,
                arms=list(ARMS), levels=list(LEVELS), draws=4, probe_seed=691,
                **{k:old[k] for k in ('gpu','torch','numpy','steps','lr','rho','c','dropout')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    verify()
    meta = protocol()
    assert {name:identity for name, _, _, _, _, identity in cases()} == {
        name:ref['identity'] for name, ref in meta['references'].items()
    }
    if args.check:
        return
    if args.out is None:
        parser.error('--out required')
    assert torch.cuda.get_device_name() == meta['gpu']
    torch.cuda.set_per_process_memory_fraction(.25)
    args.out.mkdir(exist_ok=True, parents=True)
    manifest = args.out / 'manifest.json'
    if manifest.exists():
        assert base.read(manifest) == meta
    else:
        base.write_json(manifest, meta)
    stamp = base.stamp(manifest)
    for name, _, case, train, dev, identity in cases():
        perm = case['permutation']
        ref = meta['references'][name]
        path = Path(ref['path'])
        old = base.read(path)
        assert base.stamp(path) == ref['sha256'] and old['identity'] == identity
        order = np.argsort(-np.asarray(old['final']['scores']), kind='stable')
        noise = int(next(perm[j] + 1 for j in order if perm[j] > 1))
        selected = sorted({1, 2, 3, noise})
        x = torch.as_tensor(case['x'][:,perm], device='cuda', dtype=torch.float32)
        y = torch.as_tensor(2*case['y']-1, device='cuda', dtype=torch.float32)[:,None]
        vx, vy = x[dev], y[dev]
        for arm in ARMS:
            dest = args.out / f'{name}-{arm}.json'
            tags = dict(identity=identity, dim=DIM, arm=arm, c=meta['c'], reference=ref['sha256'],
                        manifest_sha256=stamp, strongest_reference_noise=noise, probe_features=selected)
            if dest.exists():
                existing = base.read(dest)
                assert all(existing[k] == v for k,v in tags.items())
                prior.check_result(existing, perm)
                continue
            print('START', dest.stem, flush=True)
            started = monotonic()
            model = make_model(arm).cuda()
            result = base.fit(model, x[train], y[train], vx, vy, perm, None)
            prior.check_result(result, perm)
            interventions = probe(model, vx, vy, perm, selected)
            base.write_json(dest, dict(**tags, seconds=monotonic()-started, **result, probe=interventions))
            print('DONE', dest.stem, result['final']['truth_ranks'], flush=True)
            del model


if __name__ == '__main__':
    main()
