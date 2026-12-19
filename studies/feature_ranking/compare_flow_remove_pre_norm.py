"""Remove pre-normalization at 2048 features while preserving time modulation."""
import argparse
import csv
from pathlib import Path
from time import monotonic

import torch
from torch import nn

from . import compare_flow_pre_rms_layerscale as pairing

base = pairing.base
prior = pairing.prior
DIM = 2048
MAKERS = {
    'LayerNorm-static': pairing.g.make_model,
    'RMSNorm-static': pairing.make_model,
    'LayerNorm-time': pairing.q_layer.make_model,
    'RMSNorm-time': pairing.q_rms.make_model,
}
ARMS = ('no-norm-static', 'no-norm-time')
PARENTS = dict(zip(ARMS, ('LayerNorm-static', 'RMSNorm-time'), strict=True))
ARCHIVE = Path('.tmp/flow-pre-rms-layerscale-20261214/results/manifest.json')
INDEX = pairing.ROOT / '20261214-flow-pre-rms-layerscale' / 'paired.csv'


def cases():
    for name, dim, case, train, dev, identity in pairing.cases():
        if dim == DIM:
            yield name, dim, case, train, dev, identity


def strip_norm(model):
    for i in prior.BLOCKS:
        assert isinstance(model.endpoint[i].norm, (nn.LayerNorm, nn.RMSNorm))
        model.endpoint[i].norm = nn.Identity()
    return model


def make_model(arm):
    return strip_norm(MAKERS[PARENTS[arm]](DIM))


def verify():
    x, y, t = torch.randn(5, DIM), torch.randn(5, 1), torch.rand(5, 1)
    stripped = {}
    for name, maker in MAKERS.items():
        ref, model = maker(DIM), strip_norm(maker(DIM))
        torch.testing.assert_close(model.state_dict(), ref.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(model.column_norm(), ref.column_norm(), rtol=0, atol=0)
        torch.testing.assert_close(model.first_input(x, t, model.gate, y),
                                   ref.first_input(x, t, ref.gate, y), rtol=0, atol=0)
        for i in prior.BLOCKS:
            block = model.endpoint[i]
            h, e = torch.randn(5, 128), torch.randn(5, 16)
            gamma, beta = block.modulation(e).chunk(2, dim=-1)
            scale = block.scale if name.endswith('-static') else block.time_gate(e)
            expected = h + scale * block.after(block.before((1 + gamma) * h + beta))
            torch.testing.assert_close(block(h, e), expected, rtol=0, atol=0)
            assert not torch.allclose(block(h, e), ref.endpoint[i](h, e))
        prediction = model(x, y, t)
        prediction.square().mean().backward()
        block = model.endpoint[2]
        scaling = block.scale if name.endswith('-static') else block.time_gate.weight
        for p in (model.gate, block.modulation.weight, scaling):
            assert torch.isfinite(p.grad).all() and p.grad.norm() > 0
        stripped[name] = sum(p.numel() for p in model.parameters()), model.state_dict(), prediction.detach()
    for suffix in ('static', 'time'):
        count_ln, state_ln, y_ln = stripped[f'LayerNorm-{suffix}']
        count_rms, state_rms, y_rms = stripped[f'RMSNorm-{suffix}']
        assert count_ln == count_rms
        torch.testing.assert_close(state_ln, state_rms, rtol=0, atol=0)
        torch.testing.assert_close(y_ln, y_rms, rtol=0, atol=0)
        print('CHECK', suffix, count_ln, 'parameters, shared post-removal model, live time and A', flush=True)


def protocol():
    archive = base.read(ARCHIVE)
    assert archive == pairing.protocol()
    stamp = base.stamp(ARCHIVE)
    with INDEX.open(encoding='utf8') as f:
        rows = {(Path(row['path']).stem, row['arm']):row for row in csv.DictReader(f)
                if int(row['dim']) == DIM}
    refs = {}
    for name, dim, case, _, _, identity in cases():
        refs[name] = {}
        for control in MAKERS:
            if control == 'RMSNorm-static':
                arm = pairing.ARM
                path = ARCHIVE.parent / f'{name}-{arm}.json'
            else:
                arm = pairing.CONTROLS[control][2]
                path = Path(archive['references'][name][control]['path'])
            row = rows[path.stem, control]
            raw = base.read(path)
            sha = base.stamp(path)
            assert raw['arm'] == arm and raw['dim'] == dim and raw['identity'] == identity
            assert raw['c'] == archive['c'] and sha == row['sha256']
            if control == 'RMSNorm-static':
                assert raw['manifest_sha256'] == stamp
            else:
                assert sha == archive['references'][name][control]['sha256']
            prior.check_result(raw, case['permutation'])
            assert raw['final']['truth_ranks'] == [int(row['x1']), int(row['x2'])]
            refs[name][control] = dict(path=path.as_posix(), sha256=sha, arm=arm)
    assert len(refs) == 12 and len(rows) == 48
    print('CHECK 48 archived rankings in 12 matching folds', flush=True)
    return dict(source=base.stamp(Path(__file__)), archive=stamp, index=base.stamp(INDEX),
                arms=list(ARMS), parents=PARENTS, references=refs,
                **{k:archive[k] for k in ('gpu','torch','numpy','c','lr','rho','steps','dropout')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    verify()
    meta = protocol()
    if args.check:
        return
    if args.out is None:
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
        x = torch.as_tensor(case['x'][:,perm], device='cuda', dtype=torch.float32)
        y = torch.as_tensor(2*case['y']-1, device='cuda', dtype=torch.float32)[:,None]
        for arm in ARMS:
            path = args.out / f'{name}-{arm}.json'
            tags = dict(identity=identity, dim=dim, arm=arm, c=meta['c'], manifest_sha256=stamp)
            if path.exists():
                result = base.read(path)
                assert all(result[k] == v for k,v in tags.items())
                prior.check_result(result, perm)
                continue
            print('START', path.stem, flush=True)
            started = monotonic()
            model = make_model(arm).cuda()
            result = base.fit(model, x[train], y[train], x[dev], y[dev], perm, None)
            prior.check_result(result, perm)
            base.write_json(path, dict(**tags, seconds=monotonic()-started, **result))
            print('DONE', path.stem, result['warm']['truth_ranks'], '->',
                  result['final']['truth_ranks'], flush=True)
            del model


if __name__ == '__main__':
    main()
