"""Hold Y warm-up fixed, compare ADMM-stage whole-feature dropout on H3-style models."""
import argparse
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import torch
import numpy as np

from .compare_flow_h3 import ARMS, H3Projection, read, write_json, generate_cases, digest
from .compare_grouped_flow import warmup, constant, core, flow_penalties, label_noise, score_model

MASK_SEED = 1901
SNAPSHOTS = (512, 1504, 3008, 4512, 6000)


def mask_offsets(steps, dim):
    keep = torch.rand(steps, dim, generator=torch.Generator().manual_seed(MASK_SEED)) > .5
    return keep.float() * 2 - 1


def verify():
    model = H3Projection(13, 'scalar')
    t = torch.rand(8, 1)
    label = torch.randn(8, 1)
    x = torch.randn(8, 13)
    offset = mask_offsets(5, 13)[0]
    assert (offset < 0).any() and (offset > 0).any()
    old = model.first_input(x, t, model.gate, label)
    gate = model.gate + offset * model.gate
    dropped = model.first_input(x, t, gate, label)
    torch.testing.assert_close(dropped[:, -5:], old[:, -5:])
    torch.testing.assert_close(dropped[:, :-5].reshape(8, 13, 4),
                               old[:, :-5].reshape(8, 13, 4) * (1 + offset[:, None]))
    model.predict_from_basis(x, label, t, gate=gate).square().mean().backward()
    assert not model.gate.grad[offset < 0].count_nonzero()
    assert model.gate.grad[offset > 0].norm() > 0
    assert model.y_projection.grad.norm() > 0 and model.gate.eq(1).all()
    print('Verified column dropout, Y/time bypass, gradient mask and unchanged ADMM variable')


def paired_fit(model, x, y, vx, vy, perm, steps, baseline):
    opt, xmse = warmup(model, x, y, vx, *steps[:2])
    times, noisy = label_noise(vy, seed=691, draws=4)
    weights, state = deepcopy(model.state_dict()), deepcopy(opt.state_dict())
    penalties = list(map(float, flow_penalties(model)))
    offsets = mask_offsets(steps[2], model.dimension).to(x)

    @torch.no_grad()
    def evaluate():
        err = torch.stack([(model(vx, yt, t)-vy).square().mean() for yt, t in zip(noisy, times)])
        return dict(validation_mse=err.mean().item(), **score_model(model, perm))

    start = evaluate()
    exact = (start == baseline['warmup'] and xmse == baseline['x_validation_mse'] and
             penalties == [pt['c'] for pt in baseline['candidates']])
    print('Exact warm-up replay:', exact, 'ranks', start['truth_ranks'], flush=True)

    def branch(offset):
        candidates = []
        for c in penalties:
            model.load_state_dict(weights)
            opt.load_state_dict(deepcopy(state))
            trace = []

            @torch.no_grad()
            def observe(step, z, *_):
                q = evaluate()
                trace.append(dict(step=step, truth_ranks=q['truth_ranks'], mse=q['validation_mse'],
                                  active_z=int(z.count_nonzero())))

            z, _ = core.fit_label_segment_cuda(
                model, x, y, opt, constant(opt), torch.Generator().manual_seed(77), steps[2],
                c=c, objective=core.clean_y_objective, raw_features=True,
                gate_noise=offset, relative_gate_noise=offset is not None,
                observe=observe, observed_steps=SNAPSHOTS)
            point = evaluate()
            assert trace[-1]['truth_ranks'] == point['truth_ranks']
            candidates.append(dict(c=c, active_z=int(z.count_nonzero()), trace=trace, **point))
            print('C', c, 'ranks', point['truth_ranks'], flush=True)
        return dict(candidates=candidates, selected=min(range(len(candidates)),
                    key=lambda i: candidates[i]['validation_mse']))

    # If a GPU replay drifts, regenerate the paired control from THIS state, leaving the archive untouched.
    control = None if exact else branch(None)
    return dict(warmup=start, x_validation_mse=xmse, reuse_control=exact, control=control, **branch(offsets))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--previous', type=Path)
    cli.add_argument('--out', type=Path)
    cli.add_argument('--check', action='store_true')
    args = cli.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    verify()
    if args.check:
        return
    if args.previous is None or args.out is None:
        cli.error('Provide --previous and --out')
    prev = read(args.previous / 'manifest.json')
    adaln = prev['previous']
    cfg = adaln['previous']['previous']['control']
    assert cfg['x_dimension'] == 1024 and cfg['steps'] == [1500, 3000, 6000]
    assert prev['arms'] == list(ARMS) and cfg['seeds'] == [7, 8, 9] and cfg['folds'] == [0, 1]
    assert torch.cuda.get_device_name() == cfg['gpu'] and str(torch.__version__) == cfg['torch']
    assert np.__version__ == cfg['numpy']
    sources = {**adaln['previous']['sources'], 'compare_flow_adaln.py': adaln['source_sha256'],
               'compare_flow_h3.py': prev['source_sha256']}
    for name, stamp in sources.items():
        assert sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() == stamp, name
    torch.cuda.set_per_process_memory_fraction(.25)
    offsets = mask_offsets(cfg['steps'][2], 1024)
    manifest = dict(previous=prev, source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                    mask_seed=MASK_SEED, dropout=.5, snapshots=list(SNAPSHOTS),
                    mask_sha256=sha256(offsets.numpy().tobytes()).hexdigest())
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
                perm = case['permutation']
                x = torch.as_tensor(case['x'][:, perm], device='cuda', dtype=torch.float32)
                y = torch.as_tensor(2 * case['y'] - 1, device='cuda', dtype=torch.float32)[:, None]
                for arm in ARMS:
                    key = f'{task}-seed{seed}-fold{fold}-{arm}'
                    src = args.previous / f'{key}.json'
                    base = read(src)
                    assert base['identity'] == identity and base['arm'] == arm
                    stamp = sha256(src.read_bytes()).hexdigest()
                    dest = args.out / src.name
                    if dest.exists():
                        saved = read(dest)
                        assert saved['identity'] == identity and saved['baseline_sha256'] == stamp
                        continue
                    print(key, flush=True)
                    result = paired_fit(H3Projection(1024, arm).cuda(), x[train], y[train],
                                        x[dev], y[dev], perm, cfg['steps'], base)
                    write_json(dest, dict(identity=identity, arm=arm, baseline_sha256=stamp, **result))
                    ref = base if result['reuse_control'] else result['control']
                    print('SELECTED', key, 'off', ref['candidates'][ref['selected']]['truth_ranks'],
                          'on', result['candidates'][result['selected']]['truth_ranks'], flush=True)


if __name__ == '__main__':
    main()
