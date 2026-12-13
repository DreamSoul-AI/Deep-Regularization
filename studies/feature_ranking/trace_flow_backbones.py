"""Replay only previously selected C paths and log comparable clean-Y losses."""
import argparse
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import torch
import numpy as np

from .compare_flow_adaln import NormalizedProjection
from .compare_flow_h3_dropout import H3Projection, read, write_json, generate_cases, digest, mask_offsets
from .compare_grouped_flow import pretrain_x, core, constant, BASE_LR, label_noise, score_model, flow_penalties

WARM = (0, 32, 64, 128, 256, 512, 768, 1024, 1280, 1504, 1792, 2048, 2304, 2560, 2816, 3000)
POST = (*range(32, 129, 32), 256, 512, 768, 1024, 1280, 1504, *range(1792, 6000, 256), 3008, 4512, 6000)


def stamp(path):
    return sha256(path.read_bytes()).hexdigest()


def replay(model, data, perm, sources):
    x, y, vx, vy = data
    xmse = pretrain_x(model, x, vx, 1500)
    opt = core.cuda_optimizer(model.parameters(), learning_rate=BASE_LR)
    train_noise, dev_noise = label_noise(y, 690, 4), label_noise(vy, 691, 4)

    def mse(rows, labels, noise):
        times, noisy = noise
        return torch.stack([(model(rows, yt, t) - labels).square().mean()
                            for yt, t in zip(noisy, times)]).mean().item()

    def segment(steps, rng, c, mask, checkpoints):
        points = []

        @torch.no_grad()
        def observe(step, z, *_):
            # These models use explicit gate masks only in the optimizer step.
            model.eval()
            ranks = score_model(model, perm)['truth_ranks']
            points.append(dict(step=step, train=mse(x, y, train_noise), dev=mse(vx, vy, dev_noise),
                               x1=ranks[0], x2=ranks[1], active_z=int(z.count_nonzero()) if c else None))
            model.train()

        core.fit_label_segment_cuda(
            model, x, y, opt, constant(opt), torch.Generator().manual_seed(rng), steps,
            c=c, objective=core.clean_y_objective, raw_features=True,
            gate_noise=mask, relative_gate_noise=mask is not None,
            observe=observe, observed_steps=checkpoints)
        assert [p['step'] for p in points] == sorted(checkpoints)
        return points

    keep = torch.rand((3000, 1024), generator=torch.Generator().manual_seed(19)) > .5
    warm = segment(3000, 17, 0, keep.to(x) * 2 - 1, WARM)
    weights, state = deepcopy(model.state_dict()), deepcopy(opt.state_dict())
    grid = list(map(float, flow_penalties(model)))
    result = {}
    for key, archive in sources.items():
        model.load_state_dict(weights)
        opt.load_state_dict(deepcopy(state))
        assert xmse == archive['x_validation_mse']
        assert score_model(model, perm)['scores'] == archive['warmup']['scores']
        assert warm[-1]['dev'] == archive['warmup']['validation_mse']
        assert grid == [v['c'] for v in archive['candidates']]
        k = min(range(3), key=lambda i: archive['candidates'][i]['validation_mse'])
        assert k == archive['selected']
        target = archive['candidates'][k]
        mask = mask_offsets(6000, 1024).to(x) if key == 'scalar50' else None
        points = segment(6000, 77, grid[k], mask, POST)
        assert score_model(model, perm)['scores'] == target['scores'], key
        assert points[-1]['dev'] == target['validation_mse'], key
        assert points[-1]['active_z'] == target['active_z']
        if key == 'scalar50':
            for s in target['trace']:
                point = next(v for v in points if v['step'] == s['step'])
                assert point['dev'] == s['mse'] and [point['x1'], point['x2']] == s['truth_ranks']
        result[key] = dict(c=grid[k], warm=warm, post=points, stage=k+1)
        print('VERIFIED', key, points[-1], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('joint', 'scalar', 'scalar50', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.25)
    m = read(args.scalar50/'manifest.json')
    h3 = m['previous']
    assert h3 == read(args.scalar/'manifest.json')
    ln = h3['previous']
    assert ln == read(args.joint/'manifest.json')
    cfg = ln['previous']['previous']['control']
    assert cfg['steps'] == [1500, 3000, 6000] and cfg['x_dimension'] == 1024
    assert cfg['gpu'] == torch.cuda.get_device_name() and str(torch.__version__) == cfg['torch']
    assert cfg['numpy'] == np.__version__
    files = {**ln['previous']['sources'], 'compare_flow_adaln.py': ln['source_sha256'],
             'compare_flow_h3.py': h3['source_sha256'], 'compare_flow_h3_dropout.py': m['source_sha256']}
    for name, expected in files.items():
        assert stamp(Path(__file__).with_name(name)) == expected
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in (8, 7, 9):
        for task in ('ring', 'xor'):
            for fold, case in enumerate(generate_cases(seed, task, 1024)):
                if fold not in (0, 1):
                    continue
                order = np.random.default_rng(15).permutation(case['train'])
                train, dev = order[128:], order[:128]
                assert len(train) == 705
                perm = case['permutation']
                identity = dict(task=task, seed=seed, fold=fold, data_sha256=digest(case),
                                split_sha256=digest(dict(train=train, dev=dev)))
                x = torch.as_tensor(case['x'][:, perm], device='cuda', dtype=torch.float32)
                y = torch.as_tensor(2 * case['y'] - 1, device='cuda', dtype=torch.float32)[:, None]
                base = f'{task}-seed{seed}-fold{fold}'
                for arm in ('joint', 'scalar'):
                    names = ['joint'] if arm == 'joint' else ['scalar', 'scalar50']
                    paths = {key: getattr(args, key)/f'{base}-{arm}.json' for key in names}
                    hashes = {key: stamp(p) for key, p in paths.items()}
                    hashes['driver'] = stamp(Path(__file__))
                    dest = args.out/f'{base}-{arm}.json'
                    if dest.exists():
                        saved = read(dest)
                        assert saved['hashes'] == hashes and saved['identity'] == identity
                        continue
                    refs = {key: read(p) for key, p in paths.items()}
                    assert all(a['arm'] == arm and a['identity'] == identity for a in refs.values())
                    print(base, arm, flush=True)
                    model = (NormalizedProjection(1024, arm) if arm == 'joint' else H3Projection(1024, arm))
                    paths = replay(model.cuda(), (x[train], y[train], x[dev], y[dev]), perm, refs)
                    write_json(dest, dict(identity=identity, hashes=hashes, paths=paths))


if __name__ == '__main__':
    main()
