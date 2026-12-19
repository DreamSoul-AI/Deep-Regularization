"""512-column replication of the three selected-path protocols, with fresh Auto C grids."""
import argparse
from copy import deepcopy
from pathlib import Path

import torch
import numpy as np

from .trace_flow_backbones import WARM, POST, stamp
from .compare_flow_adaln import NormalizedProjection
from .compare_flow_h3_dropout import H3Projection, read, write_json, generate_cases, digest, mask_offsets
from .compare_grouped_flow import pretrain_x, core, constant, BASE_LR, label_noise, score_model, flow_penalties

DIM = 512


def paired_cases(seed, task):
    # The generator extends the same 512 data columns with independent noise.
    # Finish each generator separately: both draw permutations from global NumPy state.
    small = list(generate_cases(seed, task, DIM))[:2]
    large = list(generate_cases(seed, task, 1024))[:2]
    for fold, (case, big) in enumerate(zip(small, large)):
        assert np.array_equal(case['x'], big['x'][:, :DIM])
        assert all(np.array_equal(case[k], big[k]) for k in ('y', 'train', 'test'))
        order = np.random.default_rng(15).permutation(case['train'])
        train, dev = order[128:], order[:128]
        assert len(train) == 705 and len(dev) == 128
        identity = dict(task=task, seed=seed, fold=fold, data_sha256=digest(case),
                        split_sha256=digest(dict(train=train, dev=dev)), big_sha256=digest(big))
        yield case, train, dev, identity


def run(model, data, perm, names):
    x, y, vx, vy = data
    assert model.endpoint[0].in_features == (DIM + 1) * 4
    xmse = pretrain_x(model, x, vx, 1500)
    opt = core.cuda_optimizer(model.parameters(), learning_rate=BASE_LR)
    training, validation = label_noise(y, 690, 4), label_noise(vy, 691, 4)
    truth = np.argsort(perm)[:2]

    def mse(rows, labels, draws):
        times, noisy = draws
        return torch.stack([(model(rows, yt, t)-labels).square().mean()
                            for yt,t in zip(noisy, times)]).mean().item()

    def segment(steps, rng, c, mask, checkpoints):
        points = []

        @torch.no_grad()
        def observe(step, z, *_):
            model.eval()
            result = score_model(model, perm)
            scores = np.asarray(result['scores'])
            assert scores.shape == (DIM,) and np.isfinite(scores).all()
            ranks = result['truth_ranks']
            points.append(dict(step=step, train=mse(x,y,training), dev=mse(vx,vy,validation),
                               x1=ranks[0], x2=ranks[1], active_z=int(z.count_nonzero()) if c else None,
                               weak_score=float(min(scores[truth])), rival=float(max(scores[perm>=2]))))
            model.train()

        core.fit_label_segment_cuda(
            model, x, y, opt, constant(opt), torch.Generator().manual_seed(rng), steps,
            c=c, objective=core.clean_y_objective, raw_features=True,
            gate_noise=mask, relative_gate_noise=mask is not None,
            observe=observe, observed_steps=checkpoints)
        assert [p['step'] for p in points] == sorted(checkpoints)
        return dict(c=c, points=points, **score_model(model, perm))

    keep = torch.rand((3000, DIM), generator=torch.Generator().manual_seed(19)) > .5
    warm = segment(3000, 17, 0, keep.to(x)*2-1, WARM)
    weights, state = deepcopy(model.state_dict()), deepcopy(opt.state_dict())
    grid = list(map(float, flow_penalties(model)))
    assert len(grid) == 3 and 0 < grid[0] < grid[1] < grid[2]
    masks = mask_offsets(6000, DIM).to(x)
    arms = {}
    for name in names:
        candidates = []
        for c in grid:
            model.load_state_dict(weights)
            opt.load_state_dict(deepcopy(state))
            assert score_model(model, perm)['scores'] == warm['scores']
            candidate = segment(6000, 77, c, masks if name == 'scalar50' else None, POST)
            candidates.append(candidate)
        k = min(range(3), key=lambda i:candidates[i]['points'][-1]['dev'])
        arms[name] = dict(candidates=candidates, selected=k)
        print('SELECTED', name, warm['truth_ranks'], '->', candidates[k]['truth_ranks'],
              'C', k+1, 'MSE', candidates[k]['points'][-1]['dev'], flush=True)
    return dict(x_validation_mse=xmse, warm=warm, arms=arms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.25)
    ref = read(args.previous/'manifest.json')
    h3 = ref['previous']
    ln = h3['previous']
    cfg = ln['previous']['previous']['control']
    assert cfg['gpu'] == torch.cuda.get_device_name() and str(torch.__version__) == cfg['torch']
    assert cfg['numpy'] == np.__version__ and cfg['steps'] == [1500, 3000, 6000]
    assert cfg['seeds'] == [7,8,9] and cfg['folds'] == [0,1] and cfg['x_dimension'] == 1024
    sources = {**ln['previous']['sources'], 'compare_flow_adaln.py':ln['source_sha256'],
               'compare_flow_h3.py':h3['source_sha256'], 'compare_flow_h3_dropout.py':ref['source_sha256']}
    for name, expected in sources.items():
        assert stamp(Path(__file__).with_name(name)) == expected, name
    for path in (Path(__file__), Path(__file__).with_name('trace_flow_backbones.py'),
                 Path('src/deep_regularization/feature_selection_data.py')):
        sources[path.name] = stamp(path)
    manifest = dict(dimension=DIM, input_width=(DIM+1)*4, sources=sources,
                    previous=stamp(args.previous/'manifest.json'), warm=list(WARM), post=sorted(POST),
                    gpu=cfg['gpu'], torch=cfg['torch'], numpy=cfg['numpy'], steps=cfg['steps'],
                    seeds=cfg['seeds'], folds=cfg['folds'], lr=BASE_LR, rho=core.RHO)
    args.out.mkdir(parents=True,exist_ok=True)
    mpath = args.out/'manifest.json'
    if mpath.exists():
        assert read(mpath) == manifest
    else:
        write_json(mpath,manifest)
    for seed in (8,7,9):
        for task in ('ring','xor'):
            for case, train, dev, identity in paired_cases(seed,task):
                base = f"{task}-seed{seed}-fold{identity['fold']}"
                original = read(args.previous/f'{base}-scalar.json')['identity']
                assert original['data_sha256'] == identity['big_sha256']
                assert original['split_sha256'] == identity['split_sha256']
                perm = case['permutation']
                x = torch.as_tensor(case['x'][:,perm], device='cuda', dtype=torch.float32)
                y = torch.as_tensor(2*case['y']-1, device='cuda', dtype=torch.float32)[:,None]
                for names in [('joint',),('scalar','scalar50')]:
                    path = args.out/f'{base}-{names[0]}.json'
                    if path.exists():
                        saved = read(path)
                        assert saved['identity'] == identity and list(saved['arms']) == list(names)
                        continue
                    print(base, names, flush=True)
                    model = NormalizedProjection(DIM,'joint') if names[0]=='joint' else H3Projection(DIM,'scalar')
                    result = run(model.cuda(), (x[train],y[train],x[dev],y[dev]), perm, names)
                    write_json(path,dict(identity=identity, **result))


if __name__ == '__main__':
    main()
