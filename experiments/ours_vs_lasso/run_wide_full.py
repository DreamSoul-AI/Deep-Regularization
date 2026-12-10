"""Run the wide dataset with host-backed read-only caches and stage snapshots."""
from pathlib import Path
import sys
import argparse
from unittest.mock import patch

import torch
import numpy as np

sys.path.insert(0, str(Path.cwd() / 'experiments' / 'ours_vs_lasso'))
import real_benchmark as bench

cache = Path('.tmp/neurips23-cache').resolve()
snapshots = Path('.tmp/binary-main/dorothea-full-seed0')
snapshots.mkdir(exist_ok=True, parents=True)
api = bench.load_flow(cache)
flow = api.flow
original_x = flow.pretrain_x
original_segment = flow.fit_y_segment
after_x = snapshots / 'after-x.pt'
after_y = snapshots / 'after-warmup.pt'


class HostCache:
    def __init__(self, tensor):
        assert not tensor.requires_grad and tensor.is_contiguous()
        self.device = tensor.device
        self.values = tensor.cpu()
        # Drop the original GPU storage after copying the read-only tensor.
        tensor.set_()

    def index_select(self, dim, ids):
        return self.values.index_select(dim, ids.cpu()).to(self.device)

    def __getitem__(self, key):
        return self.values[key].to(self.device)


def save_checkpoint(path, state):
    tmp = path.with_suffix('.partial')
    torch.save(state, tmp)
    tmp.replace(path)
    print('Saved', path.name, flush=True)


def pretrain(model, x):
    if after_y.exists():
        return
    if after_x.exists():
        model.load_state_dict(torch.load(after_x, map_location='cpu', weights_only=True, mmap=True))
        print('Restored X stage', flush=True)
        return
    original_x(model, x)
    save_checkpoint(after_x, model.state_dict())


def make_runner(use_checkpoints):
    host_spatial = None
    def segment(model, spatial, y, optimizer, rng, steps, *, masks=None, penalty=None):
        nonlocal host_spatial
        if host_spatial is None:
            host_spatial = HostCache(spatial)
        host_masks = HostCache(masks) if masks is not None else None
        torch.cuda.empty_cache()
        if use_checkpoints and masks is not None and after_y.exists():
            state = torch.load(after_y, map_location='cpu', weights_only=True, mmap=True)
            model.load_state_dict(state['model'])
            state['optimizer']['param_groups'][0]['lr'] = optimizer.param_groups[0]['lr']
            optimizer.load_state_dict(state['optimizer'])
            rng.set_state(state['rng'])
            print('Restored warmup stage', flush=True)
            return
        result = original_segment(model, host_spatial, y, optimizer, rng, steps,
                                  masks=host_masks, penalty=penalty)
        if use_checkpoints and masks is not None:
            save_checkpoint(after_y, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                          rng=rng.get_state()))
        return result
    return segment


def verify_cache():
    x = np.random.default_rng(42).normal(size=(34, 71)).astype('float32')
    y = np.arange(len(x)) % 2
    with patch.multiple(flow, BATCH=16, X_STEPS=3, WARMUP_STEPS=5, ADMM_STEPS=34):
        original = api.fit_current(x, y, device='cuda')
        with patch.object(flow, 'fit_y_segment', make_runner(False)):
            host = api.fit_current(x, y, device='cuda')
        for key in ('scores', 'gate', 'z', 'dual', 'column_norm'):
            assert torch.equal(original[key], host[key]), key
        for key, value in original['model'].items():
            assert torch.equal(value, host['model'][key]), key
    print('Cache validation passed: weights, gate, Z, dual and scores match bitwise.', flush=True)


if __name__ == '__main__':
    guard = argparse.ArgumentParser(add_help=False)
    for field in ['dataset', 'method', 'profile', 'batch', 'cache', 'device']:
        guard.add_argument('--' + field)
    args, _ = guard.parse_known_args()
    if ((args.dataset, args.method, args.profile, args.batch) != ('dorothea', 'flow', 'full', '16')
            or args.device not in (None, 'cuda') or not args.cache or Path(args.cache).resolve() != cache):
        guard.error('Stage snapshots require full DOROTHEA, Flow, batch 16, CUDA and .tmp/neurips23-cache.')
    torch.set_num_threads(2)
    verify_cache()
    with patch.object(flow, 'pretrain_x', pretrain), patch.object(flow, 'fit_y_segment', make_runner(True)):
        bench.main()
