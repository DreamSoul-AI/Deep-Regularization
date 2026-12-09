"""Small deterministic checks for the extended selector. No benchmark labels are used."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from real_benchmark import load_flow
from multiclass_flow import fit_multiclass, simplex, SOURCE


def run():
    ref = load_flow(Path('.tmp/neurips23-cache').resolve())
    assert SOURCE.read_text(encoding='utf8') == Path(ref.flow.__file__).read_text(encoding='utf8')
    for k in [2, 6, 10, 26, 1000]:
        h = simplex(k).double()
        torch.testing.assert_close(h @ h.T, k * torch.eye(k, dtype=h.dtype) - 1, atol=2e-5, rtol=2e-6)
    assert simplex(2).tolist() == [[-1.], [1.]]
    x = np.random.default_rng(17).normal(size=(52,9)).astype('float32')
    cfg = dict(batch=13, steps=(11, 15, 137))
    for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
        with patch.multiple(ref.flow, BATCH=13, X_STEPS=11, WARMUP_STEPS=15, ADMM_STEPS=137):
            y = np.arange(len(x)) % 2
            old = ref.fit_current(x, y, device=device)
            new = fit_multiclass(x, y, device=device, **cfg)
            for key in ['scores','gate','column_norm','z','dual']:
                torch.testing.assert_close(old[key], new[key], rtol=0, atol=0)
        for k in (6, 26):
            a = fit_multiclass(x, np.arange(len(x)) % k, device=device, **cfg)
            assert a['scores'].shape==(9,) and a['scores'].std()>0
            assert len(a['config']['classes'])==k
            if device=='cuda':
                b = fit_multiclass(x, np.arange(len(x)) % k, device=device, graph=True, **cfg)
                for key in ['scores','gate','column_norm','z','dual']:
                    torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
        print(device, 'binary bitwise equivalence, 6/26 classes passed', flush=True)
    for invalid in [np.ones(len(x)), np.arange(51), np.arange(52)+.1, np.full(52,np.nan)]:
        try:
            fit_multiclass(x, invalid, device='cpu', **cfg)
        except ValueError:
            continue
        raise AssertionError('Invalid labels accepted')


if __name__=='__main__':
    torch.set_num_threads(1)
    run()
