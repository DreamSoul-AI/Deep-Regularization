"""Freeze existing Fold identities for a categorical-Y comparison; no fitting."""

import argparse
import hashlib
import json
from pathlib import Path

# Torch loads the native runtime required by this project's Conda-based venv.
import torch
import numpy as np


def fingerprint(values):
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(repr((array.shape, array.dtype.str)).encode('ascii'))
    digest.update(array.tobytes())
    return digest.hexdigest()


def prepare(cases):
    files = sorted(cases.glob('*.npz'))
    if not files:
        raise ValueError("No saved Fold files found")
    records = []
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            required = {'x', 'y', 'train', 'test', 'permutation', 'support'}
            if not required.issubset(data.files):
                raise ValueError(f"Missing saved Fold fields: {path}")
            x, y, train, test, permutation = (data[k] for k in ('x', 'y', 'train', 'test', 'permutation'))
            if x.ndim != 2 or y.shape != (len(x),) or not np.isfinite(x).all():
                raise ValueError(f"Invalid feature matrix: {path}")
            if np.intersect1d(train, test).size or not np.array_equal(np.sort(permutation), np.arange(x.shape[1])):
                raise ValueError(f"Invalid split or column permutation: {path}")
            # This is the existing 128-row inner split, separate from outer test.
            order = np.random.default_rng(15).permutation(train)
            fitting, validation = order[128:], order[:128]
            if not len(fitting):
                raise ValueError(f"Too few training rows for the existing inner split: {path}")
            records.append(dict(
                path=path.as_posix(), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                name=path.stem, dimension=x.shape[1], k=len(data['support']),
                rows=dict(fit=len(fitting), inner_validation=len(validation), outer_test=len(test)),
                identity={key: fingerprint(data[key]) for key in ('x', 'y', 'train', 'test', 'permutation')},
                fitting_sha256=fingerprint(fitting), validation_sha256=fingerprint(validation),
                input_range=[float(x.min()), float(x.max())],
            ))
    return dict(
        state='prepared_only', arms=['direct_ce', 'gaussian_endpoint_mse', 'discrete_posterior_ce'],
        model_seed=0, x_pretraining=1500, y_warmup=3000, admm_steps=6000,
        warmup_feature_dropout=.5, batch_size=256, supervised_lr=.001,
        rho=.03, proximal_interval=32, score='abs(gate) * column_Frobenius_norm',
        time_distribution='uniform [0,1)', discrete_source='uniform class; independent stream',
        discrete_time_weight='one', source_root=cases.as_posix(), cells=records,
        pending=['GPU execution', 'objective-specific Auto C calibration', 'full training runner'],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    manifest = prepare(args.cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        old = json.loads(args.output.read_text(encoding='utf-8'))
        if old != manifest:
            raise ValueError('Prepared identity differs; use a new output path')
    args.output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(folds=len(manifest['cells']), arms=manifest['arms'], state=manifest['state'])))


if __name__ == '__main__':
    main()
