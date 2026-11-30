"""Verify saved warm-up artifacts without another fit or model forward pass."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.ours_vs_lasso.effective_gate_warmup import ROOT, score_metrics, sha, write_json


def verify(directory):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    summary = json.loads((directory / 'summary.json').read_text(encoding='utf-8'))
    rows = [json.loads(line) for line in (directory / 'results.jsonl').read_text(encoding='utf-8').splitlines()]
    assert summary['status'] == 'complete' and len(rows) == summary['completed_fits'] == 12
    assert {(r['fold'], r['arm']) for r in rows} == {(f, a) for f in range(6) for a in manifest['arms']}
    assert manifest['config']['epochs'] == 240
    assert manifest['arms'] == {'admm240': 0, 'warm120_admm120': 120}
    assert all(sha(ROOT / name) == digest for name, digest in manifest['sources'].items())
    initials, checked, total_updates = {}, [], 0
    for row in rows:
        fold, arm = row['fold'], row['arm']
        case = manifest['cases'][fold]
        case_path = directory / 'cases' / f'xor-fold{fold}.npz'
        assert sha(case_path) == case['sha256'] == row['data_sha256']
        assert row['support'] == case['support']
        with np.load(case_path, allow_pickle=False) as data:
            x = data['x'][data['train']][:, data['permutation']]
            assert not set(data['train']) & set(data['test'])
            assert data['support'].tolist() == case['support']
        path = directory / row['checkpoint']
        assert sha(path) == row['checkpoint_sha256']
        payload = torch.load(path, map_location='cpu', weights_only=True)
        final, middle = payload['final'], payload['stages'][120]
        assert final['warmup_epochs'] == manifest['arms'][arm]
        assert final['config'] == manifest['config'] and final['seed'] == 0
        assert torch.equal(final['mean'], torch.tensor(x.mean(0)))
        assert torch.equal(final['std'], torch.tensor(x.std(0) + 1e-8))
        for state, reported in ((final, row['metrics']), (middle, row['epoch120'])):
            weights = state['model']
            score = (weights['gate'] * torch.cat([weights['linear.weight'], weights['square_weight']], dim=0).norm(dim=0)).abs()
            assert all(torch.isfinite(v).all() for v in weights.values())
            assert torch.equal(score, state['scores'])
            assert score_metrics(score, case['support']) == reported
        assert final['scores'].tolist() == row['scores']
        assert len(final['trace']) == final['completed_epochs'] == 240
        assert len(middle['trace']) == middle['completed_epochs'] == 120
        warmup = manifest['arms'][arm]
        assert all(r['phase'] == 'bce_only' and 'prox' not in r for r in final['trace'][:warmup])
        assert all(r['phase'] == 'admm' and r['prox']['certified'] for r in final['trace'][warmup:])
        if warmup:
            assert middle['z'] is None and middle['dual'] is None
        steps_per_epoch = (len(x) + manifest['config']['batch_size'] - 1) // manifest['config']['batch_size']
        assert final['transition'] == dict(epoch=warmup, initial_primal=0., initial_dual=0.,
                                           optimizer_steps=[warmup * steps_per_epoch] if warmup else [])
        assert {int(s['step']) for s in final['optimizer']['state'].values()} == {240 * steps_per_epoch}
        assert torch.isfinite(final['z']).all() and torch.isfinite(final['dual']).all()
        weights = final['model']
        g = weights['gate'] * torch.cat([weights['linear.weight'], weights['square_weight']], dim=0).norm(dim=0)
        assert float((g - final['z']).norm()) == final['trace'][-1]['primal']
        assert row['admm_updates'] == row['certified_updates'] == 240 - warmup
        if fold in initials:
            assert all(torch.equal(value, initials[fold][key]) for key, value in final['initial'].items())
        else:
            initials[fold] = final['initial']
        total_updates += 240 * steps_per_epoch
        checked.append(dict(fold=fold, arm=arm, checkpoint_sha256=sha(path),
                            epoch120=row['epoch120'], final=row['metrics'], certified_updates=row['certified_updates']))
    means = {a: sum(r['metrics']['recall'] for r in rows if r['arm'] == a) / 6 for a in manifest['arms']}
    assert means == summary['mean_recall']
    assert {a: sum(r['epoch120']['recall'] for r in rows if r['arm'] == a) / 6 for a in manifest['arms']} == summary['epoch120_recall']
    return dict(status='passed', fits=12, neural_updates=total_updates,
                certified_prox_updates=sum(r['certified_updates'] for r in rows),
                mean_recall=means, checks=checked, manifest_sha256=sha(directory / 'manifest.json'),
                results_sha256=sha(directory / 'results.jsonl'),
                verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                historical_data_identity=manifest['historical_pairing'],
                scope='Reloaded checkpoints and recomputed saved-state rankings; no training or inference. Existing prox certificates checked, not a global ADMM convergence certificate.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.directory)
    write_json(args.output, result)
    print(json.dumps({k: result[k] for k in ['status', 'fits', 'neural_updates', 'certified_prox_updates', 'mean_recall']}))
