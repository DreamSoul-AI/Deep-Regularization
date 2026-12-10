"""Verify saved Higgs test predictions, selector outputs and identical comparison splits."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
import torch

from neurips23_higgs import CONDITIONS, FLOW_REV, K, PARTS, REV, SEEDS


ROOT = Path(__file__).resolve().parents[2] / 'docs/ours-vs-lasso/neurips23-higgs'
METHODS = ('flow', 'univariate', 'all')
NAMES = {'random_feats': '独立高斯', 'secondorder_feats': '二阶乘积'}


def verify(path, reference, seeds=SEEDS):
    record = json.loads(path.read_text(encoding='utf-8'))
    npz = path.with_suffix('.npz')
    assert sha256(npz.read_bytes()).hexdigest() == record['sha256'], npz
    assert record['upstream'] == REV and record['validation_metric'] == 'auroc'
    assert record['split_seed'] == 0 and record['dataset'] == 'higgs_small'
    assert [r['seed'] for r in record['results']] == list(seeds)
    assert path.stem == f"{record['noise']}-{int(record['fraction'] * 100)}-{record['method']}"
    d = round(K / (1 - record['fraction']))
    assert d == record['n_inputs']
    with np.load(npz, allow_pickle=False) as a:
        assert [len(a[p]) for p in PARTS] == [63732, 14708, 19610]
        assert np.array_equal(np.sort(np.concatenate([a[p] for p in PARTS])), np.arange(98050))
        for name in (*PARTS, 'labels'):
            assert np.array_equal(a[name], reference.setdefault(name, a[name].copy())), name
        for name in ('x_sha256', 'y_sha256', 'mlp', 'hyp'):
            assert record[name] == reference.setdefault(name, record[name])
        key = (record['noise'], record['fraction'])
        assert reference.setdefault(key, record['train_input_sha256']) == record['train_input_sha256']
        assert np.array_equal(a['selected'], record['selected'])
        assert np.array_equal(a['scores'], record['scores'])
        if record['method'] in ('flow', 'univariate'):
            assert a['scores'].shape == (d,) and np.isfinite(a['scores']).all()
            assert np.array_equal(torch.topk(torch.as_tensor(a['scores']), K).indices.numpy(),
                                  a['selected'])
        else:
            assert np.array_equal(a['selected'], np.arange(d))
        if record['method'] == 'flow':
            assert record['flow_revision'] == FLOW_REV
            cfg = record['selector']
            assert [cfg[k] for k in ('x_steps', 'warmup_steps', 'admm_steps', 'batch_size')] == [
                1500, 3000, 6000, 256]
        assert len(a['selected']) == record['n_selected']
        assert int((a['selected'] < K).sum()) == record['original_kept']
        assert a['logits'].shape == (len(seeds), len(a['test'])) and np.isfinite(a['logits']).all()
        assert a['labels'].shape == (len(a['test']),) and set(a['labels']) == {0, 1}
        values = []
        for result, pred in zip(record['results'], a['logits']):
            accuracy = ((pred >= 0) == a['labels']).mean()
            auc = roc_auc_score(a['labels'], pred)
            np.testing.assert_allclose([accuracy, auc], [result['accuracy'], result['auroc']],
                                       rtol=0, atol=1e-12)
            values.append((100 * accuracy, auc))
    return np.asarray(values), record['original_kept']


def report():
    folder = ROOT / 'evidence'
    reference = {}
    clean, _ = verify(folder / 'clean-0-original.json', reference)
    print('Original MLP, accuracy (%) and AUROC:', clean.mean(0), 'sd:', clean.std(0, ddof=1))
    for noise, fraction in CONDITIONS:
        prefix = f'{noise}-{int(fraction * 100)}'
        cells = [verify(folder / f'{prefix}-{m}.json', reference) for m in METHODS]
        flow, univ, full = [cell[0] for cell in cells]
        print(prefix, 'original columns in top 28:', [cell[1] for cell in cells[:2]])
        for method, scores in zip(METHODS, (flow, univ, full)):
            print(method, scores.mean(0), 'sd:', scores.std(0, ddof=1))
        for name, control in [('all', full), ('univariate', univ)]:
            print('Flow minus', name, (flow - control).mean(0), 'wins:', (flow > control).sum(0))
        print('|', NAMES[noise], f'{fraction:.0%}', '|',
              ' | '.join(f'{a.mean(0)[0]:.2f}% / {a.mean(0)[1]:.4f}' for a in (flow, univ, full)),
              f'| {(flow-full).mean(0)[0]:+.2f} | {cells[0][1]} / {cells[1][1]} |')


if __name__ == '__main__':
    report()
