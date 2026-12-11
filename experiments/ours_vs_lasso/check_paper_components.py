"""Recompute component contrasts from saved column scores and held-out predictions."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest


BASE = Path('docs/ours-vs-lasso')
OUT = BASE / 'paper/components'
ARMS = ('full', 'no_pretraining', 'fixed_gate')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def synthetic():
    archive = {r['fold']: r for r in read(BASE/'binary-main/folds.json')
               if (r['method'], r['task'], r['d']) == ('chosen', 'xor', 512)}
    assert sorted(archive) == list(range(6))
    hits = {}
    for fold, ref in sorted(archive.items()):
        folder = OUT/'xor512'/str(fold)
        for evidence, scores, prefix, arms in [
            ('result.json', 'scores.npz', 'primary_', (*ARMS, 'no_pretraining_terminal')),
            ('terminal-gates.json', 'terminal-gates.npz', 'terminal_no_admm_', ('full', 'fixed_gate')),
        ]:
            obj = read(folder/evidence)
            assert (obj['fold'],obj['case'],obj['support']) == (fold,ref['case'],ref['support'])
            assert obj['archived_full_terminal'] == {'top':ref['top'], 'hits':ref['hits']}
            with np.load(folder/scores) as recorded:
                assert set(recorded.files) == set(arms)
                for arm in arms:
                    values = recorded[arm]
                    descending = np.argsort(-values, kind='stable')
                    assert values.shape == (512,) and np.isfinite(values).all()
                    assert values[descending[1]] > values[descending[2]]
                    top = descending[:2].tolist()
                    hit = len(set(top).intersection(ref['support']))
                    assert obj['readouts'][arm] == {'top':top, 'hits':hit}
                    hits.setdefault(prefix+arm, []).append(hit)
        hits.setdefault('archived_full_terminal', []).append(ref['hits'])
    return {label:dict(hits=counts, recall=sum(counts)/12, exact=counts.count(2), folds=6)
            for label,counts in hits.items()}


def multiclass(ds):
    with np.load(BASE/'multiclass/neurips23'/ds/'split.npz') as f:
        y = f['labels'][f['test']]
    refdir = BASE/'multiclass/p0/oracle'/ds/'seed-0'
    ref = read(refdir/'selection.json')
    with np.load(refdir/'predictions.npz') as f:
        full_test = f['flow']
    with np.load(refdir.parent/'oracle-predictions.npz') as f:
        oracle_test = f['test']
    ref_correct = full_test == y
    reported = read(OUT/ds/'results.json')
    assert len(reported) == 6
    rows = []
    for arm in ARMS:
        folder = OUT/ds/arm
        lock = read(folder/'selection.json')
        assert (lock['k'], lock['train_hash'], lock['mlp_config']) == (
            ref['k'], ref['train_hash'], ref['mlp_config'])
        with np.load(folder/'trace.npz') as trace, np.load(folder/'predictions.npz') as predictions:
            np.testing.assert_array_equal(trace['step'], np.arange(0,3001,250))
            scores = abs(trace['gate'])*trace['column_norm']
            np.testing.assert_array_equal(scores, trace['scores'])
            if arm == 'fixed_gate':
                assert (trace['gate'] == 1).all()
            for mode, idx in [('validation', int(np.argmin(trace['val_loss']))),
                              ('matched_step', ref['best_step']//250)]:
                selection = lock['readouts'][mode]
                top = np.argsort(-scores[idx],kind='stable')
                k = lock['k']
                assert scores[idx,top[k-1]] > scores[idx,top[k]]
                assert selection['columns'] == sorted(top[:k].tolist())
                assert selection['step'] == trace['step'][idx]
                assert selection['loss'] == float(trace['val_loss'][idx])
                pred = predictions[mode]
                if selection['columns'] == list(range(k)):
                    np.testing.assert_array_equal(pred, oracle_test)
                if mode == 'matched_step' and selection['columns'] == lock['readouts']['validation']['columns']:
                    np.testing.assert_array_equal(pred, predictions['validation'])
                if arm == 'full':
                    np.testing.assert_array_equal(pred, full_test)
                    assert selection['columns'] == ref['columns']
                correct = pred == y
                a = int(np.sum(ref_correct & ~correct))
                b = int(np.sum(~ref_correct & correct))
                raw = next(row for row in reported if row['arm']==arm and row['readout']==mode)
                assert raw['n_noise']==sum(c>=k for c in selection['columns'])
                assert raw['correct']==int(correct.sum()) and raw['n']==len(y)
                assert raw['accuracy']==float(correct.mean()) and raw['step']==selection['step']
                rows.append(dict(**raw, full_only_correct=a, arm_only_correct=b,
                                 paired_p=binomtest(a,a+b).pvalue if a+b else 1.0))
    return rows


if __name__ == '__main__':
    result = dict(xor512=synthetic(), eye=multiclass('eye'), gesture=multiclass('gesture'))
    (OUT/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf8')
    for name, values in result['xor512'].items():
        print(name, values)
    for dataset in ['eye','gesture']:
        for row in result[dataset]:
            if row['readout']=='validation':
                print(dataset, row['arm'], row['correct'], row['n'], row['n_noise'], row['paired_p'])
