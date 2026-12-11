"""Paired diagnostics at the original 50% Gaussian-noise benchmark split."""
import argparse
import csv
import json

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

import multiclass_neurips as mc
from multiclass_full import data_for
from multiclass_mlp_search import BASE, GRID, SEARCH, validation_fit, predict

OUT = mc.OUT.parent / 'p0'
TAG = 'random_feats-50'
CASE = ('random_feats', .5)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf8')


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load_case(ds, modules):
    old, x, y, info, norm, cols = data_for(ds, CASE, modules)
    history = mc.read(SEARCH/ds/TAG/'lock.json')
    config_id = history['winners']['flow']
    assert config_id == {'gesture': 1, 'eye': 2}[ds] and GRID[config_id][-1] == 1.
    return old, x, y, info, norm, cols, config_id


def evaluate(ds, arm, scores, case, modules):
    old, x, y, info, norm, original_cols, config_id = case
    k = old['k']
    cols = torch.topk(torch.as_tensor(scores), k).indices.cpu().numpy()
    features = mc.preprocess(modules[0], x, y, info, norm, cols)
    metrics, val_pred, weights = validation_fit(features, y, modules, old['classes'], config_id)
    test_pred = predict(weights, features['test'], modules, old['classes'], config_id)
    if arm in ('original', 'denoise'):
        with np.load(SEARCH/ds/TAG/'test.npz') as ref:
            assert np.array_equal(cols, original_cols) and np.array_equal(cols, ref['selected'])
            assert np.array_equal(test_pred, ref['flow'])
    prefix = OUT/f'{ds}-{arm}'
    mc.save(prefix.with_suffix('.npz'), scores=np.asarray(scores), selected=cols,
            test_pred=test_pred, val_pred=val_pred)
    result = dict(dataset=ds, arm=arm, train_hash=old['train'], evaluation_config=config_id,
                  C=BASE, selector_seed=0, downstream_seed=mc.SEED,
                  k=k, selected_original=int((cols<k).sum()), val_accuracy=metrics['val_acc'],
                  best_epoch=metrics['best_epoch'], test_accuracy=float(np.mean(test_pred==y['test'])),
                  test_correct=int((test_pred==y['test']).sum()), test_n=len(test_pred))
    write_json(prefix.with_suffix('.json'), result)
    print(ds, arm, result, flush=True)


def gesture(modules):
    case = load_case('gesture', modules)
    old, x, y, info, norm, _, _ = case
    train = mc.preprocess(modules[0], x, y, info, norm)['train']
    raw = {'train': x['train']}
    assert np.isfinite(raw['train']).all() and norm == 'quantile'
    dataset = modules[0]['TabularDataset'](raw, None, y, info, norm, 'indices', 0, None)
    arms = dict(original=train, standard=torch.as_tensor(StandardScaler().fit_transform(train.numpy())),
                no_jitter=torch.as_tensor(dataset.normalize(raw, noise=0)['train']).float())
    for arm, matrix in arms.items():
        if arm == 'original':
            with np.load(mc.OUT/'gesture'/f'{TAG}-selector.npz') as ref:
                scores = ref['scores']
        else:
            scores = mc.fit_multiclass(matrix, y['train'], seed=0, penalty=BASE,
                                       device='cuda', graph=True)['scores'].numpy()
        evaluate('gesture', arm, scores, case, modules)


def scale_audit(modules):
    rows = []
    for ds in mc.NAMES:
        for fraction in (.5,.75):
            x, y, info, k, norm, provenance = mc.load_split(ds,'random_feats',fraction,modules[0])
            archived = mc.read(mc.OUT/ds/f'random_feats-{round(100*fraction)}.json')
            assert archived['train'] == provenance['train'] and archived['normalization'] == norm
            data = mc.preprocess(modules[0], x, y, info, norm)['train'].numpy()
            del x
            sd = np.std(data, axis=0, dtype=np.float64)
            rows.append(dict(dataset=ds, fraction=fraction, normalization=norm,
                             rows=data.shape[0], k=k, original_constant=int((sd[:k]==0).sum()),
                             original_sd_min=float(sd[:k].min()), original_sd_median=float(np.median(sd[:k])),
                             original_sd_max=float(sd[:k].max()), noise_sd_median=float(np.median(sd[k:])),
                             median_ratio=float(np.median(sd[k:])/np.median(sd[:k]))))
            del data
            print('scale', ds, fraction, rows[-1]['median_ratio'], flush=True)
    write_csv(OUT/'scales.csv', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('experiment', choices=['gesture','scales'])
    args = parser.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    modules = mc.upstream(mc.REPO, mc.DATA)
    if args.experiment == 'gesture':
        gesture(modules)
    else:
        scale_audit(modules)
