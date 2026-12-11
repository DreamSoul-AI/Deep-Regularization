"""Evaluate all noisy columns using the seven MLP configurations locked for Table 3A."""
from pathlib import Path

import numpy as np
import torch

from multiclass_full import ORDER, data_for
from multiclass_p0 import CASE, SEARCH, TAG, mc, predict, validation_fit, write_csv

OUT = Path('docs/ours-vs-lasso/paper/all-columns')


def main():
    torch.set_num_threads(1)
    modules = mc.upstream(mc.REPO, mc.DATA)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds in ORDER:
        folder = SEARCH / ds / TAG
        lock = mc.read(folder/'lock.json')['winners']
        old, x, y, info, norm, _ = data_for(ds, CASE, modules)
        idx = lock['flow']
        if lock['full'] == idx:
            with np.load(folder/'test.npz') as saved:
                pred = saved['full']
            source = 'archived'
        else:
            features = mc.preprocess(modules[0], x, y, info, norm, np.arange(old['d']))
            metrics, val, weights = validation_fit(features, y, modules, old['classes'], idx)
            with np.load(folder/f'full-{idx}.npz') as saved:
                np.testing.assert_array_equal(val, saved['val_pred'])
            assert metrics['val_acc'] == mc.read(folder/'trials.json')['trials']['full'][idx]['val_acc']
            pred = predict(weights, features['test'], modules, old['classes'], idx)
            del features, weights
            source = 'matched refit'
        assert pred.shape == y['test'].shape
        mc.save(OUT/(ds+'.npz'), predictions=pred)
        rows.append(dict(dataset=ds, config=idx, seed=old['mlp_seed'], k=old['k'], d=old['d'],
                         correct=int(np.sum(pred == y['test'])), n=len(pred), source=source,
                         train_hash=old['train']))
        print(ds, rows[-1]['correct'], len(pred), source, flush=True)
    write_csv(OUT/'results.csv', rows)


if __name__ == '__main__':
    main()
