"""Two train-only selectors evaluated with the locked Table 3A MLP."""
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import mutual_info_score

from multiclass_full import ORDER, data_for
from multiclass_p0 import CASE, mc, predict, validation_fit, write_json

OUT = mc.OUT.parent.parent / 'paper/classical-controls'
SEED = 0


def binned_mi(x, labels):
    """Empirical MI with up to 16 bins per column, preserving small alphabets."""
    result = []
    for column in x.T:
        values = np.unique(column)
        if len(values) <= 16:
            bins = np.searchsorted(values, column)
        else:
            cutoffs = np.unique(np.quantile(column, np.arange(1, 16) / 16))
            bins = np.searchsorted(cutoffs, column, side='left')
        result.append(mutual_info_score(labels, bins))
    return np.array(result)


def forest_importance(train, labels):
    """Stream the same 100 seeded trees, retaining only importances between batches."""
    generator = np.random.RandomState(SEED)
    importances = []
    for _ in range(25):
        forest = RandomForestClassifier(n_estimators=4, max_features='sqrt', random_state=generator, n_jobs=4)
        forest.fit(train, labels)
        importances.extend(t.feature_importances_ for t in forest.estimators_ if t.tree_.node_count > 1)
        del forest
    if not importances:
        return np.zeros(train.shape[1])
    values = np.mean(importances, axis=0)
    return values / values.sum()


def main():
    torch.set_num_threads(1)
    modules = mc.upstream(mc.REPO, mc.DATA)
    for ds in ORDER:
        old, x, y, info, norm, _ = data_for(ds, CASE, modules)
        lock = mc.read(mc.OUT.parent/'p0/auto-admm'/ds/'lock.json')
        assert lock['train_hash'] == old['train'] and lock['mlp_seed'] == old['mlp_seed'] == 1
        config, k = lock['mlp_config'], lock['k']
        train = mc.preprocess(modules[0], x, y, info, norm)['train'].numpy()
        for arm in ('mi', 'rf'):
            folder = OUT / ds / arm
            folder.mkdir(parents=True, exist_ok=True)
            if (folder/'result.json').exists():
                continue
            print(ds, arm, 'selecting', flush=True)
            if arm == 'mi':
                scores = binned_mi(train, y['train'])
            else:
                scores = forest_importance(train, y['train'])
            assert np.isfinite(scores).all()
            tie = np.random.default_rng(SEED).permutation(len(scores))
            cols = np.sort(np.lexsort((tie, -scores))[:k])
            mc.save(folder/'ranking.npz', scores=scores, selected=cols)
            features = mc.preprocess(modules[0], x, y, info, norm, cols)
            metrics, val_pred, weights = validation_fit(features, y, modules, old['classes'], config)
            pred = predict(weights, features['test'], modules, old['classes'], config)
            mc.save(folder/'predictions.npz', test=pred, val=val_pred)
            write_json(folder/'result.json', dict(dataset=ds, method=arm, k=k, d=len(scores),
                       train_hash=old['train'], config=config, seed=old['mlp_seed'], selector_seed=SEED,
                       correct=int(np.sum(pred == y['test'])), n=len(pred), val_acc=metrics['val_acc']))
            print(ds, arm, int(np.sum(pred == y['test'])), len(pred), flush=True)
            del features, weights
        del train, x


if __name__ == '__main__':
    main()
