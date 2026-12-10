"""Validate candidate rankings on training folds or audit a locked refit on valid."""
import argparse
from itertools import combinations, product
import json
from pathlib import Path
import time

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from real_benchmark import digest, load_nips, SEED
from wide_refine import K, OUT, PARAMS, ROOT, key, save, train_data

# Order resolves exact CV ties. Only the first RF seed is used for the official score.
GRID = [(key(f, s), f, s) for f,s in product(PARAMS['factors'], PARAMS['steps'])]
AUDIT_SEEDS = list(range(SEED, SEED+5))


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n', encoding='utf8')


def measure(y, p):
    auc = roc_auc_score(y, p)
    ap = average_precision_score(y, p)
    return dict(auc=float(auc), ap=float(ap), score=float(np.sqrt(auc*ap)),
                official=float(np.sqrt(np.float32(auc)*np.float32(ap))))


def predict(x, y, v, idx, seed):
    model = RandomForestClassifier(n_estimators=PARAMS['trees'], n_jobs=6, random_state=seed)
    model.fit(x[:, idx], y)
    return model.predict_proba(v[:, idx])[:, 1]


def validate(base, name, wait):
    x, y = train_data(base, name)
    k = K[name]
    cv = StratifiedKFold(n_splits=PARAMS['folds'], shuffle=True, random_state=PARAMS['split'])
    seeds = PARAMS['forest_seeds']
    pred = {t: np.full((len(seeds),len(y)), np.nan) for t,_,_ in GRID}
    records = {t: [] for t,_,_ in GRID}
    sets = {t: [] for t,_,_ in GRID}
    for i,(tr,va) in enumerate(cv.split(x,y)):
        path = OUT/f'{name}-fold{i}.npz'
        until = time.monotonic()+wait
        while not path.exists() and time.monotonic()<until:
            time.sleep(5)
        sc = StandardScaler()
        z = sc.fit_transform(x[tr])
        zv = sc.transform(x[va])
        with np.load(path) as r:
            assert str(r['xhash'])==digest(x)
            assert np.array_equal(tr,r['rows']) and np.array_equal(va,r['holdout'])
            for tag,_,_ in GRID:
                scores = r[tag]
                assert scores.shape==(x.shape[1],) and np.isfinite(scores).all()
                idx = np.argsort(scores)[-k:]
                sets[tag].append(idx)
                vals = []
                for j,seed in enumerate(seeds):
                    p = predict(z,y[tr],zv,idx,seed)
                    pred[tag][j,va] = p
                    vals.append(measure(y[va],p)['score'])
                records[tag].append(dict(fold=i, scores=vals, active=int(r[tag+'_active']),
                                         constant=int((sc.var_[idx]==0).sum())))
        print(name, 'evaluated fold', i, flush=True)
    candidates = []
    for tag,f,s in GRID:
        assert np.isfinite(pred[tag]).all()
        rows = records[tag]
        means = [np.mean(r['scores']) for r in rows]
        overlap = [len(np.intersect1d(a,b)) for a,b in combinations(sets[tag],2)]
        candidates.append(dict(key=tag, factor=f, steps=s, mean=float(np.mean(means)),
                               fold_sd=float(np.std(means,ddof=1)), overlaps=overlap, folds=rows))
    winner = max(candidates, key=lambda r:r['mean'])
    save(OUT/f'{name}-oof.npz', y=y, **pred)
    write(OUT/f'{name}-cv.json',dict(dataset=name, k=k, candidates=candidates,
                                   winner=winner, expected_overlap=k*k/x.shape[1]))
    print(name, winner['key'], winner['mean'], flush=True)


def bootstrap(y, predictions):
    from main_uncertainty import metric
    rng = np.random.default_rng(SEED)
    weights = np.zeros((2001,len(y)),dtype=np.int32)
    weights[0] = 1
    for c in (0,1):
        idx = np.flatnonzero(y==c)
        weights[1:,idx] = rng.multinomial(len(idx),np.full(len(idx),1/len(idx)),size=2000)
    scores = {t: metric(y,p,weights) for t,p in predictions.items()}
    for t,p in predictions.items():
        assert np.isclose(scores[t][0],measure(y,p)['score'],rtol=0,atol=1e-12)
    out = {}
    for t in ['original','leader']:
        diff = scores['refit']-scores[t]
        out[t] = [float(diff[0]),*np.quantile(diff[1:],[.025,.975]).tolist()]
    return out


def test(base, name):
    # No searching or conditional reporting here. 'valid' is the original evaluation set.
    rows = [r for r in read(ROOT/'table2.json') if r['dataset']==name]
    old = next(r for r in rows if r['method']=='Flow')
    others = [r for r in rows if r['method']!='Flow']
    assert len(rows)==old['n'] and len({r['split'] for r in rows})==1
    leader = max(others,key=lambda r:r['score'])
    orig = ROOT/'refit/evidence'
    x,y,v,w = load_nips(base/'data',name)
    k = K[name]
    choice = read(OUT/f'{name}-cv.json')['winner']
    sc = StandardScaler()
    z, zv = sc.fit_transform(x), sc.transform(v)
    counts = (x!=0).sum(0)
    const = sc.var_==0
    effect = np.abs(z[y==1].mean(0)-z[y==0].mean(0))
    top = np.argsort(effect)[-100:]
    selected, scores = {}, {}
    with np.load(orig/f'{name}-flow-pred.npz') as a, np.load(orig/f'{name}-flow.npz') as b:
        assert np.array_equal(a['y'],w)
        old_pred = a['prob'][:,1]
        scores['original'] = b['scores']
        selected['original'] = a['selected']
        assert np.array_equal(np.argsort(scores['original'])[-k:],selected['original'])
    with np.load(OUT/f'{name}-final.npz') as a:
        assert str(a['choice'])==choice['key'] and str(a['xhash'])==digest(x)
        assert str(a['training_hash'])==digest(y.astype(np.int64))
        assert np.allclose(a['scores'],np.abs(a['gate'])*a['norm'])
        scores['refit'] = a['scores']
        selected['refit'] = np.argsort(a['scores'])[-k:]
        active = int(np.count_nonzero(a['z']))
    public = read(base/'Feature-Selection-Benchmark/results/external-data'/f"{name}-{leader['method']}.json")
    assert np.array_equal(w,public['y'])
    lead_p = np.asarray(public['y-hat'])
    if lead_p.ndim==2:
        lead_p = lead_p[:,1]
    assert abs(measure(w,lead_p)['official']-leader['score'])<1e-6
    # Locked diagnostics only. Do not enter these controls in the ranking or CV.
    selected['all'] = np.arange(x.shape[1])
    selected['random_k'] = np.random.default_rng(SEED).permutation(x.shape[1])[:k]
    if np.sum(~const)<k:
        selected['all_variable_padded'] = np.r_[np.flatnonzero(~const),np.flatnonzero(const)][:k]
    diag, arrays = {}, {'y':w,'leader':lead_p}
    for tag,idx in selected.items():
        probs = np.stack([predict(z,y,zv,idx,seed) for seed in AUDIT_SEEDS])
        vals = [measure(w,p) for p in probs]
        official = vals[0]['official']
        record = dict(results=vals, mean=float(np.mean([v['score'] for v in vals])),
                      sd=float(np.std([v['score'] for v in vals],ddof=1)),
                      k=len(idx), constant=int(const[idx].sum()),
                      variable=int((~const[idx]).sum()), top100=len(np.intersect1d(top,idx)))
        if tag in scores:
            record['rank'] = 1+sum(r['score']>official for r in others)
            record['mass_top100'] = float(np.sort(scores[tag])[-100:].sum()/scores[tag].sum())
        if tag=='original':
            assert np.array_equal(old_pred,probs[0])
            assert abs(official-old['score'])<1e-7 and old['rank']==record['rank']
        arrays[tag] = probs
        arrays[tag+'_indices'] = idx
        diag[tag] = record
        print(name,tag,official,record['mean'],flush=True)
    intervals = bootstrap(w,dict(original=old_pred,refit=arrays['refit'][0],leader=lead_p))
    save(OUT/f'{name}-test.npz', **arrays)
    write(OUT/f'{name}-test.json',dict(dataset=name, choice=choice['key'], n=len(y), d=x.shape[1],
          evaluation_n=len(w), k=k, constant=int(const.sum()), fewer_than_four=int((counts<4).sum()),
          min_constant=max(0,k-int((~const).sum())), refit_nonzero_z=active,
          overlap=len(np.intersect1d(selected['original'],selected['refit'])),
          rf_seeds=AUDIT_SEEDS, leader=leader, comparisons=diag, paired_delta_ci=intervals))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--job',choices=['cv','test'],required=True)
    parser.add_argument('--wait',type=int,default=0,help='Seconds to wait per training fold')
    args = parser.parse_args()
    assert np.__version__=='1.24.4' and sklearn.__version__=='1.3.2'
    assert read(OUT/'plan.json')==PARAMS
    if args.job=='cv':
        for ds in K:
            validate(args.base,ds,args.wait)
    else:
        assert all((OUT/f'{ds}-final.npz').exists() for ds in K)
        for ds in K:
            test(args.base,ds)
