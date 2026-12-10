"""Post-refit diagnostics. Never use alternate column orders or seeds to assign ranks."""
import argparse
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from real_benchmark import load_nips, SEED
from wide_refine import K, OUT, save
from wide_refine_eval import AUDIT_SEEDS, measure, predict, read, write


def audit(base, name, k):
    x, y, v, w = load_nips(base/'data', name)
    scaler = StandardScaler()
    x = scaler.fit_transform(x)
    v = scaler.transform(v)
    model = RandomForestClassifier(n_estimators=500, random_state=SEED, n_jobs=6)
    imp = model.fit(x,y).feature_importances_
    rf = np.argsort(imp)[-k:]
    public = read(base/'Feature-Selection-Benchmark/results/external-data'/f'{name}-rf.json')
    assert np.array_equal(public['y'],w)
    arrays = dict(rf_indices=rf,rf_importance=imp,y=w)
    data = {}
    with np.load(OUT/f'{name}-test.npz') as prior:
        assert np.array_equal(prior['y'],w)
        for tag in ['rf','original','refit']:
            idx = rf if tag=='rf' else prior[tag+'_indices']
            orig = (np.stack([predict(x,y,v,idx,s) for s in AUDIT_SEEDS])
                    if tag=='rf' else prior[tag])
            if tag=='rf':
                assert np.array_equal(public['y-hat'],orig[0])
            ordered = np.sort(idx)
            assert len(np.unique(ordered))==k
            probs = np.stack([predict(x,y,v,ordered,s) for s in AUDIT_SEEDS])
            arrays[tag+'_sorted'] = probs
            if tag=='rf':
                arrays[tag] = orig
            a,b = [[measure(w,p)['score'] for p in pp] for pp in (orig,probs)]
            data[tag] = dict(official_order=a, index_order=b, mean=float(np.mean(a)),
                             sorted_mean=float(np.mean(b)), order_difference=float(np.mean(np.abs(np.subtract(a,b)))),
                             rf_mass=float(imp[idx].sum()), rf_top100=len(np.intersect1d(idx,rf[-100:])),
                             constant=int((scaler.var_[idx]==0).sum()))
            print(name,tag,'mean',np.mean(a),'sorted',np.mean(b),flush=True)
    save(OUT/f'{name}-controls.npz',**arrays)
    write(OUT/f'{name}-controls.json',dict(dataset=name,seeds=AUDIT_SEEDS,measures=data))


def replace_constants(base):
    """Post hoc control. Leave all originally selected variable columns in place."""
    x,y,v,w = load_nips(base/'data','dexter')
    sc = StandardScaler()
    x,v = sc.fit_transform(x),sc.transform(v)
    variable = np.flatnonzero(sc.var_>0)
    arrays = dict(variable=variable,y=w)
    result = {}
    with np.load(OUT/'dexter-test.npz') as p:
        assert np.array_equal(w,p['y'])
        for tag in ['original','refit']:
            idx = p[tag+'_indices']
            missing = np.setdiff1d(variable,idx)
            rng = np.random.default_rng(SEED)
            slots = rng.permutation(np.flatnonzero(sc.var_[idx]==0))[:len(missing)]
            control = idx.copy()
            control[slots] = rng.permutation(missing)
            assert len(np.unique(control))==len(idx) and np.isin(variable,control).all()
            probs = np.stack([predict(x,y,v,control,s) for s in AUDIT_SEEDS])
            vals = np.array([measure(w,a)['score'] for a in probs])
            delta = vals - [measure(w,a)['score'] for a in p[tag]]
            arrays[tag+'_indices'],arrays[tag] = control,probs
            result[tag] = dict(changed=len(slots), scores=vals.tolist(), mean=float(vals.mean()),
                               paired_deltas=delta.tolist(), mean_delta=float(delta.mean()))
            print(tag,result[tag],flush=True)
    save(OUT/'dexter-replace.npz',**arrays)
    write(OUT/'dexter-replace.json',dict(seed=SEED,forest_seeds=AUDIT_SEEDS,results=result))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base',type=Path,required=True)
    args = parser.parse_args()
    assert np.__version__=='1.24.4' and sklearn.__version__=='1.3.2'
    for dataset,k in K.items():
        audit(args.base,dataset,k)
    replace_constants(args.base)
