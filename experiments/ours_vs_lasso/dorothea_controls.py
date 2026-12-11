"""Fixed-column, row-count and matched-swap controls, never used to select a model."""
import argparse
import json
from pathlib import Path

import numpy as np
import sklearn
from sklearn.preprocessing import StandardScaler

from main_uncertainty import metric
from real_benchmark import load_nips, digest, SEED
from wide_refine import ROOT, save
from wide_refine_eval import measure, predict
from retune_real import SEEDS, OUT as REAL, data_dir
from dorothea_replay import OUT


def training_order(x,y):
    # Rank binary columns by absolute Pearson correlation on fitting rows only.
    freq = x.sum(axis=0)
    cov = x[y==1].sum(axis=0)-freq*y.mean()
    scale = np.sqrt(freq*(1-freq/len(y))*y.mean()*(1-y.mean()))
    return np.argsort(-np.abs(cov/np.maximum(1.e-12,scale)),kind='stable')


def bootstrap(y,long,short):
    # RF seeds share exactly the same rows in each bootstrap draw.
    rng = np.random.default_rng(SEED)
    weights = np.zeros((4000,len(y)),dtype=np.int32)
    for cls in (0,1):
        ix = np.flatnonzero(y==cls)
        weights[:,ix] = rng.multinomial(len(ix),np.full(len(ix),1./len(ix)),size=len(weights))
    delta = np.mean([metric(y,p,weights)-metric(y,q,weights) for p,q in zip(short,long)],axis=0)
    return np.quantile(delta,[.025,.975]).tolist()


def stats(y,prob):
    metrics = [measure(y,p) for p in prob]
    return dict(n=len(y),positives=int(y.sum()),metrics=metrics,
                **{k:float(np.mean([m[k] for m in metrics])) for k in ['auc','ap','score']})


def main(base):
    OUT.mkdir(exist_ok=True,parents=True)
    x,y,v,t = load_nips(data_dir(base,'dorothea'),'dorothea')
    cv = np.load(REAL/'dorothea-cv0.npz')
    test = np.load(REAL/'dorothea-test.npz')
    tr,va = cv['rows'],cv['holdout']
    assert np.array_equal(t,test['labels']) and np.array_equal(cv['labels'],y[va])
    assert np.array_equal(np.sort(np.r_[tr,va]),np.arange(len(y)))
    scores = {}
    for name,path,tag,rows in [
        ('inner_long',ROOT.parent/'real-benchmark/evidence/dorothea-flow.npz','scores',tr),
        ('inner_short',REAL/'dorothea-dev0.npz','c1_s1024',tr),
        ('full_long',ROOT/'refit/evidence/dorothea-flow.npz','scores',np.arange(len(y))),
        ('full_short',REAL/'dorothea-final.npz','scores',None)]:
        with np.load(path) as ref:
            if rows is not None:
                assert np.array_equal(ref['rows'],rows)
            if 'training_hash' in ref:
                assert str(ref['training_hash'])==digest(y.astype(np.int64))
            if 'xhash' in ref:
                assert str(ref['xhash'])==digest(x)
            scores[name] = ref[tag]
    sets = {k:np.argsort(s)[-50000:] for k,s in scores.items()}
    assert np.array_equal(sets['full_long'],test['original_idx'])
    assert np.array_equal(sets['full_short'],test['selected'])
    orders = {'inner':training_order(x[tr],y[tr]),'full':training_order(x,y)}
    data = dict(seeds=SEEDS,coverage={},overlap={},arms={},paired_ci={})
    archive = dict(y=t,dev_y=y[va])
    for name,idx in sets.items():
        order = orders[name.split('_')[0]]
        data['coverage'][name] = {str(k):len(np.intersect1d(order[:k],idx)) for k in [5,10,20,50,100,500,1000]}
    for stage in ['inner','full']:
        data['overlap'][stage] = len(np.intersect1d(sets[stage+'_long'],sets[stage+'_short']))
        archive[stage+'_order100'] = orders[stage][:100]
    old,new = sets['full_long'],sets['full_short']
    signal = np.intersect1d(orders['full'][:10],np.setdiff1d(old,new))
    rng = np.random.default_rng(SEED)
    removed = rng.choice(np.setdiff1d(new,old),len(signal),replace=False)
    placebo = rng.choice(np.setdiff1d(np.setdiff1d(old,new),orders['full'][:10]),len(signal),replace=False)
    def swap(columns,left,right):
        copy = columns.copy()
        for before,after in zip(left,right):
            copy[columns==before] = after
        assert len(np.unique(copy))==len(copy) and (copy!=columns).sum()==len(left)
        return copy
    sets['restore'] = swap(new,removed,signal)
    sets['placebo'] = swap(new,removed,placebo)
    sets['remove'] = swap(old,signal,removed)
    data['swap'] = dict(signal=signal.tolist(),removed=removed.tolist(),placebo=placebo.tolist())
    sc = StandardScaler()
    xi = sc.fit_transform(x[tr])
    # Appending official valid rows changes neither fitting nor preprocessing.
    vi = sc.transform(np.concatenate([x[va],v]))
    def infer(z,labels,ztest,idx):
        return np.stack([predict(z,labels,ztest,idx,seed) for seed in SEEDS])
    def add(tag,label,prob):
        result = stats(label,prob)
        archive[tag] = prob
        data['arms'][tag] = result
        print(tag,'auc/ap/score',*[round(result[k],6) for k in ('auc','ap','score')],flush=True)
    for tag,steps in [('long',6000),('short',1024)]:
        pp = infer(xi,y[tr],vi,sets['inner_'+tag])
        assert np.array_equal(pp[:,:len(va)],cv[f'c1_s{steps}'])
        add('dev_'+tag,y[va],pp[:,:len(va)])
        add('inner_rf_'+tag,t,pp[:,len(va):])
    del xi,vi
    x = sc.fit_transform(x)
    v = sc.transform(v)
    for tag,ref in [('long','original'),('short','retuned')]:
        add('full_'+tag,t,test[ref])
        add('inner_selected_'+tag,t,infer(x,y,v,sets['inner_'+tag]))
        add('sorted_'+tag,t,infer(x,y,v,np.sort(sets['full_'+tag])))
    for tag in ['restore','placebo','remove']:
        add(tag,t,infer(x,y,v,sets[tag]))
    for tag in ('dev','inner_rf','inner_selected','full','sorted'):
        data['paired_ci'][tag] = bootstrap(y[va] if tag=='dev' else t,archive[tag+'_long'],archive[tag+'_short'])
    save(OUT/'controls.npz',**archive)
    (OUT/'controls.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf8')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--base',type=Path,required=True)
    assert np.__version__=='1.24.4' and sklearn.__version__=='1.3.2'
    main(p.parse_args().base)
