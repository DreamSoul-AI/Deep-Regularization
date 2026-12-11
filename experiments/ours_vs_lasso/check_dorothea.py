"""Recompute paired diagnostic scores from stored predictions, then audit the local replay."""
from pathlib import Path
import argparse
import json

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


D = Path('docs/ours-vs-lasso/binary-main')
R = D/'retune/real'
OUT = R.parent/'dorothea-diagnosis'


def read(path):
    return json.loads(path.read_bytes())


def check():
    report = read(OUT/'controls.json')
    vals = {}
    with np.load(OUT/'controls.npz') as data:
        for label,arm in report['arms'].items():
            y = data['dev_y'] if label.startswith('dev_') else data['y']
            pp = data[label]
            assert len(pp)==3 and arm['n']==len(y) and arm['positives']==y.sum()
            auc = np.array([roc_auc_score(y,p) for p in pp])
            ap = np.array([average_precision_score(y,p) for p in pp])
            score = np.sqrt(auc*ap)
            for metric,vec in [('auc',auc),('ap',ap),('score',score)]:
                np.testing.assert_allclose(vec,[m[metric] for m in arm['metrics']],atol=1e-12,rtol=0)
                assert abs(np.mean(vec)-arm[metric])<1.e-12
            vals[label] = (auc,ap,score)
        full_order = data['full_order100']
        inner_order = data['inner_order100']
        with np.load(R/'dorothea-test.npz') as test,np.load(R/'dorothea-cv0.npz') as cv:
            for label,key,step in [('long','original',6000),('short','retuned',1024)]:
                assert np.array_equal(test[key],data['full_'+label])
                assert np.array_equal(cv[f'c1_s{step}'],data['dev_'+label])
            assert np.array_equal(data['y'],test['labels']) and np.array_equal(data['dev_y'],cv['labels'])
            old,new = test['original_idx'],test['selected']
    train_old = np.load(D.parent/'real-benchmark/evidence/dorothea-flow.npz')['scores']
    train_new = np.load(R/'dorothea-dev0.npz')['c1_s1024']
    sets = dict(inner_long=np.argsort(train_old)[-50000:],inner_short=np.argsort(train_new)[-50000:],
                full_long=old,full_short=new)
    coverage = {}
    for label,idx in sets.items():
        assert len(np.unique(idx))==50000
        coverage[label] = [len(np.intersect1d(full_order[:k],idx)) for k in (10,100)]
    assert np.array_equal(np.intersect1d(np.setdiff1d(old,new),full_order[:10]),report['swap']['signal'])
    assert len(np.intersect1d(old,new))==report['overlap']['full']
    assert len(np.intersect1d(sets['inner_short'],sets['inner_long']))==report['overlap']['inner']
    # Symmetric two-order decomposition of the geometric score, averaged across forests.
    a,p,before = vals['full_long']
    b,q,after = vals['full_short']
    ap_loss = .5*((before-np.sqrt(a*q))+(np.sqrt(b*p)-after))
    auc_loss = .5*((before-np.sqrt(b*p))+(np.sqrt(a*q)-after))
    np.testing.assert_allclose(ap_loss+auc_loss,before-after,atol=1e-12,rtol=0)
    loss = float(np.mean(before-after))
    audit = dict(fixed_full_order_hits_at_10_100=coverage,overlapping_top_ten=len(np.intersect1d(
        inner_order[:10],full_order[:10])),score_loss=loss,ap_share=float(ap_loss.mean()/loss),
        ap_loss=float(ap_loss.mean()),auc_loss=float(auc_loss.mean()),
        swap_gain=float(np.mean(vals['restore'][2]-after)),
        placebo_gain=float(np.mean(vals['placebo'][2]-after)),
        transfer_difference=float(np.mean(vals['inner_selected_short'][2]-after)))
    print(audit)
    return audit,full_order


def trajectory(path,order):
    trace = []
    with np.load(path) as f:
        with np.load(D/'refit/evidence/dorothea-flow.npz') as old,np.load(R/'dorothea-final.npz') as new:
            assert str(f['xhash'])==str(new['xhash'])
            assert np.array_equal(old['scores'],f['s6000']) and np.array_equal(new['scores'],f['s1024'])
        for n in sorted(int(k[1:]) for k in f.files if k.startswith('s')):
            s,g,a,z = [f[p+str(n)] for p in ['s','g','norm','z']]
            np.testing.assert_allclose(s,np.abs(g)*a,atol=1e-8,rtol=1e-6)
            idx = np.argsort(s)[-50000:]
            row = dict(step=n,active_z=int(np.count_nonzero(z)),max_score=float(s.max()),
                       top10=len(np.intersect1d(idx,order[:10])),top100=len(np.intersect1d(idx,order)),
                       nonzero_z_top10=int(np.count_nonzero(z[order[:10]])),
                       ranks_top10=(len(s)-np.argsort(np.argsort(s))[order[:10]]).tolist())
            print(n,row['active_z'],round(row['max_score'],4),row['top10'],row['top100'])
            trace.append(row)
    return trace


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--trajectory',type=Path)
    opts = p.parse_args()
    summary,order = check()
    if opts.trajectory:
        summary['trajectory'] = trajectory(opts.trajectory,order)
        (OUT/'audit.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n',encoding='utf8')
    elif (OUT/'audit.json').is_file():
        stored = read(OUT/'audit.json')
        stored.pop('trajectory')
        assert stored==summary
