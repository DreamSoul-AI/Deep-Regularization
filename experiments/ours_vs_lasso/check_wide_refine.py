"""Check archived search and diagnostics without model fitting or external inputs."""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path('docs/ours-vs-lasso/binary-main')
OUT = ROOT/'wide-refine'


def read(path):
    return json.loads(path.read_bytes())


def score(y,p,official=False):
    a,b = roc_auc_score(y,p),average_precision_score(y,p)
    if official:
        a,b = np.float32(a),np.float32(b)
    return float(np.sqrt(a*b))


def check(name, k, test=True):
    plan = read(OUT/'plan.json')
    cv = read(OUT/f'{name}-cv.json')
    tags = [f'c{f:g}_s{s}' for f in plan['factors'] for s in plan['steps']]
    assert [c['key'] for c in cv['candidates']]==tags
    assert cv['winner']==max(cv['candidates'],key=lambda c:c['mean'])
    with np.load(OUT/f'{name}-oof.npz') as p:
        y = p['y']
        held = np.zeros(len(y),dtype=int)
        for i in range(plan['folds']):
            with np.load(OUT/f'{name}-fold{i}.npz') as r:
                v = r['holdout']
                held[v] += 1
                assert np.array_equal(np.sort(np.r_[r['rows'],v]),np.arange(len(y)))
                for c in cv['candidates']:
                    tag = c['key']
                    rec = c['folds'][i]
                    assert rec['active']==int(r[tag+'_active'])
                    vals = [score(y[v],a[v]) for a in p[tag]]
                    np.testing.assert_allclose(vals,rec['scores'],atol=1e-12,rtol=0)
                    assert abs(np.mean([f['scores'] for f in c['folds']])-c['mean'])<1e-12
        assert np.all(held==1)
    print(name, 'checked 108 validation scores', cv['winner']['key'])
    if not test:
        return
    rec = read(OUT/f'{name}-test.json')
    ctl = read(OUT/f'{name}-controls.json')
    competitors = [r for r in read(ROOT/'table2.json') if r['dataset']==name and r['method']!='Flow']
    with np.load(OUT/f'{name}-test.npz') as p, np.load(OUT/f'{name}-controls.npz') as q, \
            np.load(OUT/f'{name}-final.npz') as fit:
        assert cv['winner']['key']==str(fit['choice'])==rec['choice']
        config = json.loads(str(fit['config']))
        assert config['admm_steps']==cv['winner']['steps'] and config['batch_size']==plan['batch']
        assert np.array_equal(np.argsort(fit['scores'])[-k:],p['refit_indices'])
        y = p['y']
        assert np.array_equal(q['y'],y)
        assert abs(score(y,p['leader'],True)-max(r['score'] for r in competitors))<1e-6
        for t,c in rec['comparisons'].items():
            assert len(np.unique(p[t+'_indices']))==c['k']
            vals = [score(y,a) for a in p[t]]
            np.testing.assert_allclose(vals,[e['score'] for e in c['results']],atol=1e-12,rtol=0)
            assert abs(c['mean']-np.mean(vals))<1e-12
            if t in ('original','refit'):
                s = score(y,p[t][0],True)
                assert s==c['results'][0]['official']
                assert c['rank']==1+sum(r['score']>s for r in competitors)
        for t,c in ctl['measures'].items():
            default = q['rf'] if t=='rf' else p[t]
            for a,b in [(default,'official_order'),(q[t+'_sorted'],'index_order')]:
                np.testing.assert_allclose([score(y,v) for v in a],c[b],atol=1e-12,rtol=0)
        if name=='dexter':
            shifts = read(OUT/'dexter-replace.json')['results']
            with np.load(OUT/'dexter-replace.npz') as b:
                for tag,row in shifts.items():
                    orig,idx = p[tag+'_indices'],b[tag+'_indices']
                    kept = np.isin(orig,b['variable'])
                    assert np.array_equal(idx[kept],orig[kept])
                    assert (idx!=orig).sum()==row['changed'] and np.isin(b['variable'],idx).all()
                    delta = [score(y,new)-score(y,old) for new,old in zip(b[tag],p[tag])]
                    np.testing.assert_allclose(delta,row['paired_deltas'],rtol=0,atol=1e-12)
    print(name, 'verified refit, original ranks and diagnostic predictions')


if __name__=='__main__':
    check('arcene',7000)
    check('dexter',10000)
