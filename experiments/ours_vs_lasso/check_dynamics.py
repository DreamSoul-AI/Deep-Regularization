"""Audit the trajectory archive without a GPU, an external dataset or a selector import."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score

OUT = Path('docs/ours-vs-lasso/binary-main/admm-dynamics')
RULES = ('rank','residual','joint')


def read(path):
    return json.loads(path.read_bytes())


def classify(rows):
    # Run lengths count proximal updates, not individual gradient updates.
    z = np.asarray([r['active'] for r in rows])
    breaks = np.flatnonzero(np.diff(np.r_[False,z==0,False])).reshape(-1,2)
    spells = [(int(i),int(j)) for i,j in breaks if j-i>=3]
    recovered = False
    first_active = None
    if spells:
        for i in range(spells[0][1],len(rows)-2):
            if (z[i:i+3]>0).all():
                recovered = True
                first_active = rows[i]['step']
                break
    return dict(ever_zero=bool((z==0).any()),sustained=bool(spells),recovered=recovered,
                first_active=first_active,zero_count=int((z==0).sum()),
                spells=[[rows[i]['step'],rows[j-1]['step'],j-i] for i,j in spells],
                min_active=int(z.min()),final_active=int(z[-1]))


def stop(rows):
    # Independent implementation, with no access to labels or score archives.
    out = dict.fromkeys(RULES,6000)
    times = {r['step']:r for r in rows}
    for t in range(1024,6000,256):
        window = [times[v] for v in (t-512,t-256,t)]
        a = min(r['overlap'] for r in window)>=.90
        b = max(max(r['rel_primal'],r['rel_dual']) for r in window)<=.10
        for tag,ok in zip(RULES,(a,b,a and b and min(r['active'] for r in window)>0)):
            if ok and out[tag]==6000:
                out[tag] = t
    return out


def check_one(label):
    data = read(OUT/f'{label}.json')
    trace = data['trace']
    assert [r['step'] for r in trace]==list(range(32,6000,32))+[6000]
    assert data['stops']==stop(trace)
    by_t = {r['step']:r for r in trace}
    d,k = data['dimension'],data['k']
    assert all(0<=r['active']<=d and 0<=r['primal'] and 0<=r['dual'] for r in trace)
    for i,r in enumerate(trace[1:],1):
        if r['active']==0:
            assert r['gate_rms']==0 or np.isclose(r['rel_primal'],1.)
            if trace[i-1]['active']==0:
                assert r['dual']==0
    keep = {k:v for k,v in data.items() if k!='trace'}
    keep.update(classify(trace))
    for t in (1024,6000):
        keep[f'step{t}'] = {field:by_t[t][field] for field in
                           ['active','peak','gate_rms','overlap','head_overlap','rel_primal','rel_dual']}
    keep['peak_min_after_1024'] = min(r['peak'] for r in trace if r['step']>=1024)
    keep['peak_fold'] = trace[-1]['peak']/max(1.e-20,keep['peak_min_after_1024'])
    arms = {'1024':1024,'6000':6000,**data['stops']}
    with np.load(OUT/f'{label}.npz') as archive:
        snapshots = {}
        for key in archive.files:
            if not (key.startswith('s') and key[1:].isdigit()):
                continue
            t = int(key[1:])
            s = archive[key]
            assert len(s)==d and np.isfinite(s).all() and np.isclose(s.max(),by_t[t]['peak'])
            snapshots[t] = np.argsort(-s,kind='stable')[:k]
            if t-256 in snapshots:
                share = len(np.intersect1d(snapshots[t-256],snapshots[t]))/k
                assert np.isclose((share-k/d)/(1-k/d),by_t[t]['overlap'])
        assert set(arms.values()).issubset(snapshots)
        keep['overlap_1024_6000'] = len(np.intersect1d(snapshots[1024],snapshots[6000]))/k
        if 'support' in archive:
            truth = archive['support']
            assert len(truth)==k
            keep['kind'] = 'synthetic'
            keep['scores'] = {a:len(np.intersect1d(snapshots[t],truth))/k for a,t in arms.items()}
            keep['curve'] = {str(t):len(np.intersect1d(sel,truth))/k for t,sel in snapshots.items()}
        else:
            keep['kind'] = 'holdout' if data['name'].endswith('-full') else 'development'
            assert len(archive['rows'])==data['rows']
    return keep


def forest(name,results):
    report = read(OUT/f'{name}-evaluation.json')
    assert report['name']==name and report['full']==name.endswith('-full')
    with np.load(OUT/f'{name}-pred.npz') as a:
        y = a['labels']
        assert len(np.intersect1d(a['rows'],a['holdout']))==0
        for rec in report['results']:
            f = rec['factor']
            one = results[f'{name}-c{f:g}']
            assert rec['arms']=={'1024':1024,'6000':6000,**one['stops']}
            for t,raw in rec['values'].items():
                pp = a[f'c{f:g}_s{t}']
                assert pp.shape==(3,len(y))
                vals = [np.sqrt(roc_auc_score(y,p)*average_precision_score(y,p)) for p in pp]
                np.testing.assert_allclose(raw['scores'],vals,rtol=0,atol=1.e-12)
                assert abs(raw['mean']-np.mean(vals))<1.e-12
            one['scores'] = {tag:rec['values'][str(t)]['mean'] for tag,t in rec['arms'].items()}
            one['selected_at_6000'] = report['selected_at_6000']
    dev = read(OUT/f"{name.split('-')[0]}-evaluation.json")
    choice = max(dev['results'],key=lambda r:r['values']['6000']['mean'])['factor']
    assert report['selected_at_6000']==choice
    return sum(3*len(r['values']) for r in report['results'])


def rules(rows):
    stats = {}
    for arm in ['1024',*RULES]:
        time = np.array([r['stops'].get(arm,1024) for r in rows])
        delta = np.array([r['scores'][arm]-r['scores']['6000'] for r in rows])
        early = time<6000
        stats[arm] = dict(n=len(rows),early=int(early.sum()),mean_steps=float(time.mean()),
            budget_saved=float(1-time.mean()/6000),delta=float(delta.mean()),
            better=int((delta>1.e-12).sum()),worse=int((delta< -1.e-12).sum()),
            early_tie=int((early&(np.abs(delta)<=1.e-12)).sum()))
    return stats


def run(partial):
    plan = read(OUT/'plan.json')
    assert plan['factors']==[1.,.25] and plan['relative_threshold']==.1 and plan['rank_threshold']==.9
    real = plan['real'][:-1]
    real = real+[n+'-full' for n in real]
    syn = [f'{t}-{d}-{s}' for s in plan['synthetic_seeds'] for d in plan['dimensions'] for t in plan['tasks']]
    raw = {}
    count = 0
    for name in real+syn:
        if partial and (any(not (OUT/f'{name}-c{f:g}.json').exists() for f in plan['factors']) or
                        (name in real and not (OUT/f'{name}-evaluation.json').exists())):
            continue
        for f in plan['factors']:
            tag = f'{name}-c{f:g}'
            raw[tag] = check_one(tag)
        if name in real:
            count += forest(name,raw)
    summary = {}
    for kind in ('development','holdout','synthetic'):
        rows = [r for r in raw.values() if r['kind']==kind]
        if not rows:
            continue
        summary[kind] = rules(rows)
        print(kind,len(rows),'sustained zeros',sum(r['sustained'] for r in rows),
              'recovered',sum(r['recovered'] for r in rows),'early and worse',
              [(arm,a['early'],a['worse']) for arm,a in summary[kind].items()])
    print('Recomputed',count,'RF prediction vectors. Checked',len(raw)*188,'updates.')
    if not partial:
        assert len(raw)==52
        report = dict(rules=summary,rf_predictions=count,paths=raw)
        (OUT/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--partial',action='store_true')
    run(p.parse_args().partial)
