"""Independently score the saved feature rankings and predictions. No training or raw data."""
from pathlib import Path
import argparse
import json

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path('docs/ours-vs-lasso/binary-main')
OUT = ROOT/'retune'
H = ROOT.parent/'neurips23-higgs'


def read(path):
    return json.loads(path.read_bytes())


def rank(s, baselines):
    return 1+sum(v>s+1e-12 for v in baselines)


def hit(scores, support):
    assert np.isfinite(scores).all()
    top = np.argsort(-scores,kind='stable')[:len(support)]
    y = np.isin(np.arange(len(scores)),support)
    return float(y[top].mean()),float(average_precision_score(y,scores))


def synthetic():
    folder = OUT/'synthetic'
    table = read(ROOT/'table1.json')['points']
    folds = read(ROOT/'folds.json')
    plan = read(folder/'plan.json')
    targets = {(r['task'],r['dimension']) for r in table if r['method']=='chosen' and r['rank']!=1}
    assert targets==set(map(tuple,plan['targets']))
    rows = []
    for task,d in plan['targets']:
        label = f'{task}-{d}'
        ref = [a for a in table if a['task']==task and a['dimension']==d]
        old = next(r for r in ref if r['method']=='chosen')
        base = {r['method']:r['mean'] for r in ref if r!=old}
        assert old['rank']==rank(old['mean'],base.values())
        study = read(folder/f'{label}-choice.json')
        assert len(study['grid'])==20
        for j,seed in enumerate(plan['development']):
            with np.load(folder/f'{label}-dev{seed}.npz') as a:
                for c in study['grid']:
                    vals = hit(a[c['key']],a['support'])
                    dev = c['dev'][j]
                    np.testing.assert_allclose(vals,[dev['recall_at_k'],dev['average_precision']],atol=1e-12,rtol=0)
                    assert np.mean([v['recall_at_k'] for v in c['dev']])==c['recall']
                    assert np.mean([v['average_precision'] for v in c['dev']])==c['ap']
        choice = max(study['grid'],key=lambda c:(c['recall'],c['ap'],-c['steps']))
        assert choice==study['winner']
        evals = read(folder/f'{label}-eval.json')
        old_folds = [r for r in folds if r['task']==task and r['d']==d and r['method']=='chosen']
        assert len(old_folds)==len(evals['folds'])==6
        scores = []
        for i in range(6):
            ref_fold = next(r for r in old_folds if r['fold']==i)
            with np.load(folder/f'{label}-fold{i}.npz') as a:
                assert str(a['choice'])==choice['key']==evals['choice']
                assert str(a['sha'])==ref_fold['case'] and np.array_equal(a['support'],ref_fold['support'])
                cfg = json.loads(str(a['config']))
                assert cfg['admm_steps']==choice['steps'] and cfg['penalty']==study['base']*choice['factor']
                score = hit(a['scores'],a['support'])[0]
                assert score==evals['folds'][i]['recall_at_k']
                scores.append(score)
        result = float(np.mean(scores))
        rows.append(dict(case=label,choice=choice['key'],old=old['mean'],new=result,folds=scores,
                         old_rank=old['rank'],rank=rank(result,base.values()),best=max(base.values()),
                         old_full=old['all_true'],full=scores.count(1.),baseline=max(base,key=base.get)))
    return rows


def rf(y, p, official=False):
    v = np.array([roc_auc_score(y,p),average_precision_score(y,p)],dtype='float32' if official else 'float64')
    return float(np.sqrt(v[0]*v[1]))


def real():
    folder = OUT/'real'
    table = read(ROOT/'table2.json')
    rows = []
    for name in ['arcene','dexter','madelon','gisette','dorothea']:
        plan = read(folder/f'{name}-plan.json')
        study = read(folder/f'{name}-lock.json')
        assert [r['key'] for r in study['grid']]==[r['key'] for r in plan['grid']]
        for i in range(plan['folds']):
            with np.load(folder/f'{name}-cv{i}.npz') as f:
                assert len(np.intersect1d(f['rows'],f['holdout']))==0
                for c in study['grid']:
                    vals = [rf(f['labels'],p) for p in f[c['key']]]
                    np.testing.assert_allclose(vals,c['values'][i],rtol=0,atol=1e-12)
                    assert len(vals)==3 and abs(c['mean']-np.mean(c['values']))<1e-12
        winner = max(study['grid'],key=lambda r:r['mean'])
        assert winner==study['winner']
        rec = read(folder/f'{name}-test.json')
        prev = rec['previous']
        base = {r['method']:r['score'] for r in table if r['dataset']==name and r['method']!='Flow'}
        assert prev in table
        with np.load(folder/f'{name}-test.npz') as a, np.load(folder/f'{name}-final.npz') as fit:
            assert str(fit['choice'])==winner['key']==rec['winner']
            assert np.array_equal(np.argsort(fit['scores'])[-plan['k']:],a['selected'])
            for t in ('original','retuned'):
                assert [rf(a['labels'],p,True) for p in a[t]]==rec['scores'][t]
        vals = rec['scores']
        result = vals['retuned'][0]
        assert abs(vals['original'][0]-prev['score'])<1e-7 and rec['rank']==rank(result,base.values())
        rows.append(dict(case=name,choice=winner['key'],old=prev['score'],new=result,old_rank=prev['rank'],
                         rank=rec['rank'],best=max(base.values()),baseline=max(base,key=base.get),n=len(base)+1,
                         means={t:float(np.mean(v)) for t,v in vals.items()},candidates=len(study['grid'])))
    return rows


def higgs():
    main = read(ROOT/'table3.json')
    refs = read(H/'published.json')['neurips23']['values']
    rows = []
    for i,prev in enumerate(read(H/'tuned/summary.json')['results']):
        name = prev['case']
        folder = OUT/'higgs'/name
        plan = read(folder/'plan.json')
        study = read(folder/'lock.json')
        assert len(study['candidates'])==len(plan['grid'])==14
        for c,pair in zip(study['candidates'],plan['grid']):
            assert [c['factor'],c['steps']]==pair
            v = read(folder/(c['key']+'-val.json'))
            assert c['auc']==max(v['result']['validation']) and v['result']['seed']==plan['validation_seed']
        champ = max(study['candidates'],key=lambda r:r['auc'])
        result = read(folder/'test.json')
        assert champ==study['winner'] and champ['key']==result['choice']
        scores = []
        assert plan['eval_seeds']==list(range(10))
        for seed in plan['eval_seeds']:
            path = folder/f'seed{seed}.npz'
            ref_path = H/'tuned'/name/'flow'/path.name
            rec = read(path.with_suffix('.json'))
            assert rec['choice']==champ['key'] and rec['seed']==seed
            with np.load(ref_path if result['cached'] else path) as a,np.load(ref_path) as r:
                assert np.array_equal(a['test'],r['test']) and np.array_equal(a['labels'],r['labels'])
                assert np.array_equal(a['selected'],rec['selected']) and len(set(rec['selected']))==28
                score = float(roc_auc_score(a['labels'],a['logits']))
                assert abs(score-rec['result']['auroc'])<1e-12
                scores.append(score)
        assert np.allclose(scores,result['by_seed'],atol=1e-12,rtol=0)
        baselines = {m:v[i] for m,v in refs.items() if m.endswith(' + MLP') and v[i] is not None}
        assert abs(result['mean']-np.mean(scores))<1e-12 and prev['paper_best']==max(baselines.values())
        assert abs(result['sd']-np.std(scores,ddof=1))<1e-12
        old = main['means']['flow'][i]
        assert rank(old,baselines.values())==main['reference_ranks'][i]
        rows.append(dict(case=name,choice=champ['key'],old=old,new=result['mean'],old_rank=main['reference_ranks'][i],
                         rank=rank(result['mean'],baselines.values()),best=prev['paper_best'],n=len(baselines)+1,
                         paper_lfn=prev['paper_lfn'],sd=result['sd'],cached=result['cached'],
                         wins=sum(a>b for a,b in zip(scores,prev['flow']['per_seed']))))
    return rows


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--section',choices=['synthetic','real','higgs','all'],default='all')
    args = p.parse_args()
    results = {}
    for part in (synthetic,real,higgs):
        if args.section in ('all',part.__name__):
            results[part.__name__] = part()
            for row in results[part.__name__]:
                print(row['case'],row['choice'],row['old'],row['new'],row['old_rank'],row['rank'])
    if args.section=='all':
        (OUT/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n',encoding='utf8')
