"""Reconstruct fixed-6000 C-only comparisons. Factor choice comes only from development."""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from main_uncertainty import metric
from check_dynamics import OUT,read


def official(y,p):
    return float(np.sqrt(np.float32(roc_auc_score(y,p))*np.float32(average_precision_score(y,p))))


def run(base):
    ref = read(OUT.parent/'table2.json')
    rows = []
    for ds in ('arcene','dexter','madelon','gisette','dorothea'):
        dev = read(OUT/f'{ds}-evaluation.json')
        full = read(OUT/f'{ds}-full-evaluation.json')
        cv = {r['factor']:r['values']['6000']['mean'] for r in dev['results']}
        c = max(cv,key=cv.get)
        assert c==full['selected_at_6000']==dev['selected_at_6000']
        board = {r['method']:r['score'] for r in ref if r['dataset']==ds and r['method']!='Flow'}
        best = max(board,key=board.get)
        public = read(base/'Feature-Selection-Benchmark/results/external-data'/f'{ds}-{best}.json')
        y,p = np.asarray(public['y'],dtype=int),np.asarray(public['y-hat'])
        if p.ndim==2:
            p = p[:,1]
        assert abs(official(y,p)-board[best])<1.e-7
        rng = np.random.default_rng(51966)
        weights = np.zeros((4001,len(y)),dtype='int32')
        weights[0] = 1
        for cls in (0,1):
            ix = np.flatnonzero(y==cls)
            weights[1:,ix] = rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=4000)
        with np.load(OUT/f'{ds}-full-pred.npz') as pred:
            assert np.array_equal(pred['labels'],y)
            fixed = pred['c1_s6000']
            tuned = pred[f'c{c:g}_s6000']
            score = official(y,tuned[0])
            scores = {f:official(y,pred[f'c{f:g}_s6000'][0]) for f in cv}
            delta = metric(y,tuned[0],weights)-metric(y,p,weights)
            assert abs(score-board[best]-delta[0])<2.e-7
            def mean(p):
                return float(np.mean([np.sqrt(roc_auc_score(y,v)*average_precision_score(y,v)) for v in p]))
            row = dict(dataset=ds,cv=cv,selected=c,official=scores,rank=1+sum(s>score for s in board.values()),
                       n=len(board)+1,score=score,leader=best,best=board[best],delta=float(delta[0]),
                       ci=np.quantile(delta[1:],[.025,.975]).tolist(),
                       mean_default=mean(fixed),mean_selected=mean(tuned))
            if ds=='dorothea':
                top = np.load(OUT.parent/'retune/dorothea-diagnosis/controls.npz')['full_order100']
                row['coverage'] = {}
                for fac in cv:
                    with np.load(OUT/f'dorothea-full-c{fac:g}.npz') as z:
                        for n in (1024,2048,3072,4096,4992,6000):
                            idx = np.argsort(z[f's{n}'])[-50000:]
                            row['coverage'][f'c{fac:g}_s{n}'] = [
                                len(np.intersect1d(idx,top[:k])) for k in (10,100)]
        rows.append(row)
        print(ds,c,round(score,6),row['rank'],np.round(row['ci'],5),
              round(row['mean_selected']-row['mean_default'],6),flush=True)
    (OUT/'fixed6000.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n',encoding='utf8')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--base',type=Path,required=True)
    run(p.parse_args().base)
