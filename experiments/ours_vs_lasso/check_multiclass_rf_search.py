"""Rebuild the paper-style FSB ranking and independently check RF search archives."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from check_multiclass_results import ROOT as MC, REF, read, digest, score

OUT = MC/'paired'
BASE = .021935347467660904


def dump(path, rec):
    path.write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n',encoding='utf8')


def audit(base):
    board = read(REF/'table2.json')
    result = {}
    for ds in ('mice','coil20'):
        flow = read(MC/'fsb'/f'{ds}.json')
        old = [r for r in board if r['dataset']==ds]
        group = defaultdict(list)
        values = {}
        for row in old:
            method = row['method']
            ref = read(base/'Feature-Selection-Benchmark/results/external-data'/f'{ds}-{method}.json')
            labels, probs = np.array(ref['y'], dtype=np.int64), np.array(ref['y-hat'])
            assert digest(labels) == row['split']
            assert len(labels)==flow['rows'][1]
            s, auc, ap = score(labels,probs)
            assert abs(auc-ref['auroc'])<1.e-10 and abs(ap-ref['aupr'])<1.e-10
            assert s==row['score']
            values[method]=s
            group[tuple(labels.tolist())].append(method)
        items = [dict(methods=methods, counts=np.bincount(y).tolist(),
                      label_sha256=digest(np.asarray(y,dtype=np.int64)),
                      labels_match_local=digest(np.asarray(y,dtype=np.int64))==flow['split'])
                 for y,methods in group.items()]
        assert len(set(tuple(i['counts']) for i in items))==len(items)>1
        sums = list(values.values())
        result[ds]=dict(groups=items, n=len(sums)+1, flow=flow['score'], baseline_scores=values,
                        rank=1+sum(s>flow['score'] for s in sums),tied=[m for m,s in values.items() if s==flow['score']],
                        best=max(sums),matching=sum(len(i['methods']) for i in items if i['labels_match_local']))
    dump(OUT/'split_audit.json',result)
    for ds,r in result.items():
        print(ds,'group sizes',[len(g['methods']) for g in r['groups']], 'matches', r['matching'],
              'rank',r['rank'],'/',r['n'],'tied',r['tied'],'best',r['best'])


def selection(archive, y, f, idx):
    with np.load(archive) as a:
        cfg=json.loads(str(a['config']))
        assert cfg['penalty']==BASE*f and cfg['seed']==0 and cfg['steps']==[1500,3000,6000]
        assert cfg['batch']==256 and cfg['rho']==.03
        assert str(a['y'])==digest(y)
        assert np.array_equal(a['scores'],np.abs(a['gate'])*a['column_norm'])
        assert np.array_equal(idx,np.argsort(a['scores'])[-round(len(a['scores'])/2):])


def check_rf():
    assert np.__version__=='1.24.4'
    report={}
    for ds in ('isolet','fashion','mnist'):
        folder = OUT/'fsb'/ds
        plan=read(folder/'plan.json')
        assert plan['factors']==[1.,.25,4.] and plan['seed']==51966
        assert plan['trees']==500 and plan['val_trees']==128
        first=read(MC/'fsb'/f'{ds}.json')
        with np.load(folder/'split.npz') as z:
            y=z['labels']
            assert digest(y)==first['training_y']==plan['tr_y']
            tr,va=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=51966)
            assert np.array_equal(z['train'],tr) and np.array_equal(z['val'],va)
        choice=read(folder/'choice.json')
        vals=[]
        for i,f in enumerate(plan['factors']):
            with np.load(folder/f'val-{i}.npz') as q:
                assert np.array_equal(y[va],q['labels'])
                selection(folder/f'fit-{i}.npz',y[tr],f,q['selected'])
                vals.append(score(y[va],q['pred'])[0])
                assert vals[-1]==choice['results'][i]['score'] and choice['results'][i]['factor']==f
        factor=plan['factors'][int(np.argmax(vals))]
        detail=read(folder/'result.json')
        assert detail['factor']==choice['factor']==factor and detail['reuse']==(factor==1.)
        r=detail['result']
        if detail['reuse']:
            assert r==first
        with np.load(MC/'fsb'/f'{ds}.npz' if detail['reuse'] else folder/'test.npz') as q:
            assert digest(q['labels'])==first['split']
            if not detail['reuse']:
                selection(folder/'refit.npz',y,factor,q['selected'])
            m,auc,ap=score(q['labels'],q['pred'])
            assert m==r['score'] and abs(auc-r['auc'])<1.e-10 and abs(ap-r['ap'])<1.e-10
        b=[row['score'] for row in read(REF/'table2.json') if row['dataset']==ds]
        assert 1+sum(v>m for v in b)==r['rank'] and len(b)+1==r['n']
        report[ds]=dict(factor=factor,validation=vals,first=first['score'],previous_rank=first['rank'],
                        score=m, rank=r['rank'], n=r['n'],best=max(b), change=m-first['score'])
        print(ds, report[ds])
    dump(OUT/'rf_summary.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--base',type=Path)
    parser.add_argument('--rf',action='store_true')
    args=parser.parse_args()
    if args.base:
        audit(args.base)
    if args.rf:
        check_rf()
