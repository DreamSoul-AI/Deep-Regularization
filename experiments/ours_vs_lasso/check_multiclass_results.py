"""Independently reproduce metrics from stored scores, class predictions and split indices."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize

ROOT = Path('docs/ours-vs-lasso/multiclass')
REF = ROOT.parent/'binary-main'
FS = ['har','isolet','fashion','mnist','mice','coil20']
NAMES = dict(aloi='AL',covtype='CO',eye='EY',gesture='GE',helena='HE',jannis='JA',otto='OT')
KINDS = ['random_feats','corrupted_feats','secondorder_feats']


def read(p):
    return json.loads(p.read_bytes())


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def check_selector(stem,r,sel):
    d = r.get('dimension',r.get('d'))
    k = r['k']
    assert len(sel)==len(np.unique(sel))==k and sel.min()>=0 and sel.max()<d
    cfg=r['selector']
    assert cfg['classes']==list(range(r['classes'])) and cfg['seed']==0
    assert cfg['steps']==[1500,3000,6000] and cfg['batch']==256 and cfg['rho']==.03
    assert cfg['penalty']==0.021935347467660904 and cfg['prox_interval']==32
    assert np.isfinite(cfg['final_losses']).all()
    with np.load(stem.parent/(stem.name+'-selector.npz')) as z:
        meta=json.loads(str(z['meta']))
        assert all(r[key]==value for key,value in meta.items())
        assert json.loads(str(z['config']))==cfg
        scores=z['scores']
        assert scores.shape==(d,) and np.ptp(scores)>0 and np.isfinite(scores).all()
        assert np.array_equal(scores,np.abs(z['gate'])*z['column_norm'])
        assert np.isfinite(z['z']).all() and np.isfinite(z['dual']).all()
        mask=np.ones(d,bool)
        mask[sel]=False
        assert scores[sel].min()>=scores[mask].max()
        assert np.all(np.diff(scores[sel])>=0) if 'trees' in r else np.all(np.diff(scores[sel])<=0)


def score(y,probs):
    assert probs.shape[0]==len(y) and np.allclose(probs.sum(1),1)
    assert np.all(probs>=0) and np.all(probs<=1)
    target=label_binarize(y,classes=np.arange(probs.shape[1]))
    auc=roc_auc_score(target,probs,average='macro')
    ap=average_precision_score(target,probs,average='macro')
    return float(np.sqrt(np.float32(auc)*np.float32(ap))),float(auc),float(ap)


def fsb(base,partial):
    board=read(REF/'table2.json')
    rows=[]
    for ds in FS:
        stem=ROOT/'fsb'/ds
        if partial and not stem.with_suffix('.json').exists():
            continue
        r=read(stem.with_suffix('.json'))
        assert r['dataset']==ds and r['k']==round(r['dimension']/2)
        assert r['rf_seed']==51966 and r['trees']==500
        with np.load(stem.with_suffix('.npz')) as z:
            check_selector(stem,r,z['selected'])
            y,p=z['labels'],z['pred']
            assert digest(y.astype(np.int64))==r['split']
            assert p.shape==(r['rows'][1],r['classes'])
            s,auc,ap=score(y,p)
            assert s==r['score'] and abs(auc-r['auc'])<1.e-12 and abs(ap-r['ap'])<1.e-12
            if ds in ('mice','coil20'):
                tr,te=train_test_split(np.arange(sum(r['rows'])),test_size=.3,random_state=51966)
                assert np.array_equal(z['train'],tr) and np.array_equal(z['test'],te)
                assert 'rank' not in r and not r['original']
                rows.append(r)
                continue
        old=[row for row in board if row['dataset']==ds]
        assert all(row['split']==r['split'] for row in old)
        if base:
            for row in old:
                q=read(base/'Feature-Selection-Benchmark/results/external-data'/f"{ds}-{row['method']}.json")
                assert np.array_equal(y,q['y'])
                assert abs(score(y,np.array(q['y-hat']))[0]-row['score'])<1.e-7
        assert r['n']==len(old)+1 and r['rank']==1+sum(row['score']>s for row in old)
        assert r['best']==max(row['score'] for row in old) and r['original']
        rows.append(r)
    return rows


def neurips(partial):
    records=[]
    refs=read(REF/'published.json')
    manifests=read(ROOT/'inputs.json')
    for name,code in NAMES.items():
        folder=ROOT/'neurips23'/name
        if partial and not (folder/'split.npz').exists():
            continue
        with np.load(folder/'split.npz') as a:
            labels=a['labels']
            fold,te=train_test_split(np.arange(len(labels)),test_size=.2,random_state=0,stratify=labels)
            tr,va=train_test_split(fold,test_size=.15/.8,random_state=0,stratify=labels[fold])
            assert all(np.array_equal(a[k],v) for k,v in [('train',tr),('val',va),('test',te)])
        for table,kind in enumerate(KINDS,1):
            for pct in (50,75):
                stem=folder/f'{kind}-{pct}'
                if partial and not stem.with_suffix('.json').exists():
                    continue
                r=read(stem.with_suffix('.json'))
                expected=manifests[name]
                assert (r['raw'],r['y'],r['train'])==(expected['raw'],expected['labels'],
                                                      expected['inputs'][stem.name])
                assert (r['dataset'],r['kind'],r['fraction'])==(name,kind,pct/100)
                assert r['d']==r['k']*(2 if pct==50 else 4) and r['y']==digest(labels)
                assert r['rows']==dict(train=len(tr),val=len(va),test=len(te))
                assert r['classes']==len(np.unique(labels)) and r['mlp_seed']==1
                assert r['mlp']['d_layers']==[100,100] and r['mlp']['dropout']==.1
                assert r['upstream']=='a02a7ee6989549738ec5924ec006839007342771'
                h=r['validation']
                assert len(h)==r['epochs'] and np.argmax(h)+1==r['best_epoch'] and max(h)==r['val_acc']
                assert len(h)==200 or len(h)-r['best_epoch']==21
                with np.load(stem.with_suffix('.npz')) as z:
                    sel=z['selected']
                    check_selector(stem,r,sel)
                    assert int((sel<r['k']).sum())==r['original_selected']
                    for part,ix,key in [('val',va,'val_acc'),('test',te,'accuracy')]:
                        pred=z[f'{part}_pred']
                        assert pred.shape==(len(ix),) and pred.min()>=0 and pred.max()<r['classes']
                        assert np.mean(labels[ix]==pred)==r[key]
                comparison={row['method']:row['values'][code] for row in refs
                            if row['table']==table and row['pct']==pct and row['method'].endswith(' + MLP')
                            and row['values'].get(code) is not None}
                flex=next((row['values'][code] for row in refs if row['table']==7 and row['pct']==pct
                           and row['method']=='LassoFlexNet'),None) if table==1 else None
                records.append(dict(dataset=name,kind=kind,pct=pct,accuracy=r['accuracy'],
                                    original_selected=r['original_selected'],k=r['k'],classes=r['classes'],
                                    no_fs=comparison['No FS + MLP'],best=max(comparison.values()),
                                    best_method=max(comparison,key=comparison.get),lassoflexnet=flex,
                                    ref_rank=1+sum(v>r['accuracy'] for v in comparison.values()),
                                    ref_n=len(comparison)+1,reference=comparison))
    return records


def run(base,partial):
    a=fsb(base,partial)
    b=neurips(partial)
    n=sum(r.get('n',1)-1 for r in a)
    print('RF tasks',len(a),'aligned baseline rows',n,'upstream predictions replayed',bool(base))
    print('MLP cases',len(b),'above published no-FS',sum(r['accuracy']>r['no_fs'] for r in b))
    if not partial:
        assert len(a)==6 and len(b)==42 and n==79
        report=dict(fsb=a,neurips23=b)
        (ROOT/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--base',type=Path)
    parser.add_argument('--partial',action='store_true')
    args=parser.parse_args()
    run(args.base,args.partial)
