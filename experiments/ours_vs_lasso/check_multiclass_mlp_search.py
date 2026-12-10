"""Recompute the fixed and validation-selected paired results without fitting models."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from check_multiclass_results import KINDS, NAMES, ROOT as MC, digest, read

ROOT = MC/'paired'
SEARCH = ROOT/'search'
SIDES = ('full','flow')


def check_val(result, pred, labels, classes):
    assert pred.shape == labels.shape and pred.dtype.kind in 'iu'
    assert pred.min()>=0 and pred.max()<classes
    trace = result['validation']
    assert len(trace) == result['epochs'] <= 200
    assert max(trace) == result['val_acc'] == np.mean(pred==labels)
    assert int(np.argmax(trace))+1 == result['best_epoch']
    assert len(trace)==200 or len(trace)-result['best_epoch']==21
    assert all(0<=t<=1 for t in trace)


def test_acc(pred,target,classes):
    assert pred.shape==target.shape and pred.dtype.kind in 'iu'
    assert pred.min()>=0 and pred.max()<classes
    return float(np.mean(pred==target))


def original(ds, tag, folders, ref, val, test):
    records = {s:read(folder/ds/f'{tag}.json') for s,folder in folders.items()}
    r = records['flow']
    assert r['train']==ref['inputs'][tag] and r['raw']==ref['raw'] and r['y']==ref['labels']
    assert r['dataset']==ds and tag==r['kind']+'-'+str(round(r['fraction']*100))
    assert r['d']==int(r['k']/(1-r['fraction']))
    assert r['mlp_seed']==1 and r['mlp']['d_layers']==[100,100] and r['hyp']['lr']==.001
    for key in ['dataset','kind','fraction','train','raw','y','d','classes','rows','mlp','hyp','mlp_seed',
                'normalization','mlp_graph','upstream']:
        assert r[key]==records['full'][key]
    for side, folder in folders.items():
        rec = records[side]
        with np.load(folder/ds/f'{tag}.npz') as z:
            check_val(rec,z['val_pred'],val,r['classes'])
            assert test_acc(z['test_pred'],test,r['classes'])==rec['accuracy']
            if side=='flow':
                cols = z['selected']
                assert len(set(cols))==len(cols)==r['k']
    return records,cols


def check_case(folder, records, cols, plan, val, test):
    r=records['flow']
    ledger=folder/'trials.json'
    rec = read(ledger)
    lock = read(folder/'lock.json')
    assert rec['train']==r['train'] and lock['sha256']==hashlib.sha256(ledger.read_bytes()).hexdigest()
    result = read(folder/'result.json')
    assert result['winners']==lock['winners'] and result['dataset']==r['dataset'] and result['case']==folder.name
    assert r['selector']['penalty']==plan['base_C']
    with np.load(folder/'weak.npz') as w:
        cfg=json.loads(str(w['config']))
        assert str(w['train'])==r['train'] and cfg['penalty']==plan['base_C']*.25
        for k in ('seed','classes','encoding','batch','steps','rho','prox_interval'):
            assert cfg[k]==r['selector'][k]
        assert np.isfinite(w['scores']).all() and np.isfinite(cfg['final_losses']).all()
        assert np.array_equal(w['scores'],np.abs(w['gate'])*w['column_norm'])
        assert w['scores'].shape==(r['d'],)
        weak=w['scores']
    with np.load(folder/'test.npz') as best:
        selected=best['selected']
        assert len(set(selected))==len(selected)==r['k'] and selected.min()>=0 and selected.max()<r['d']
        mult = plan['candidates'][lock['winners']['flow']]['flow_C']
        if mult==1.:
            assert np.array_equal(cols,selected)
        else:
            other=np.ones(r['d'],bool)
            other[selected]=False
            assert mult==.25 and weak[selected].min()>=weak[other].max() and (np.diff(weak[selected])<=0).all()
        change={}
        for side in SIDES:
            rows=rec['trials'][side]
            assert len(rows)==5 and all(records[side][k]==v for k,v in rows[0].items())
            for i,row in enumerate(rows[1:],1):
                with np.load(folder/f'{side}-{i}.npz') as z:
                    assert z.files==['val_pred']
                    check_val(row,z['val_pred'],val,r['classes'])
            winner = int(np.argmax([row['val_acc'] for row in rows]))
            assert winner==lock['winners'][side]
            change[side+'_id']=winner
            change[side+'_val']=rows[winner]['val_acc']
            change[side+'_tuned']=test_acc(best[side],test,r['classes'])
            assert change[side+'_tuned']==result['accuracy'][side]
            if winner==0:
                assert change[side+'_tuned']==records[side]['accuracy']
        return dict(**change, C_multiplier=mult, selected_original=int((selected<r['k']).sum()))


def rows():
    inputs = read(MC/'inputs.json')
    ref = read(MC/'summary.json')['neurips23']
    plan=read(SEARCH/'plan.json')
    assert plan['seed']==1 and plan['selector_seed']==0 and plan['arms']==list(SIDES)
    assert [c['flow_C'] for c in plan['candidates']]==[1.,1.,1.,.25,.25]
    archive=dict(full=ROOT/'full',flow=MC/'neurips23')
    checked=[]
    for ds in NAMES:
        with np.load(MC/'neurips23'/ds/'split.npz') as z:
            y=z['labels']
            fold,te=train_test_split(np.arange(len(y)),test_size=.2,random_state=0,stratify=y)
            tr,va=train_test_split(fold,test_size=.15/.8,random_state=0,stratify=y[fold])
            assert all(np.array_equal(z[k],v) for k,v in [('train',tr),('val',va),('test',te)])
            assert digest(y)==inputs[ds]['labels']
        for kind in KINDS:
            for pct in (50,75):
                tag=f'{kind}-{pct}'
                if not (archive['full']/ds/f'{tag}.json').exists():
                    continue
                records,cols=original(ds,tag,archive,inputs[ds],y[va],y[te])
                claim=next(r for r in ref if (r['dataset'],r['kind'],r['pct'])==(ds,kind,pct))
                assert claim['accuracy']==records['flow']['accuracy']
                row=dict(dataset=ds,case=tag,kind=kind,pct=pct,flow=claim['accuracy'],
                         full=records['full']['accuracy'],paper_full=claim['no_fs'],paper_best=claim['best'],
                         paper_lfn=claim['lassoflexnet'],classes=claim['classes'],k=claim['k'])
                folder=SEARCH/ds/tag
                if (folder/'result.json').exists():
                    row.update(check_case(folder,records,cols,plan,y[va],y[te]))
                checked.append(row)
    return checked


def stats(records,suffix=''):
    q=[r for r in records if 'flow'+suffix in r]
    if not q:
        return None
    a,b=(np.array([r[side+suffix] for r in q]) for side in ('flow','full'))
    return dict(n=len(a),flow=float(a.mean()),full=float(b.mean()),gap_pp=float(100*(a-b).mean()),
                wins=int((a>b).sum()),ties=int((a==b).sum()),losses=int((a<b).sum()))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--partial',action='store_true')
    args=parser.parse_args()
    verified=rows()
    fixed=stats(verified)
    tuned=stats(verified,'_tuned')
    print('Default',fixed)
    print('Selected',tuned)
    if not args.partial:
        assert len(verified)==42 and tuned['n']==42
        (ROOT/'mlp_summary.json').write_text(json.dumps(dict(fixed=fixed,tuned=tuned,rows=verified),
                                            indent=2,allow_nan=False)+'\n',encoding='utf8')
