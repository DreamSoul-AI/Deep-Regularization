"""Read-only recovery audit. Regenerate the matrices and permutations only, never fit a selector."""
from pathlib import Path
import csv
import contextlib
import hashlib
import io
import json
import statistics
import sys

import numpy as np
from sklearn.model_selection import KFold

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'Feature-Selection-Benchmark'))
from src.data import generate_dataset

WIDTH=ROOT/'results/analyses/fsb_widths_20261217'
PRIOR=ROOT/'docs/ours-vs-lasso/flow-dimension-dag'
OUT=ROOT/'results/analyses/fsb_paired_audit_20261218'
GROUPS={'xor':['xor'],'ring':['ring'],'ring+xor':['ring','xor'],'ring+xor+sum':['ring','xor','sum']}


def load(f):
    return list(csv.DictReader(f.read_text(encoding='utf8').splitlines()))


def digest(**items):
    h=hashlib.sha256()
    for key,a in sorted(items.items()):
        h.update(repr((key,a.shape,a.dtype.str)).encode('ascii'))
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def write(name,records):
    target=OUT/name
    text=io.StringIO()
    writer=csv.DictWriter(text,fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
    if target.exists():
        assert target.read_bytes()==text.getvalue().encode()
    else:
        target.write_bytes(text.getvalue().encode())


def run(archive):
    OUT.mkdir(exist_ok=True)
    for name in ['folds.csv','cells.csv']:
        assert hashlib.sha256((WIDTH/name).read_bytes()).hexdigest()==json.loads((WIDTH/'verified.json').read_bytes())['files'][name]
    records={(r['name'],r['method']):r for r in load(WIDTH/'folds.csv') if r['method'] in ('chosen','rf')}
    assert len(records)==240
    original={(r['case'],r['method']):r for r in json.loads(archive.read_bytes()) if r['method'] in ('chosen','rf')}
    old={(r['task'],int(r['dimension']),int(r['fold'])):r for r in load(PRIOR/'fold_metrics.csv') if r['source']=='local'}
    points={(r['task'],int(r['dimension']),r['method']):float(r['mean_recall_percent'])
            for r in load(PRIOR/'dimension_points.csv') if r['method'] in ('flow','rf')}
    rows=[]
    summary=[]
    for task,groups in GROUPS.items():
        k=len(groups)*2
        for d in (128,256,512,1024,2048):
            np.random.seed(0)
            with contextlib.redirect_stdout(io.StringIO()):
                x,_,y=generate_dataset(task,1000,d)
            x=2*x-1
            for fold,(train,test) in enumerate(KFold(6).split(x)):
                perm=np.random.permutation(d)
                case=digest(x=x,y=y,train=train,test=test,permutation=perm)
                truth=set(np.flatnonzero(perm<k).tolist())
                row=dict(task=task,d=d,fold=fold,k=k,case=case,training=len(train))
                for m,code in [('chosen','flow'),('rf','rf')]:
                    r=records[f'{task}-{d}-{fold}',m]
                    b=original[case,m]
                    assert r['case']==case and b['task']==task and b['fold']==fold
                    assert r['status']=='accepted' and truth==set(map(int,r['truth'].split()))==set(b['support'])
                    selected=list(map(int,r['top'].split()))
                    assert b['top']==selected and len(set(selected))==len(selected)==k
                    cols=perm[selected].tolist()
                    hits=sum(j<k for j in cols)
                    assert hits==int(r['hits'])==b['hits'] and hits/k==float(r['recall'])
                    assert float(r['low'])==float(r['high'])==float(r['recall'])
                    row.update({code+'_hits':hits,code+'_selected':str(cols),code+'_seed':b['seed'],code+'_source':b['source']})
                    for j,g in enumerate(groups):
                        row[code+'_'+g]=sum(2*j<=a<2*j+2 for a in cols)
                    if code=='flow':
                        row['factor']=b['factor']
                        row['penalty']=b['config']['penalty']
                row['diff_pp']=100*(row['flow_hits']-row['rf_hits'])/k
                earlier=old.get((task,d,fold))
                if earlier:
                    row['dec04_hits_separate']=int(earlier['hits'])
                    assert sum(a<k for a in json.loads(earlier['selected_original']))==int(earlier['hits'])
                rows.append(row)
            block=rows[-6:]
            z=dict(task=task,d=d,k=k,factor=block[0]['factor'])
            assert all(t['factor']==z['factor'] for t in block)
            for code in ('flow','rf'):
                hits=[r[code+'_hits'] for r in block]
                z[code+'_folds']=' '.join(map(str,hits))
                z[code+'_mean']=100*sum(hits)/(k*6)
                z[code+'_sd']=100*statistics.stdev(hits)/k
                z[code+'_full']=hits.count(k)
                for g in groups:
                    z[code+'_'+g]=sum(r[code+'_'+g] for r in block)
                z[code+'_historical_pct']=points[task,d,code]
            if all('dec04_hits_separate' in r for r in block):
                assert abs(sum(r['dec04_hits_separate'] for r in block)*100/(6*k)-z['flow_historical_pct'])<1e-7
            z['delta_pp']=z['flow_mean']-z['rf_mean']
            z['won']=sum(r['diff_pp']>0 for r in block)
            z['tied']=sum(r['diff_pp']==0 for r in block)
            z['lost']=6-z['won']-z['tied']
            summary.append(z)
    for group in (rows,summary):
        fields=dict.fromkeys(dict.fromkeys(key for r in group for key in r),'')
        for i,r in enumerate(group):
            group[i]={**fields,**r}
    assert len(summary)==20 and len(rows)==120
    write('pairs.csv',rows)
    write('by_width.csv',summary)
    print('Verified',len(rows),'paired cases,',len(original),'records, 0 ambiguous recovery boundaries')


if __name__=='__main__':
    run(Path(sys.argv[1]))
