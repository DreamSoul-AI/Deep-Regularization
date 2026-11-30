"""Recompute the paired tables from portable results without checkpoints."""
from fractions import Fraction
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SIZES = {'xor':2, 'ring':2, 'ring+xor':4, 'ring+xor+sum':6}


def summarize():
    raw = (HERE/'results.jsonl').read_bytes()
    lf = raw.replace(b'\r\n', b'\n')
    receipt = json.loads((HERE/'verification.json').read_text())
    assert receipt['results_sha256'] in {hashlib.sha256(v).hexdigest() for v in (lf,lf.replace(b'\n',b'\r\n'))}
    rows = list(map(json.loads,raw.splitlines()))
    matrix = {(r['dimension'],r['task'],r['fold'],r['arm']):r for r in rows}
    assert len(matrix)==len(rows)==108 and sum(r['source']=='reused' for r in rows)==12
    old = {(r['cell'],r['fold']):r for r in map(json.loads,(HERE.parent/'recipe-ablation-20261130/results.jsonl').read_bytes().splitlines()) if r['arm']=='admm240'}
    table = []
    for p,t in ([(p,t) for p in (128,512) for t in SIZES]+[(2000,'dag')]):
        labels = {'chain':7,'chain_fork':81} if t=='dag' else {'support':SIZES[t]}
        for label,k in labels.items():
            counts = {'off':[], 'on':[]}
            for f in range(6):
                off = matrix[p,t,f,'off']
                for arm in counts:
                    r = matrix[p,t,f,arm]
                    assert r['case_sha256']==off['case_sha256']
                    m = r['metrics'][label]
                    assert m['truth']==off['metrics'][label]['truth'] and len(set(m['truth']))==m['k']==k
                    assert len(set(m['selected']))==len(m['selected'])<=k
                    assert all(0<=j<p for j in m['truth']+m['selected'])
                    hits=len(set(m['truth']) & set(m['selected']))
                    assert m['hits']==hits and m['recall']==hits/k and m['hit_range'][0]<=hits<=m['hit_range'][1]
                    if not m['boundary_tie']:
                        assert m['hit_range']==[hits,hits]
                    if (p,t)==(512,'xor'):
                        source=old['010' if arm=='on' else '000',f]
                        assert r['source']=='reused' and r['checkpoint_sha256']==source['checkpoint_sha256']
                        assert m['selected']==source['metrics']['selected']
                    else:
                        assert r['source']=='new'
                    counts[arm].append(hits)
            sums = {a:sum(v) for a,v in counts.items()}
            table.append(dict(dimension=p,task=t,label=label,k=k,fold_hits=counts,total_hits=sums,
                              recall={a:n/(6*k) for a,n in sums.items()},delta=(sums['on']-sums['off'])/(6*k)))
    macro={}
    for p in (128,512):
        macro[p]={a:float(sum(Fraction(r['total_hits'][a],6*r['k']) for r in table if r['dimension']==p)/4)
                  for a in ('off','on')}
    return dict(table=table,macro=macro,final_boundary_ties=sum(m['boundary_tie'] for r in rows for m in r['metrics'].values()))


if __name__=='__main__':
    print(json.dumps(summarize(),ensure_ascii=False,indent=2))
