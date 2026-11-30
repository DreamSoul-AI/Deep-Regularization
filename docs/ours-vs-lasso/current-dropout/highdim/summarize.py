"""Recalculate high-dimensional recovery from paired selections; standard library."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def summarize():
    raw = (HERE/'results.jsonl').read_bytes()
    receipt = json.loads((HERE/'verification.json').read_bytes())
    lf = raw.replace(b'\r\n',b'\n')
    assert receipt['results_sha256'] in {hashlib.sha256(v).hexdigest() for v in (lf,lf.replace(b'\n',b'\r\n'))}
    rows = [json.loads(line) for line in raw.splitlines()]
    index = {(r['dimension'],r['task'],r['arm'],r['fold']):r for r in rows}
    assert len(index)==len(rows)==receipt['fits']==96
    table, macro, ties = [], {}, 0
    for dim in (1024,2048):
        for task,k in [('xor',2),('ring',2),('ring+xor',4),('ring+xor+sum',6)]:
            counts = {'off':[], 'on':[]}
            for f in range(6):
                control = index[dim,task,'off',f]
                for arm in counts:
                    row = index[dim,task,arm,f]
                    m = row['metrics']['support']
                    assert row['case_sha256']==control['case_sha256'] and row['source']=='new'
                    assert m['truth']==control['metrics']['support']['truth'] and len(set(m['truth']))==m['k']==k
                    assert len(set(m['selected']))==len(m['selected'])<=k
                    assert all(0<=j<dim for j in m['selected']+m['truth'])
                    h = len(set(m['selected']) & set(m['truth']))
                    assert h==m['hits'] and h/k==m['recall'] and m['hit_range'][0]<=h<=m['hit_range'][1]
                    ties += m['boundary_tie']
                    counts[arm].append(h)
            recall={a:sum(h)/(6*k) for a,h in counts.items()}
            table.append(dict(dimension=dim,task=task,k=k,fold_hits=counts,recall=recall,
                              delta=(sum(counts['on'])-sum(counts['off']))/(6*k)))
        macro[dim]={arm:sum(r['recall'][arm] for r in table if r['dimension']==dim)/4 for arm in ('off','on')}
    assert ties==receipt['boundary_ties']
    return dict(table=table,macro=macro,boundary_ties=ties)


if __name__=='__main__':
    print(json.dumps(summarize(),indent=2))
