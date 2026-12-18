"""Offline audit of locked gate pilot endpoints. No training or model code imported."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / 'results/studies/fm_gate_energy_20261214'
LOCK = '4e4f644f8b1c7295e7420db544b5424db14450d3cc133ae81e8f45b9e53902e9'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name):
    return json.loads((P/name).read_bytes())


def rebuild(seed, d, k):
    rng = np.random.RandomState(seed)
    x = rng.uniform(size=(1000,512))
    if k == 2:
        y = (x[:,0]>=.5) != (x[:,1]>=.5)
        noise = np.random.default_rng([seed,512,0]).uniform(size=(1000,d-512))
        x = np.concatenate((x, noise), axis=1)
    else:
        radius = np.linalg.norm(x[:, :2]-.5, axis=1)
        y = (np.abs(radius-.35)<=.0704) | ((x[:,2]-.5)*(.5-x[:,3])>=.0337)
    rng.random_sample((1000,512))
    columns = np.arange(d,dtype=np.int32)
    rng.shuffle(columns)
    order = np.random.default_rng(15).permutation(np.arange(167,1000,dtype=np.int64))
    fit = order[128:]
    items = dict(columns=columns, test=np.arange(167,dtype=np.int64), dev=order[:128], fit=fit,
                 x=(x[fit][:,columns]*2-1).astype(np.float32), y=y[fit,None].astype('f4')*2-1)
    h = hashlib.sha256()
    for name, a in sorted(items.items()):
        h.update(repr((name,a.shape,a.dtype.str)).encode('ascii'))
        h.update(a.tobytes())
    return items, h.hexdigest()


def verify_initializer(arr, tag):
    x, y = arr['x'].astype('f8'), arr['y'].astype('f8')
    a = (x-x.mean(0))/x.std(0)
    corr = a.T @ (a*(y-y.mean()))
    np.fill_diagonal(corr, 0)
    q = np.square(corr).sum(1)/len(x)
    med = np.median(q)
    z = (q-med)/max(1e-10, 1.4826*np.median(abs(q-med)))
    init = (1+2*np.clip((z-3)/3,0,1)).astype('f4')
    with np.load(P/f'{tag}_start.npz', allow_pickle=False) as raw:
        np.testing.assert_allclose(q,raw['q'],rtol=1e-10,atol=1e-10)
        np.testing.assert_array_equal(init,raw['gate'])
    return q, init


def weights(tag, arm, d):
    net = torch.load(P/f'{tag}_{arm}.pt',weights_only=True,map_location='cpu')
    assert all(torch.isfinite(v).all() for v in net.values())
    g = net['gate'].numpy()
    w = net['endpoint.0.weight'].numpy().astype(np.float64)
    assert w.shape == (128, 32*d+17) and g.shape == (d,)
    norm = np.sqrt(np.square(w[:,:32*d].reshape(128,d,32)).sum(axis=(0,2)))
    with np.load(P/f'{tag}_{arm}_final.npz',allow_pickle=False) as raw:
        np.testing.assert_array_equal(raw['gate'],g)
        np.testing.assert_allclose(raw['norm'],norm,rtol=1e-5,atol=1e-8)
    return norm*abs(g)


def trace(tag, arm, columns, k):
    """Descriptive only. Keep intermediate ranks out of the endpoint decision."""
    row = {}
    for point, label in [('warm','warm'), ('sparse','admm1500')]:
        with np.load(P/f'{tag}_{arm}_{point}.npz',allow_pickle=False) as raw:
            scores = np.abs(raw['gate'])*raw['norm']
        assert np.isfinite(scores).all()
        order = np.argsort(-scores,kind='stable')
        ranks = np.argsort(columns[order])[:k]+1
        key = arm+'_'+label
        row[key+'_ranks'] = ' '.join(map(str,ranks))
        row[key+'_hits'] = (int((ranks<=k).sum()) if scores[order[k-1]]>scores[order[k]] else 'tie')
    return row


def audit():
    cfg = read('design.json')
    state = read('state.json')
    assert state['status']=='done' and 0<state['elapsed']<=1800
    assert sha(P/'design.json') == state['design'] == (P/'run.lock').read_text().strip() == LOCK
    for table, root in [(cfg['sources'],ROOT),(state['files'],P)]:
        for name, expected in table.items():
            assert sha(root/name)==expected, name
    dev, check = [121901,121902],[121911,121912,121913,121914,121921,121922]
    assert cfg['dev']==dev and cfg['check']==check
    assert state['advance'] == (sum(v['energy']-v['base'] for v in state['dev'].values())>0)
    groups = [('dev',dev)]+([('check',check)] if state['advance'] else [])
    rows = []
    for stage, seeds in groups:
        locked = read(stage+'_locked.json')
        assert set(locked)==set(map(str,seeds))
        for s in seeds:
            d,k = (1024,2) if stage=='dev' else ((2048,2) if s<121920 else (512,4))
            tag = str(s)
            arr, digest = rebuild(s,d,k)
            assert digest == cfg['inputs'][tag]
            cols = arr['columns']
            q, init = verify_initializer(arr,tag)
            record = dict(stage=stage, task='xor' if k==2 else 'ring+xor',dim=d,seed=s,k=k,
                          raised=int((init>1).sum()), raised_true=int(((cols<k)&(init>1)).sum()))
            for arm in ['base','energy','stat']:
                scores = q if arm=='stat' else weights(tag,arm,d)
                order = np.argsort(-scores,kind='stable')
                assert scores[order[k-1]] > scores[order[k]]
                picks = order[:k].tolist()
                assert set(picks)==set(locked[tag][arm])==set(state['endpoints'][tag][arm])
                ranks = np.argsort(cols[order])[:k]+1
                hits = int((ranks<=k).sum())
                assert hits==state[stage][tag][arm]
                record[arm]=hits
                record[arm+'_ranks']=' '.join(map(str,ranks))
                record[arm+'_columns']=' '.join(map(str,cols[picks]))
                if k==4:
                    record[arm+'_ring']=int((ranks[:2]<=k).sum())
                    record[arm+'_xor']=int((ranks[2:]<=k).sum())
                if arm!='stat':
                    record.update(trace(tag,arm,cols,k))
            rows.append(record)
    assert state['steps']==19500*len(rows)
    assert len(state['files'])==9*len(rows)+len(groups)
    return rows


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Checks required')
    torch.set_num_threads(1)
    rows = audit()
    fields = list(dict.fromkeys(key for r in rows for key in r))
    import io
    buf=io.StringIO(newline='')
    w = csv.DictWriter(buf,fieldnames=fields,lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    payload = buf.getvalue().encode('utf8')
    target=P/'paired.csv'
    if target.exists():
        assert target.read_bytes()==payload
    else:
        with target.open('xb') as f:
            f.write(payload)
    print(buf.getvalue())
    print('Verified', len(rows)*2, 'models. Table SHA256:',sha(target))
