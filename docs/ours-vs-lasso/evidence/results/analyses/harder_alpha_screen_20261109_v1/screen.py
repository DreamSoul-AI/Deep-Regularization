"""Saved p512 center feasibility screen; no training or historical edits."""
from pathlib import Path
import sys,json,hashlib,time,collections
import numpy as np
import torch

OUT=Path(__file__).resolve().parent
REPO=OUT.parents[2]
HIST=REPO/'results/ablation/fixed_square_broad_20261003_v1'
FROZEN=REPO/'results/studies/adaptive_alpha_20261108_v1/source_snapshot'
sys.path.insert(0,str(FROZEN));sys.path.insert(0,str(FROZEN/'src'))
from experiments.deep_regularization.adaptive_alpha import choose_alpha

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())

audits={r['name']:r for r in read(HIST/'independent_audit.json')['audits']}
inputs={}; totals={}; replay=[]
for task,k in [('ring',2),('xor',2),('ring+xor',4),('ring+xor+sum',6)]:
    counted=excluded=0
    for instance in (0,1):
        for fold in range(6):
            name=f'{task}_p512_i{instance}_f{fold}'
            path=HIST/'selectors'/name/'epochs.jsonl'
            inputs[str(path)]=sha(path)
            assert inputs[str(path)]==audits[name]['epochs_sha256']
            rows=[json.loads(x) for x in path.read_text().splitlines()]
            old=np.zeros(512,dtype=np.float32)
            for row in rows:
                v=np.array(row['g'],dtype=np.float32)+old
                old=np.array(row['u'],dtype=np.float32)
                a=np.sort(np.abs(v.astype(np.float64)))[::-1]; L=np.linalg.norm(a); R=a.sum()/L
                beta=(L*L-a[0]**2)/(2*(R-1)); B=a[1]*(a[0]+np.linalg.norm(a[:4*k]))/2
                counted+=1;excluded+=int(R>np.sqrt(4*k) and beta>B)
                if fold==0 and row['epoch']==120:
                    for multiplier in (1,2,4):
                        started=time.perf_counter()
                        z,record=choose_alpha(torch.from_numpy(v),k,multiplier)
                        replay.append({'task':task,'instance':instance,'fold':fold,'epoch':120,
                            'k':k,'multiplier':multiplier,'center_sha256':hashlib.sha256(v.tobytes()).hexdigest(),
                            'elapsed_seconds':time.perf_counter()-started,**record})
                        print(task,instance,multiplier,record['alpha'],record['achieved_support'],record['status'],flush=True)
    totals[task]={'centers':counted,'excluded_through_4K_by_float_screen':excluded,
                  'note':'Sufficient-condition screen; a failed condition does not prove attainability.'}
assert all(sha(Path(p))==digest for p,digest in inputs.items())
(OUT/'screen.json').write_text(json.dumps({'historical_root':str(HIST),'historical_audit_sha256':sha(HIST/'independent_audit.json'),
    'controller_sha256':sha(FROZEN/'experiments/deep_regularization/adaptive_alpha.py'),
    'input_hashes':inputs,'screen':totals,'replays':replay,
    'scope':'Historical fixed-C trajectories at a different rho/lr; not predictions for fresh adaptive trajectories. Six folds overlap; two independent instances per task.'},indent=2)+'\n')
