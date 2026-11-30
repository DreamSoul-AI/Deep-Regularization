"""Full-width random-input software timing, separate from scientific results."""
import argparse
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
for path in (ROOT,ROOT/'src'):sys.path.insert(0,str(path))
import numpy as np
from experiments.deep_regularization import xor_structural_study as study
from experiments.deep_regularization import xor_structural_worker as worker
from experiments.deep_regularization.round2_data import make_arrays

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);args=ap.parse_args()
    root=args.root.resolve()
    if not root.is_relative_to(ROOT/'.runtime') or root.exists():raise ValueError('Use a new local software timing directory')
    root.mkdir(parents=True)
    rng=np.random.RandomState(891023)
    # Random labels; no XOR function or scientific-support-dependent decision.
    arrays=make_arrays(rng.rand(1000,512),rng.randint(0,2,1000),stage='skip',split_seed=891024,validation_seed=891025,permutation_seed=891026)
    path=root/'random_input.npz';np.savez_compressed(path,**arrays)
    item=dict(instance=1,input=path.name,input_sha256=study.common.sha(path),init_seed=891027,sampler_seed=891028)
    rows=[]
    for j in study.jobs_from_records([item]):
        original=j['epochs'];j.update(epochs=30,updates=300,dense_epochs=6,epochs_per_point=2,
            lambdas=np.geomspace(3.2768,3.2768*1.02**394,12).tolist())
        started=time.perf_counter();worker.run_job(path,root/j['arm'],j,time.time()+300)
        seconds=time.perf_counter()-started
        # Amortize only actual epoch time; include a separate per-worker startup/audit allowance.
        train_seconds=study.base.read(root/j['arm']/'result.json')['elapsed_seconds']
        estimate=train_seconds/j['epochs']*original
        rows.append(dict(arm=j['arm'],software_epochs=j['epochs'],measured_seconds=seconds,
                         worker_seconds=train_seconds,full_fit_estimate_seconds=estimate))
        study.write_json(root/'progress.json',dict(status='timing',completed_arms=len(rows),rows=rows))
        print(json.dumps(dict(arm=j['arm'],seconds=round(seconds,2),full_fit_estimate=round(estimate,1))),flush=True)
    nominal=2*sum(r['full_fit_estimate_seconds'] for r in rows)
    estimate=nominal*1.2+50*30+600
    out=dict(status='passed' if estimate<=42600 else 'over_budget',
        kind='software-only; random full-dimensional inputs and random labels',
        rows=rows,nominal_training_seconds=nominal,margin=1.2,startup_audit_seconds=1500,report_seconds=600,
        estimated_total_seconds_with_reserve=estimate,
        source_hashes={p.name:study.common.sha(p) for p in (ROOT/'experiments/deep_regularization').glob('xor_structural*.py')})
    study.write_json(root/'timing.json',out);print(json.dumps({k:v for k,v in out.items() if k not in ('rows','source_hashes')}),flush=True)

if __name__=='__main__':main()
