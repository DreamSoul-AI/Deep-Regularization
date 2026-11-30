"""Random-label full-width timing of every new numerical configuration."""
import argparse
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
for path in (ROOT,ROOT/'src'):sys.path.insert(0,str(path))
import numpy as np
from experiments.deep_regularization import xor_mechanism_study as s
from experiments.deep_regularization import xor_mechanism_worker as w
from experiments.deep_regularization.round2_data import make_arrays


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);args=ap.parse_args()
    root=args.root.resolve()
    if not root.is_relative_to(ROOT/'.runtime') or root.exists():raise ValueError('New local software timing folder required')
    root.mkdir(parents=True);rng=np.random.RandomState(892411)
    arrays=make_arrays(rng.rand(1000,512),rng.randint(0,2,1000),stage='skip',split_seed=892412,validation_seed=892413,permutation_seed=892414)
    path=root/'random.npz';np.savez_compressed(path,**arrays)
    r=dict(instance=1,dataset=1,replicate=1,cohort='development',input=path.name,input_sha256=s.common.sha(path),init_seed=892415,sampler_seed=892416)
    jobs=s.stage1_jobs([r])+s.second_jobs([r],dict(branch='lassonet',candidate='L_ratio_center'))
    jobs+=s.withdrawal_jobs([r],dict(branch='lassonet',candidate='L_ratio_one_affine_adam_square',withdrawal='L_delivery_withdrawal'),jobs)
    rows=[];estimates={}
    for j in jobs:
        j.update(epochs=30,updates=300,dense_epochs=6,epochs_per_point=2,lambdas=np.geomspace(3.2768,3.2768*1.02**394,12).tolist())
        times=[];original_write=w.old.write_json
        def capture(path,value):
            if Path(path).name=='run_status.json' and value.get('status')=='running':
                times.append(value['elapsed_seconds'])
            return original_write(path,value)
        w.old.write_json=capture
        start=time.perf_counter()
        try:w.run_job(path,root/j['arm'],j,time.time()+600)
        finally:w.old.write_json=original_write
        seconds=time.perf_counter()-start
        result=s.base.read(root/j['arm']/'result.json')
        if len(times)!=30:raise ValueError('Incomplete epoch timing')
        training=times[-1]-times[0]
        # Amortize training only; preserve startup/final audit overhead once.
        full=training/29*2400+max(15.,seconds-training)
        key='ratio_descent' if j['joint_algorithm']=='ratio_descent' else 'lasso_split' if j['method']=='lassonet' and j['delivery']=='scalar_split' else 'lasso_native' if j['method']=='lassonet' else 'current'
        estimates[key]=max(estimates.get(key,0),full)
        rows.append(dict(arm=j['arm'],measured_seconds=seconds,epoch_elapsed_seconds=times,
                         full_fit_seconds=full,category=key))
        s.write_json(root/'progress.json',dict(rows=rows,estimates=estimates));print(j['arm'],round(seconds,2),round(full,1),flush=True)
    first=sum(s.fit_estimate(j,dict(timing=dict(estimates=estimates))) for j in s.stage1_jobs(s.development_records()))
    payload=dict(status='passed' if first+900<42600 else 'over_budget',kind='Random labels only; no scientific outcomes',
                 rows=rows,estimates=estimates,stage1_seconds_with_reserve=first+900,source_hashes=s.numerical_hashes())
    s.write_json(root/'timing.json',payload);print('Stage1 estimate with reserve',round(first+900),flush=True)


if __name__=='__main__':main()
