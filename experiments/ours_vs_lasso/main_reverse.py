"""Use a freed CPU slot for untouched folds at the end of a running grid."""
import argparse
from functools import partial
from pathlib import Path
import sys
import torch
from main_synthetic import cases, baseline, TASKS, OUT

p = argparse.ArgumentParser()
p.add_argument('--benchmark', type=Path, required=True)
p.add_argument('--method', choices=['fsnet','lassonet','attributions','deeppink'], required=True)
p.add_argument('--lane',type=int,default=0)
p.add_argument('--lanes',type=int,default=1)
args = p.parse_args()
assert 0 <= args.lane < args.lanes
sys.path.insert(0,str(args.benchmark.resolve()))
from src import core, data
torch.set_num_threads(1)
if args.method == 'lassonet':
    import lassonet
    lassonet.LassoNetClassifier = partial(lassonet.LassoNetClassifier, device='cpu')

marker = 'ShapleyValueSampling' if args.method == 'attributions' else args.method
groups = [(d, task) for d in [128,256,1024,2048] for task in TASKS]
for idx in reversed(range(len(groups))):
    if idx % args.lanes != args.lane:
        continue
    d, task = groups[idx]
    for fold in reversed(range(6)):
        paths = [OUT/marker/f'0-{dim}-{t}-{f}.npz' for dim,t in groups for f in range(6)]
        position = idx*6+fold
        if paths[position].exists():
            continue
        # The forward process never skips an unfinished earlier fold. Leave room
        # for it and the current fit without sharing the same score file.
        if sum(not q.exists() for q in paths[:position]) < 6:
            print('Forward process will finish the remaining folds.',flush=True)
            sys.exit(0)
        for meta, batch in cases(data, task, d):
            if meta['fold']==fold:
                baseline(core,args.method,meta,batch)
                break
