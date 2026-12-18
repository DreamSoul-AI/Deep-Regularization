"""Fit rows for the mlp_50 comparison. Pass x, y to current_method.fit_current.

The 512-column XOR/Ring protocol uses source order even though the benchmark
records a permutation. Wider matrices append noise using ranking_seed_sweep.
The optional permutation is an explicit paired control, never chosen by score.
"""
import numpy as np


def fold_inputs(task, seed, fold, dimension=512, *, permute=False):
    if task not in ("xor","ring","ring+xor") or dimension < 512 or fold not in range(6):
        raise ValueError("Expected XOR, Ring or Ring+XOR, dimension >= 512 and fold 0..5")
    r=np.random.RandomState(seed)
    x=r.rand(1000,512)
    if task=="xor":
        y=(x[:,0]-.5)*(.5-x[:,1])>=0
    else:
        dist=np.abs(np.sqrt((x[:,0]-.5)**2+(x[:,1]-.5)**2)-.35)
        if task=="ring":
            y=dist<=.1151
        else:
            y=(dist<=.0704)|((x[:,2]-.5)*(.5-x[:,3])>=.0337)
    r.rand(1000,512)  # Preserve the benchmark knockoff draw before the fold permutations.
    if dimension>512:
        task_id=("xor","ring","ring+xor").index(task)
        extra=np.random.default_rng([seed,512,task_id]).random((1000,dimension-512))
        x=np.column_stack((x,extra))
    for _ in range(fold+1):
        recorded=r.permutation(dimension).astype(np.int32)
    columns=recorded if permute else np.arange(dimension,dtype=np.int32)
    test=np.array_split(np.arange(1000,dtype=np.int64),6)[fold]
    train=np.delete(np.arange(1000,dtype=np.int64),test)
    order=np.random.default_rng(15).permutation(train)
    fit,dev=order[128:],order[:128]
    x=(2*x-1).astype(np.float32)
    return dict(x=np.ascontiguousarray(x[fit][:,columns]),
                y=(2*y[fit,None].astype(np.float32)-1),columns=columns,
                fit=fit,dev=dev,test=test)
