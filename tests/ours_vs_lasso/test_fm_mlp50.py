import os
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.ours_vs_lasso import fm_mlp50 as m


def test_original_order_and_all_splits():
    for task in ("xor","ring","ring+xor"):
        for fold in (0,4,5):
            a=m.inputs.fold_inputs(task,37,fold)
            b=m.inputs.fold_inputs(task,37,fold,permute=True)
            assert np.array_equal(a["columns"],np.arange(512))
            assert np.array_equal(a["x"][:,b["columns"]],b["x"])
            assert np.array_equal(a["y"],b["y"])
            assert len(a["fit"]) in (705,706)
            assert len(np.unique(np.r_[a["fit"],a["dev"],a["test"]]))==1000
            assert len(a["dev"])==128


def test_noise_extension_and_rng():
    state=np.random.get_state()
    low=m.inputs.fold_inputs("xor",31,0)
    high=m.inputs.fold_inputs("xor",31,0,1024)
    assert np.array_equal(low["y"],high["y"])
    assert np.array_equal(low["x"],high["x"][:,:512])
    assert np.array_equal(state[1],np.random.get_state()[1])
    assert state[2:]==np.random.get_state()[2:]


def test_columns_equivariant_and_median_zero():
    x=m.inputs.fold_inputs("xor",34,0)["x"]
    y=m.transform(x)
    assert y.dtype==np.float32 and (abs(y)<=1).all()
    assert np.array_equal(y[:,::-1],m.transform(x[:,::-1]))
    assert np.all(np.median(y,axis=0)==0)


def test_no_duplicate_cases_or_jobs():
    assert len(list(m.cases()))==18
    assert len(set(m.jobs()))==len(list(m.jobs()))==60
    assert sum(arm=="upstream" for _,arm in m.jobs())==6


@pytest.mark.skipif(not os.getenv("MLP50_SOURCE"),reason="Needs pinned upstream sources")
def test_original_reference_inputs():
    src=m.audited_sources(Path(os.environ["MLP50_SOURCE"]))
    assert m.check_data(src,m.upstream(src))==dict(mlp50=36,paired1024=6,prospective=18)


@pytest.mark.skipif(not os.getenv("MLP50_SOURCE") or not torch.cuda.is_available(),reason="Needs reference + CUDA")
def test_gpu_parity_and_scoped_changes(monkeypatch):
    src=m.audited_sources(Path(os.environ["MLP50_SOURCE"]))
    ns=m.upstream(src)
    ns.update(X_STEPS=7,WARMUP=11,STEPS_PER_CANDIDATE=69,BUDGET=80,DIMENSION=13)
    for key,val in (("X_STEPS",7),("WARMUP_STEPS",11),("ADMM_STEPS",69)):
        monkeypatch.setattr(m.flow,key,val)
    r=np.random.default_rng(1)
    data=dict(x=r.uniform(-1,1,(41,13)).astype("f4"),y=(r.integers(2,size=(41,1))*2-1).astype("f4"))
    original=m.flow.pretrain_x
    states={arm:m.estimate(ns,data,arm) for arm in ("upstream",*m.ARMS)}
    assert m.flow.pretrain_x is original
    assert m.util.digest(states["upstream"]["model"])==m.util.digest(states["main"]["model"])
    assert torch.equal(states["main"]["scores"],states["upstream"]["scores"])
    assert len({m.util.digest(o["model"]) for o in states.values()})==3
