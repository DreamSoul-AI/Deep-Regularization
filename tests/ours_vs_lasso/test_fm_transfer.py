from unittest.mock import patch

import numpy as np
import pytest
import torch

from experiments.ours_vs_lasso import fm_transfer as exp


@pytest.mark.parametrize("group,k", [("six",6),("four",4),("two",2)])
def test_support_mapping(group,k):
    s=exp.SPECS[group]
    p=np.arange(s["d"])[::-1]
    truth=np.flatnonzero(p<k)
    row=exp.readout(s,p,truth.tolist())
    assert row["hits"]==k and row["exact"]==1 and row["xor"]==2
    assert row["ring"]==(2 if k>=4 else "")
    assert row["sum_pair"]==(2 if k==6 else "")
    g=np.arange(len(p),dtype=float)*-1
    assert exp.rank(g,np.ones(len(p)),len(p),k)==truth[::-1].tolist()
    with pytest.raises(ValueError):
        exp.rank(g,np.zeros(len(p)),len(p),k)


def test_unchanged_data_path():
    s=exp.SPECS["six"]
    seed=s["seeds"][0]
    dataset,p=exp.ep.sample(seed)
    data,q=exp.case(s,seed)
    assert exp.prior.ref.digest_inputs(dataset["train"],p)==exp.prior.ref.digest_inputs(data,q)
    seeds=sum([s["seeds"] for s in exp.SPECS.values()],[])
    assert len(seeds)==len(set(seeds))==18


def test_sampling_is_identical_except_mask():
    for d in (512,1024):
        base,m=exp.sampling(d)
        assert m["fm"].shape==(1500,d)
        assert torch.equal(m["fm"],base["masks"])
        assert not torch.equal(m["fm"],m["budget"])
        assert base["rows"].shape==(7500,256)
        assert m["budget"][0].max().item()==4.
        assert abs(m["budget"][-1].max().item()-4/3)<1e-6


def test_three_fits_on_random_inputs():
    # Short smoke test using the same GPU capture code and non-default dimension.
    with torch.cuda.stream(torch.cuda.Stream()),patch.object(exp.ep,"D",16), \
         patch.object(exp.flow,"X_STEPS",5),patch.object(exp.flow,"BATCH",16):
        x=torch.rand(48,16,device="cuda")*2-1
        y=torch.randn(48,1,device="cuda")
        draws,_=exp.ep.parent.schedule(48,16,"cuda",24,12,16)
        masks={k:v[:12].cuda() for k,v in exp.prior.masks().items() if k!="late"}
        shared=exp.prior.init(x,"fm")
        original=exp.prior.fingerprint(shared)
        real=exp.ep.run_segments
        used=[]
        def mini(model,x,y,draws,record):
            used.append((draws["masks"],exp.flow.spatial_basis))
            return real(model,x,y,draws,record,length=12,stride=4)
        with patch.object(exp.ep,"run_segments",mini):
            for arm in exp.ARMS:
                out=exp.fit(arm,x,y,draws,masks,shared)
                assert out["norm"].shape==(16,) and np.isfinite(out["gate"]).all()
                assert exp.prior.fingerprint(shared)==original
        assert used[0][0] is masks["fm"] and used[1][0] is used[2][0] is masks["budget"]
        assert used[0][1] is used[1][1] is exp.flow.spatial_basis
        assert used[2][1] is exp.prior.weak
