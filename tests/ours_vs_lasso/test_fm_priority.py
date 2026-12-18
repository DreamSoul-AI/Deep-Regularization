from unittest.mock import patch

import numpy as np
import torch

from experiments.ours_vs_lasso import fm_priority as exp


def test_masks():
    m = exp.masks()
    assert torch.equal(m["fm"], exp.ep.schedule()["masks"])
    assert torch.equal(m["late"][:750],m["fm"][:750])
    assert m["late"][-1].eq(1).all()
    for a in m:
        p = exp.rates(a)
        assert (torch.diff(p)<=0).all()
        assert torch.allclose(m[a].mean(),torch.tensor(1.),atol=.005)
        assert torch.allclose((m[a]*(1-p[:,None])).round(),m[a]*(1-p[:,None]),atol=1e-6)
    assert torch.allclose(exp.rates("budget").mean(),torch.tensor(.5))
    torch.testing.assert_close(exp.rates("budget")[[0,-1]],torch.tensor([.75,.25]))


def test_mapping():
    x = torch.linspace(-3,3,40).view(5,8)
    r = exp.LearnableRBF()
    assert sum(p.numel() for p in r.parameters())==14
    torch.testing.assert_close(r(x),exp.flow.spatial_basis(x),rtol=0,atol=0)
    ix = torch.tensor([2,3,1,1])
    live = exp.OnDemand(x,r)
    torch.testing.assert_close(live.index_select(0,ix),r(x)[ix])
    ref = exp.ref.spatial(x,"soft")
    out = exp.weak(x)
    torch.testing.assert_close(out[..., [0,6]],.6*ref[..., [0,6]])
    torch.testing.assert_close(out[..., [1,2,3,4,5,7]],exp.flow.spatial_basis(x)[..., [1,2,3,4,5,7]])


def test_gpu_updates_and_freezing():
    with torch.cuda.stream(torch.cuda.Stream()), patch.object(exp.flow,"X_STEPS",6), \
         patch.object(exp.flow,"BATCH",12), patch.object(exp.ep,"D",8), \
         patch.object(exp.ep,"Y_STEPS",9), patch.object(exp.ep,"STRIDE",3):
        x,y = torch.rand(38,8,device="cuda")*2-1,torch.randn(38,1,device="cuda")
        model=exp.init(x,"adaptive")
        basis=model.endpoint[0].rbf
        trained=basis.snapshot()
        assert not np.allclose(trained,exp.LearnableRBF().snapshot())
        draws,_=exp.ep.parent.schedule(38,8,"cuda",18,9,12)
        after=exp.train_adaptive(model,x,y,draws)
        assert not np.array_equal(trained,after)
        assert not basis.centers.requires_grad and not basis.log_width.requires_grad
        assert np.isfinite(exp.endpoint(model)["norm"]).all()
        assert exp.flow.spatial_basis is exp.ref.original


def test_direction_preference():
    h={a:[4]*6 for a in exp.ARMS}
    assert exp.recommend(h)["choice"]=="fm"
    h["soft"]=[5]*6
    h["weak"]=[5]*5+[6]
    assert exp.recommend(h)["choice"]=="soft"
    h["weak"]=[6]*6
    assert exp.recommend(h)["choice"]=="weak"
    h["adaptive"]=[5]*6
    assert exp.recommend(h)["choice"]=="adaptive"
    h["budget"]=[5,5,4,4,4,4]
    assert exp.recommend(h)["choice"]=="budget"
    h["late"]=[5,5,4,4,4,4]
    assert exp.recommend(h)["choice"]=="late"
    assert not exp.measure([6,6,3,3],[4]*4)["qualifies"]
