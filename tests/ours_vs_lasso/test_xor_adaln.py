from unittest.mock import patch

import numpy as np
import pytest
import torch

from experiments.ours_vs_lasso import xor_adaln as s


def test_draws_and_masks():
    draws = s.training_draws()
    assert draws["rows"].shape == (9000,256)
    f = s.mask(draws["u"],3000,"fixed")
    assert torch.equal(f[:1500],s.mask(draws["u"],1500,"fixed"))
    for n in s.LENGTHS:
        c = s.mask(draws["u"],n,"cosine")
        assert c.shape == (n,1024)
        assert c[0].max().item()==4 and c[-1].max().item()==pytest.approx(4/3)
        assert abs(c.mean().item()-1)<.005
        assert abs(c.eq(0).float().mean().item()-.5)<.002
    with pytest.raises(ValueError):
        s.mask(draws["u"],3000,"other")


def test_data_recipe():
    assert len(set(s.SEEDS))==6 and len(set(s.ARMS))==8
    for seed in s.SEEDS:
        data,p=s.sample(seed)
        x=data["x"][:,np.argsort(p)[:2]]
        assert np.array_equal(x[:,0]*x[:,1]<=0,data["y"][:,0]>0)
        assert len(set(data["idx"]))==705 and data["idx"].min()>=167


def test_joint_inputs_and_score():
    d=11
    model=s.build("adaln",d)
    assert model.endpoint[0].in_features==4*(d+1)
    assert model.x_proj.shape==(d,8,4)
    assert model.y_proj.shape==(8,4)
    assert len(model.endpoint)==15
    x=torch.randn(9,d)
    t=torch.rand(9,1)
    y=torch.randn(9,1)
    # With zero modulation, varying t changes no block if the inputs are unchanged.
    features=s.flow.spatial_basis(x)
    pred=model.correction(features,t,model.gate,y)
    torch.testing.assert_close(pred,model.correction(features,1-t,model.gate,y))
    gate=torch.zeros(d)
    gate[1]=1
    other=torch.randn_like(x)
    other[:,1]=x[:,1]
    torch.testing.assert_close(model.correction(features,t,gate,y),
                               model.correction(s.flow.spatial_basis(other),t,gate,y))
    n=model.column_norm()
    for j in (0,1,d-1):
        w=model.endpoint[0].weight[:,4*j:4*j+4]
        torch.testing.assert_close(n[j],(w@model.x_proj[j].T).norm())
    with torch.no_grad():
        model.endpoint[0].weight[:,-4:]*=10
    torch.testing.assert_close(n,model.column_norm())
    model.predict(features,y,t,gate).sum().backward()
    assert model.gate.grad[1]!=0 and torch.count_nonzero(model.gate.grad)==1
    for j in (4,8,12):
        assert model.endpoint[j].weight.grad.abs().sum()>0


@pytest.mark.parametrize("b",s.BACKBONES)
def test_seed_and_scores(b):
    m=s.build(b,13)
    assert s.digest(m.state_dict())==s.digest(s.build(b,13).state_dict())
    gate,norm,ids=s.endpoint(m)
    assert ids==np.argsort(-abs(gate)*norm)[:2].tolist()
    with torch.no_grad():
        m.gate.zero_()
    with pytest.raises(ValueError,match="boundary"):
        s.endpoint(m)


@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA graph training")
@pytest.mark.parametrize("b",s.BACKBONES)
def test_shared_start_and_graphs(b):
    with torch.cuda.stream(torch.cuda.Stream()), patch.object(s.flow,"X_STEPS",5), \
         patch.object(s.flow,"BATCH",12), patch.object(s.flow,"PROX_INTERVAL",5):
        model=s.build(b,16).cuda()
        x=torch.randn(38,16,device="cuda")
        y=torch.randn(38,1,device="cuda").sign()
        initial=model.endpoint[0].weight.detach().clone()
        head=model.endpoint[-1]
        s.pretrain(model,x)
        assert model.gate.eq(1).all() and model.gate.requires_grad
        assert model.endpoint[-1] is head
        assert not torch.equal(initial,model.endpoint[0].weight)
        size=1 if b=="mlp" else 4
        torch.testing.assert_close(initial[:,-size:],model.endpoint[0].weight[:,-size:],rtol=0,atol=0)
        fingerprint=s.digest(model.state_dict())
        raw=s.schedule(len(x),16,14,17,12)
        draws={k:v.cuda() for k,v in raw.items()}
        states=set()
        for length in (7,14):
            for kind in s.DROPS:
                fit=s.fit(model,s.flow.spatial_basis(x),y,draws,s.mask(raw["u"],length,kind).cuda())
                assert s.digest(model.state_dict())==fingerprint
                states.add(s.digest(fit.state_dict()))
                assert len(s.endpoint(fit)[2])==2
        assert len(states)==4
