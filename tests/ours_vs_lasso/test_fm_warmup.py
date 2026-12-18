import copy

import torch
import pytest

from experiments.ours_vs_lasso import fm_warmup as w


def test_steps_and_pick():
    assert len(w.ARMS)==17
    assert len(set(w.ARMS.values()))==17
    for x,y,d in w.ARMS.values():
        ix = w.indices(y,"cpu")
        assert ix.unique().numel()==6000+y
        assert ix[-6000:].tolist()==list(range(3000,9000))
        assert not ("X" in d and x==0 or "Y" in d and y==0)
    scores = dict.fromkeys(w.ARMS,1)
    assert w.choose(scores)=="0_0_off"
    scores[w.BASE] = 2
    assert w.choose(scores)==w.BASE


def test_x_mask():
    x = torch.randn(64,9,device="cuda")
    start = w.flow.ConditionalLabelEndpoint(9).cuda()
    a,b,c = [copy.deepcopy(start) for _ in range(3)]
    w.train_x(a,x,13,None)
    w.train_x(b,x,13,torch.ones((13,9),device="cuda"))
    w.train_x(c,x,13,w.mask(13,9,23,x.device))
    assert w.flow.X_STEPS==1500
    assert all(torch.equal(p,q) for p,q in zip(a.parameters(),b.parameters()))
    assert not torch.equal(a.endpoint[0].weight,c.endpoint[0].weight)
    assert torch.equal(start.gate,c.gate)
    assert torch.equal(start.endpoint[-1].weight,c.endpoint[-1].weight)
    assert c(x,torch.ones_like(x[:,:1]),torch.ones_like(x[:,:1])).shape==(64,1)


@pytest.mark.parametrize("masked",[True,False])
def test_sparse(masked):
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.randn(64,9,device="cuda")
        y = torch.randn(64,1,device="cuda")
        a = w.flow.ConditionalLabelEndpoint(9).cuda()
        b = copy.deepcopy(a)
        opts = [torch.optim.AdamW(m.parameters(),lr=x.new_tensor(.001),fused=True,
                                   weight_decay=.0001,capturable=True) for m in (a,b)]
        inputs,_ = w.parent.schedule(64,9,"cuda",71,71)
        rows,t = inputs["rows"],inputs["uniform"]
        m = inputs["masks"] if masked else torch.ones_like(inputs["masks"])
        yt = torch.lerp(inputs["noise"],y[rows],t)
        space = w.flow.spatial_basis(x)
        z,u = w.sparse_masked(a,space,y[rows],t,yt,rows,opts[0],m,lambda:None)
        if not masked:
            v,h = w.parent.train_segment(b,space,y[rows],t,yt,rows,opts[1],None,lambda:None)
        else:
            v,h = b.gate.detach().clone(),torch.zeros_like(b.gate)
            for i in range(len(rows)):
                basis = w.flow.basis32(space[rows[i]],t[i])*m[i,:,None]
                pred = b.predict_from_basis(basis,yt[i],t[i])
                loss = (pred-y[rows[i]]).square().mean()+.5*w.flow.RHO*(b.gate-v+h).square().sum()
                opts[1].zero_grad(set_to_none=True)
                loss.backward()
                opts[1].step()
                if i in (31,63,70):
                    w.flow.update_ratio_admm(b,v,h,w.flow.PENALTIES["xor"])
        assert torch.equal(z,v) and torch.equal(u,h)
        assert all(torch.equal(p,q) for p,q in zip(a.parameters(),b.parameters()))
