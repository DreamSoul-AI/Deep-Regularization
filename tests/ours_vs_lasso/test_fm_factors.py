import numpy as np
import torch

from experiments.ours_vs_lasso import fm_factors as f
from experiments.ours_vs_lasso import generative_selectors as gen
from experiments.ours_vs_lasso.report_generative_bench import support_result


def test_m4_independent_reconstruction():
    for key,task in f.CASES.items():
        seed=int(key)
        a=f.data_for(key)
        rng=np.random.RandomState(seed)
        u=rng.rand(4096,256)
        perm=rng.permutation(256)
        np.testing.assert_array_equal(a['x'], (2*u[:,perm]-1).astype(np.float32))
        x=u[:512]
        expected=((x[:,0]>.5)!=(x[:,1]>.5)) if task=='xor' else (
            (np.abs(np.hypot(x[:,0]-.5,x[:,1]-.5)-.35)<=.0704) |
            ((x[:,2]-.5)*(.5-x[:,3])>=.0337))
        np.testing.assert_array_equal(a['y'][:,0], 2*expected-1)
        assert all(len(set(a['y'][:n,0]))==2 for n in (64,512))
        assert len(set(perm))==256
    assert len(f.CASES)*(len(f.CELLS)+len(f.M5))==64
    assert all(n<=m for n,m in f.CELLS)


def test_plain_l1_prox():
    model=f.flow.ConditionalLabelEndpoint(5)
    with torch.no_grad():
        model.gate.copy_(torch.tensor([-1.3,-.2,0.,.9,2.]))
    z=torch.ones(5)
    dual=torch.tensor([.1,.5,.2,-.3,.7])
    center=model.gate.detach()+dual
    expected=torch.nn.functional.softshrink(center,lambd=f.C/f.flow.RHO)
    f.l1(model,z,dual,f.C)
    torch.testing.assert_close(z,expected)
    torch.testing.assert_close(dual,center-expected)


def test_direct_ignores_noised_labels():
    a=f.direct.DirectEndpoint(4)
    b=torch.randn(5,4,32)
    t=torch.rand(5,1)
    assert torch.equal(a.predict_from_basis(b,t,t),a.predict_from_basis(b,1-t,t))


def test_support_and_boundary():
    out=support_result([2,0],[0,1],np.array([.7,.7,.8,.7]))
    assert out['tie'] and (out['low'],out['high'])==(0,.5)
    assert support_result([2,1],[1,2])['low']==1


def test_encoder_decoder_cardinality():
    torch.set_num_threads(1)
    rng=np.random.default_rng(11)
    x=rng.normal(size=(96,75)).astype('f')
    y=np.arange(96)%3
    for k in (2,6,37,51):
        idx,extra=gen.fsns(x,y,k,23,steps=3)
        assert len(set(idx))==len(idx)==k and 0<=idx.min()<=idx.max()<75
        assert all(np.isfinite(a).all() for a in extra.values())


def test_joint_batch_gradient():
    torch.set_num_threads(1)
    for k in (4,37):
        model=gen.Joint(75,3)
        model(torch.randn(32,75),torch.arange(32)%3,k,torch.tensor(1.)).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        assert model.propose[-1].weight.grad.abs().sum()>0
