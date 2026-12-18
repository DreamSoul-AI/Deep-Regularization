import copy
import numpy as np
import torch

from experiments.ours_vs_lasso import fm_warm_mechanisms as w


def test_xy_reference():
    torch.manual_seed(8)
    net=w.flow.ConditionalLabelEndpoint(9)
    head=torch.nn.Linear(128,9)
    x=torch.randn(19,9)
    rows=torch.arange(6)
    t=torch.rand(6,1)
    target=torch.randn(6,1)
    yt=torch.lerp(torch.randn(6,1),target,t)
    mask=2*torch.randint(0,2,(9,)).float()
    eps=torch.randn(6,9)
    variance=x.var(unbiased=False)
    plain=w.xy_loss(net,None,x,rows,t,yt,target,mask,eps,variance)
    xy=w.xy_loss(net,head,x,rows,t,yt,target,mask,eps,variance)
    noisy=torch.lerp(eps,x[rows],t)
    basis=w.flow.basis32(w.flow.spatial_basis(noisy),t)*mask[:,None]
    expected=net.predict_from_basis(basis,yt,t)
    torch.testing.assert_close(plain,(expected-target).square().mean(),rtol=0,atol=0)
    assert xy>plain
    xy.backward()
    assert head.weight.grad.norm()>0 and net.gate.grad.norm()>0


def test_immediate_path_matches_eager():
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        for masked in (True,False):
            torch.manual_seed(121)
            model=w.flow.ConditionalLabelEndpoint(12).cuda()
            check=copy.deepcopy(model)
            opt=w.f.adam(model)
            oracle=w.f.adam(check)
            draws,_=w.f.path.schedule(51,12,'cuda',steps=77,warm=34,batch=32)
            a=w.f.arrays(torch.randn(51,12,device='cuda'),torch.randn(51,1,device='cuda'),draws)
            updates=[]
            def record(m,z,u,penalty):
                w.flow.update_ratio_admm(m,z,u,penalty)
                updates.append((z.clone(),u.clone()))
            w.early(model,opt,a,masked,record)
            assert len(updates)==3
            space,clean,t,yt,rows,masks=a
            z=check.gate.detach().clone()
            u=torch.zeros_like(z)
            j=0
            for i in range(77):
                basis=w.flow.basis32(space.index_select(0,rows[i]),t[i])
                if masked and i<34:
                    basis=basis*masks[i,:,None]
                pred=check.predict_from_basis(basis,yt[i],t[i])
                loss=(pred-clean[i]).square().mean()+.5*w.flow.RHO*(check.gate-z+u).square().sum()
                oracle.zero_grad(set_to_none=True)
                loss.backward()
                oracle.step()
                if i in (31,63,76):
                    w.flow.update_ratio_admm(check,z,u,w.f.C)
                    assert torch.equal(updates[j][0],z) and torch.equal(updates[j][1],u)
                    j+=1
            assert all(torch.equal(a,b) for a,b in zip(model.parameters(),check.parameters()))


def test_training_masks_and_frozen_state(monkeypatch):
    monkeypatch.setattr(w.f,'H',12)
    with torch.cuda.stream(torch.cuda.Stream()):
        draws,_=w.f.path.schedule(40,16,'cuda',steps=80,warm=12,batch=32)
        x=torch.randn(40,16,device='cuda')
        a=w.f.arrays(x,torch.randn(40,1,device='cuda'),draws)
        net=w.flow.ConditionalLabelEndpoint(16).cuda()
        for n in (1,8):
            m=copy.deepcopy(net)
            opt=w.f.adam(m)
            held=w.freeze(m,opt,a,n)
            assert len(held)==(2 if n==1 else 8) and all(p.requires_grad for p in m.parameters())
            assert not torch.equal(m.gate,net.gate)
        after=[]
        for joint in (False,True):
            m=copy.deepcopy(net)
            opt=w.f.adam(m)
            w.warm_xy(m,opt,x,a,joint)
            after.append(torch.cuda.get_rng_state())
            assert len(opt.param_groups)==1 and all(int(opt.state[p]['step'])==12 for p in m.parameters())
            assert not torch.equal(m.gate,net.gate)
            w.f.path.train_segment(m,a[0],a[1][12:],a[2][12:],a[3][12:],a[4][12:],opt,None,lambda:None)
            assert all(int(opt.state[p]['step'])==80 for p in m.parameters())
        assert torch.equal(after[0],after[1])


def test_data():
    assert len(w.CASES)==16
    for key in w.CASES:
        data=w.data_for(key)
        assert data['x'].shape==(512,256) and data['y'].shape==(512,1)
        np.testing.assert_array_equal(np.sort(data['perm']),np.arange(256))
