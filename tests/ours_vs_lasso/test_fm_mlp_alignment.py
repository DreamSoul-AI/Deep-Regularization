from unittest.mock import patch

import numpy as np
import pytest
import torch

from experiments.ours_vs_lasso import fm_mlp_alignment as a


def test_six_original_data_and_split_hashes():
    for i,(seed,fold) in enumerate(a.SPECS["match"][2]):
        data,perm,fp=a.generate("match",seed,fold)
        assert fp["data"]==a.DATA_SHA[i]
        assert fp["split"]==a.SPLIT_SHA[fold]
        assert data["x"].shape==(705,1024)
        v=data["x"][:,np.argsort(perm)[:2]]
        assert np.array_equal(data["y"][:,0], np.where(v[:,0]*v[:,1]<=0,1.,-1.))


def test_transfer_inputs():
    for seed in (121421,121425):
        d,p,_=a.generate("two",seed,0)
        expected,q=a.ref.sample(seed)
        assert np.array_equal(p,q)
        assert all(np.array_equal(d[key],v) for key,v in expected.items())


def test_sign_preserved_and_only_two_channels_changed():
    x=torch.linspace(-2,2,31).reshape(1,-1)
    new=a.space_p0(x)
    previous=a.flow.spatial_basis(x)
    assert torch.equal(previous[:,:,[1,2,3,4,5,7]],new[:,:,[1,2,3,4,5,7]])
    for ch in (0,6):
        assert not torch.equal(previous[:,:,ch],new[:,:,ch])
        torch.testing.assert_close(new[:,:,ch],new[:,:,ch].flip(1))


def test_cpu_streams():
    d=a.draws(1024)
    assert a.ref.digest(d)==a.ref.digest(a.ref.training_draws())
    reset=a.draws(1024,True)
    assert not torch.equal(d["rows"][3000:],reset["rows"])
    g=torch.Generator().manual_seed(77)
    assert torch.equal(reset["rows"][0],torch.randint(705,(256,),generator=g))
    assert torch.equal(reset["uniform"][0],torch.rand((256,1),generator=g))
    assert torch.equal(reset["noise"][0],torch.randn((256,1),generator=g))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU checks")
def test_match_x_and_dense_continuation():
    with torch.cuda.stream(torch.cuda.Stream()):
        x=torch.randn(55,13,device="cuda")
        y=torch.randn(55,1,device="cuda")
        build=lambda:a.ref.build("mlp",13).cuda()
        base,other=build(),build()
        with patch.object(a.flow,"X_STEPS",9):
            a.flow.pretrain_x(base,x)
            a.constant_x(other,x,False,9,True)
            assert a.ref.digest(base.state_dict())==a.ref.digest(other.state_dict())
            p0=build()
            a.pretrain(p0,x,"p0")
            assert a.ref.digest(p0.state_dict())!=a.ref.digest(base.state_dict())
        for on_cpu in (True,False):
            m=build()
            a.constant_x(m,x,on_cpu,9)
            assert m.gate.eq(1).all() and m.gate.requires_grad
            assert torch.equal(m.endpoint[0].weight[:,-1],base.endpoint[0].weight[:,-1])
        raw=a.ref.schedule(55,13,14,41,24)
        args=a.old.paths(y,{k:v.cuda() for k,v in raw.items()})
        space=a.flow.spatial_basis(x)
        masks=a.ref.mask(raw["u"],14,"fixed").cuda()
        model,opt=a.old.warmup(base,space,args,masks,"p2")
        trace=[]
        a.unpenalized(model,opt,space,tuple(v[14:] for v in args),
                      lambda m,o,z,u:trace.append(int(o.state[m.gate]["step"])),observe=17)
        full,_=a.old.warmup(base,space,args,torch.cat([masks,x.new_ones(41,13)]),"p2")
        assert trace==[31] and a.ref.digest(model.state_dict())==a.ref.digest(full.state_dict())
