import copy

import numpy as np
import pytest
import torch

from experiments.ours_vs_lasso import fm_early_stop as run


def test_no_lookahead():
    def sequence():
        yield from [7,4,4,5,5,5]
        raise AssertionError("online rule read past patience")
    assert run.screen(sequence())==(5,1)
    assert run.screen([3,4,2,3,2,1])==(5,5)
    with pytest.raises(FloatingPointError):
        run.screen([1,np.nan])


def test_phases_and_ties():
    values = np.ones(len(run.STEPS))
    choices = run.decide(values)
    assert choices["early"]==dict(stop=1250,restore=250)
    assert choices["minimum"]==dict(stop=7500,restore=250)
    assert choices["sparse_early"]==dict(stop=2750,restore=1750)
    values[-1]=.1
    assert run.decide(values)["early"]==choices["early"]
    assert run.decide(values)["minimum"]["restore"]==7500
    assert run.decide(values[::-1].copy())["fixed"]==dict(stop=7500,restore=7500)


def test_holdout_and_noise():
    idx = run.split()
    assert list(map(len,idx.values()))==[705,128,167]
    np.testing.assert_array_equal(np.sort(np.concatenate(list(idx.values()))),np.arange(1000))
    a = run.eval_draws(99,"val",128)
    b = run.eval_draws(99,"test",128)
    for name,v in a.items():
        assert v.shape==(32,128,1)
        assert torch.equal(v,run.eval_draws(99,"val",128)[name])
        assert not torch.equal(v,b[name])
    assert torch.all((a["t"]>=0)&(a["t"]<=1))


def test_schedule():
    new = run.schedule()
    prior,_ = run.parent.schedule(705,512,"cpu")
    for k,v in new.items():
        assert torch.equal(v[:1500],prior[k][:1500])
        if k!="masks":
            assert torch.equal(v[1500:],prior[k][3000:])


def test_observations_do_not_change_fit():
    with torch.cuda.stream(torch.cuda.Stream()), torch.random.fork_rng():
        torch.manual_seed(9)
        a = run.flow.ConditionalLabelEndpoint(10).cuda()
        b = copy.deepcopy(a)
        x = torch.randn(42,10,device="cuda")
        y = torch.randn(42,1,device="cuda")
        draws,_ = run.parent.schedule(42,10,"cuda",96,32)
        rng = np.random.default_rng(677)
        val = dict(x=rng.normal(size=(13,10)).astype(np.float32),
                   y=rng.normal(size=(13,1)).astype(np.float32))
        ev = run.eval_inputs(val,run.eval_draws(13,"val",13),"cuda")
        observed = []
        def probe():
            observed.append(run.errors(a,ev))
            assert a.training
        run.run_segments(a,x,y,draws,probe,length=32,stride=16)
        run.run_segments(b,x,y,draws,lambda:None,length=32,stride=32)
        assert all(torch.equal(p,q) for p,q in zip(a.parameters(),b.parameters()))
        assert len(observed)==6 and observed[0].shape==(32,13)
        assert not np.array_equal(observed[0],observed[-1])
        np.testing.assert_array_equal(run.errors(b,ev),observed[-1])
        assert run.parent.OBSERVE==500
