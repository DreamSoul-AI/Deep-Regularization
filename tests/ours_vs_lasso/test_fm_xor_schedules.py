from types import SimpleNamespace

import pytest
import torch

from experiments.ours_vs_lasso import fm_xor_schedules as s


def test_grid():
    grid = s.schedule_grid()
    assert grid["steps"] == [*range(32,6001,32), 6000]
    assert len(grid["steps"]) == 188
    assert grid["values"]["fixed"] == [s.old.C]*188
    assert grid["values"]["delay"] == [0.]*23+[s.old.C]*165
    for key in ("linear", "cosine"):
        cs = grid["values"][key]
        assert all(c1 < c2 for c1, c2 in zip(cs[:46], cs[1:47]))
        assert cs[46:] == [s.old.C]*142
        assert sum(cs)/s.old.C == pytest.approx(165, abs=.1)
        assert s.coefficient(key,750) == pytest.approx(s.old.C/2)
    assert s.coefficient("cosine",32) < s.coefficient("linear",32)
    assert s.coefficient("cosine",1472) > s.coefficient("linear",1472)
    with pytest.raises(ValueError):
        s.coefficient("unknown", 32)


def test_exact_zero_prox():
    m = SimpleNamespace(gate=torch.tensor([.2, 0., -1.]))
    z = torch.empty(3)
    u = torch.tensor([.1, -.8, 0.])
    expected = m.gate+u
    s.prox(m, z, u, 0.)
    assert torch.equal(z, expected) and torch.equal(u, torch.zeros_like(u))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph test")
def test_schedules_from_identical_checkpoints(tmp_path):
    with torch.cuda.stream(torch.cuda.Stream()):
        n, d = 57, 11
        raw = s.ref.schedule(n,d,20,79,32)
        x = torch.randn(n,d, device="cuda")
        y = torch.randn(n,1, device="cuda")
        data = s.old.paths(y, {k:v.cuda() for k,v in raw.items()})
        post = tuple(a[20:] for a in data)
        space = s.flow.spatial_basis(x)
        start = s.ref.build("mlp", d).cuda()
        mask = s.ref.mask(raw["u"], 10, "cosine").cuda()
        for warm in s.WARMS:
            m, o = s.old.warmup(start, space, data, mask, warm)
            f = tmp_path/(warm+".pt")
            torch.save(dict(model=m.state_dict(),optimizer=o.state_dict()), f)

            def restore():
                v = torch.load(f, weights_only=True, map_location="cuda")
                model, opt = s.old.restore(start, v, warm)
                assert s.ref.digest(m.state_dict()) == s.ref.digest(model.state_dict())
                return model, opt

            ends = {}
            for schedule in s.SCHEDULES:
                model, opt = restore()
                trace = []
                s.sparse(model, opt, space, post, schedule,
                         lambda m,o,z,u: trace.append((m.gate.detach().clone(),z.clone(),u.clone())),
                         observe=32)
                assert len(trace) == 1 and int(opt.state[model.gate]["step"]) == 89
                if schedule == "delay":
                    gate,z,u = trace[0]
                    assert torch.equal(gate,z) and u.eq(0).all()
                ends[schedule] = s.ref.digest(model.state_dict())
                if schedule in ("fixed","linear"):
                    ref, refopt = restore()
                    arm = "ramp" if schedule == "linear" else warm
                    s.old.sparse(ref, refopt, space, post, arm, lambda *args:None)
                    assert s.ref.digest(ref.state_dict()) == ends[schedule]
            assert len(set(ends.values())) == 4
