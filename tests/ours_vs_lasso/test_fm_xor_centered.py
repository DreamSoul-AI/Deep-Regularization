import torch
import pytest
import math

from experiments.ours_vs_lasso import fm_xor_centered as s


def test_masks():
    u = torch.rand(1500, 100, generator=torch.Generator().manual_seed(7))
    masks = s.make_masks(u)
    center = masks["centered"]
    assert torch.equal(center, masks["p2"]) and torch.equal(center, masks["gate"])
    assert torch.equal(center == 0, masks["rms"] == 0)
    torch.testing.assert_close(masks["rms"].square(), center)
    assert masks["rms"].max().item() == 2
    assert torch.equal(center[:1000], masks["taper"][:1000])
    assert masks["taper"][-1].eq(1).all()
    assert torch.all((masks["taper"]-1).abs() <= (center-1).abs()+1e-6)


def test_penalties_and_sources():
    for arm in s.ARMS:
        if arm != "ramp":
            assert s.warm_key(arm) == arm
            assert s.penalty(arm, 32) == s.C
    assert s.warm_key("ramp") == "centered"
    assert s.penalty("ramp", 32) == pytest.approx(s.C*32/1500)
    assert s.penalty("ramp", 1488) < s.C
    assert s.penalty("ramp", 1504) == s.penalty("ramp", 6000) == s.C


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph test")
def test_serialized_handoff_and_mlp_parity(tmp_path):
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        n, d, batch = 59, 11, 32
        x, y = torch.randn(n, d, device="cuda"), torch.randn(n, 1, device="cuda")
        space = s.flow.spatial_basis(x)
        shared = s.ref.build("mlp", d).cuda()
        raw = s.ref.schedule(n, d, 20, 71, batch)
        masks = s.make_masks(raw["u"], 14, 5)
        draws = {k:v.cuda() for k,v in raw.items()}
        batches = s.paths(y, draws)
        post = tuple(v[20:] for v in batches)
        ends = {}
        for a in s.ARMS:
            f = tmp_path/(s.warm_key(a)+".pt")
            if a != "ramp":
                m, opt = s.warmup(shared, space, batches, masks[a].cuda(), a)
                torch.save(dict(model=m.state_dict(), optimizer=opt.state_dict()), f)
                if a == "gate":
                    assert all(math.isclose(g["lr"].item(), .001, rel_tol=1e-6)
                               for g in opt.param_groups)
            start = torch.load(f, map_location="cuda", weights_only=True)
            m, opt = s.restore(shared, start, a)
            assert s.ref.digest(m.state_dict()) == s.ref.digest(start["model"])
            trace = []
            s.sparse(m, opt, space, post, a,
                     lambda model, op, z, u: trace.append((int(op.state[model.gate]["step"]), z.clone())),
                     observe=35)
            assert len(trace) == 1 and trace[0][0] == 49 and torch.isfinite(trace[0][1]).all()
            assert int(opt.state[m.gate]["step"]) == 85
            ends[a] = s.ref.digest(m.state_dict())
            if a in ("p2", "centered", "rms", "taper"):
                old = s.parent.fit(shared, space, y, draws, masks[a].cuda(),
                                   "p2" if a == "p2" else "centered", lambda *args: None)
                assert ends[a] == s.ref.digest(old.state_dict())
        assert len(set(ends.values())) == len(s.ARMS)
