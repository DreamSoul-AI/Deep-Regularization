import numpy as np
import pytest
import torch

from experiments.ours_vs_lasso import fm_xor_p2 as s


def test_masks():
    u = torch.rand(40, 29, generator=torch.Generator().manual_seed(19))
    m = s.make_masks(u, 40)
    assert tuple(m) == s.ARMS
    assert torch.equal(m["fixed"], (u > .5).float()*2)
    assert torch.equal(m["p2"], m["reverse"].flip(0))
    assert torch.equal(m["p2"], m["centered"])
    assert torch.equal(m["group"][:, 0], m["p2"])
    assert m["group"].shape == (40, 8, 29)
    assert torch.unique(m["group"].transpose(1, 0), dim=0).size(0) == 8
    assert torch.equal(m["group"], s.make_masks(u, 40)["group"])


def test_projection():
    a = torch.randn(256, 11, 8)
    t = torch.rand(256, 4)
    m = torch.randint(2, (8, 11)).float()*2
    full = (a.unsqueeze(-1)*t[:, None, None, :]).flatten(-2)
    torch.testing.assert_close(s.encode(a, t), full)
    torch.testing.assert_close(s.encode(a, t, m), full*m.repeat_interleave(32, 0)[:, :, None])
    torch.testing.assert_close(s.encode(a, t, m[0]), full*m[0, :, None])
    mu = torch.randn(11, 8)
    torch.testing.assert_close(s.encode(a, t, torch.zeros(11), mu),
                               s.encode(mu.expand_as(a), t))
    torch.testing.assert_close(s.encode(a, t, torch.ones(11), mu), full)
    torch.testing.assert_close(s.encode(a, t, m[0], mu),
                               s.encode(mu + m[0, :, None]*(a-mu), t))


def test_fresh_data():
    assert len(set(s.SEEDS)) == 6 and not set(s.SEEDS).intersection(s.ref.SEEDS)
    for seed in s.SEEDS:
        data, p = s.ref.sample(seed)
        assert len(set(data["idx"])) == 705 and min(data["idx"]) >= 167
        x = data["x"][:, np.argsort(p)[:2]]
        np.testing.assert_array_equal(x[:, 0]*x[:, 1] < 0, data["y"][:, 0] > 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph test")
def test_controls_and_snapshots():
    with torch.cuda.stream(torch.cuda.Stream()):
        d, n = 11, 53
        x, y = torch.randn(n, d, device="cuda"), torch.randn(n, 1, device="cuda")
        space = s.flow.spatial_basis(x)
        shared = s.ref.build("mlp", d).cuda()
        fingerprint = s.ref.digest(shared.state_dict())
        draws = s.ref.schedule(n, d, 20, 37, 32)
        masks = s.make_masks(draws["u"], 10)
        draws = {k: v.cuda() for k, v in draws.items()}
        for arm, mask in masks.items():
            history = []
            def record(tag, model):
                history.append((tag, s.ref.digest(model.state_dict())))
            actual = s.fit(shared, space, y, draws, mask.cuda(), arm, record, observe=15)
            assert [name for name, _ in history] == ["warm", "sparse", "final"]
            assert len({h for _, h in history}) == 3
            assert s.ref.digest(shared.state_dict()) == fingerprint
            assert s.ref.digest(actual.state_dict()) == history[-1][1]
            if arm in ("fixed", "p2", "reverse"):
                old = s.ref.fit(shared, space, y, draws, mask.cuda())
                assert s.ref.digest(old.state_dict()) == history[-1][1]
