"""Only synthetic, unrelated short paths in software checks."""
from unittest.mock import patch

import numpy as np
import pytest
import torch

from experiments.ours_vs_lasso import fm_mlp50_y as m


def test_exposure():
    raw = m.streams(41, 13, 9, 37)
    before = m.ref.digest(raw)
    parts = m.subsets(123, 41, raw["rows"], 9)
    a, b = torch.tensor_split(parts["order"], 2)
    half = m.prepare(raw, parts, "half", 9)
    split = m.prepare(raw, parts, "split", 9)
    assert set(a.tolist()).isdisjoint(b.tolist())
    assert torch.isin(half[0][:9], a).all() and torch.isin(split[0][9:18], b).all()
    assert torch.equal(half[0][:9], split[0][:9])
    assert torch.equal(half[0][9:], raw["rows"][9:27])
    assert torch.equal(split[0][18:], raw["rows"][18:27])
    for arm in m.ARMS:
        rows, t, noise, mask = m.prepare(raw, parts, arm, 9)
        _, size, p = m.config(arm)
        assert rows.shape == (27, size) and t.shape == noise.shape == (27, size, 1)
        assert torch.equal(mask, (raw["u"] > p).float()/(1-p))
        c = min(size, 256)
        if arm not in ("half", "split"):
            assert torch.equal(rows[:, :c], raw["rows"][:27, :c])
        expected = raw["uniform"][:27, :c].clone()
        if arm == "low_t":
            expected[:9] *= .5
        assert torch.equal(t[:, :c], expected)
        assert torch.equal(noise[:, :c], raw["noise"][:27, :c])
    assert before == m.ref.digest(raw)


def test_frozen_selection():
    hits = dict.fromkeys(m.ARMS, 3)
    hits["half"] = 10
    assert m.choose(hits) == ["base", "half"]
    hits["b512"] = hits["split"] = 7
    assert m.choose(hits) == ["base", "half", "split"]
    hits["p65"] = 8
    assert m.choose(hits)[-1] == "p65"
    assert len(set(i[-1] for i in m.cases())) == 18
    with pytest.raises(AssertionError):
        m.advance({})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph comparison")
@pytest.mark.parametrize("init", [0, 1])
def test_paths(init):
    rng = np.random.default_rng(63)
    x = rng.uniform(-1, 1, (41, 13)).astype("f4")
    y = rng.choice([-1., 1.], (41, 1)).astype("f4")
    raw = m.streams(41, 13, 7, 35)
    part = m.subsets(70, 41, raw["rows"], 7)
    with torch.cuda.stream(torch.cuda.Stream()), patch.multiple(
            m.flow, X_STEPS=7, WARMUP_STEPS=21, ADMM_STEPS=35):
        ref = m.prev.main.fit_current(x, y, seed=init, device="cuda")
        xx, yy = torch.tensor(x, device="cuda"), torch.tensor(y, device="cuda")
        torch.default_generator.manual_seed(init)
        base = m.flow.ConditionalLabelEndpoint(13).cuda()
        m.flow.pretrain_x(base, xx)
        space = m.flow.spatial_basis(xx)
        saved = m.ref.digest(base.state_dict())
        tail = m.arrays(yy, *(raw[name][21:] for name in ("rows", "uniform", "noise")))
        result, first = {}, {}
        for arm in m.ARMS:
            def observe(i, model):
                if i == 1:
                    first[arm] = m.ref.digest(model.state_dict())
            model = m.path(base, space, yy, raw, part, arm, 7, tail, observe)
            result[arm] = m.ref.digest(model.state_dict())
            if arm == "base":
                assert result[arm] == m.ref.digest(ref["model"])
                assert torch.equal((model.gate.abs()*model.column_norm()).cpu(), ref["scores"])
            assert m.ref.digest(base.state_dict()) == saved
        assert len(set(result.values())) == len(m.ARMS)
        assert first["half"] == first["split"]
        # Independent eager path: lower learning rate applies only during Y.
        opt = torch.optim.AdamW(base.parameters(), lr=xx.new_tensor(.0005),
                                weight_decay=.0001, fused=True, capturable=True)
        paths = torch.Generator().manual_seed(17)
        mask = m.ref.mask(raw["u"], 21, "fixed").cuda()
        m.flow.fit_y_segment(base, space, yy, opt, paths, 21, masks=mask)
        opt.param_groups[0]["lr"] = xx.new_tensor(.001)
        m.flow.fit_y_segment(base, space, yy, opt, paths, 35, penalty=m.flow.PENALTIES["xor"])
        assert result["lr_low"] == m.ref.digest(base.state_dict())
