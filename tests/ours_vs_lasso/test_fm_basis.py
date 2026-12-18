import numpy as np
import pytest
import torch
from experiments.ours_vs_lasso import fm_basis as b


@pytest.mark.parametrize("arm", ["fm"] + b.ARMS)
def test_width_and_sign(arm):
    x = torch.linspace(-4,4,45).view(5,9).requires_grad_(True)
    basis = b.spatial(x, arm)
    assert basis.shape == (5,9,8)
    torch.testing.assert_close(basis[..., 7], x)
    torch.testing.assert_close(basis[..., 2:5], b.original(x)[..., 2:5])
    if arm == "fm":
        torch.testing.assert_close(basis, b.original(x), rtol=0, atol=0)
    else:
        indices = [0,1,5,6] if arm == "fold" else [0,6]
        torch.testing.assert_close(basis[..., indices], b.spatial(-x, arm)[..., indices])
    torch.testing.assert_close(basis.flip(1), b.spatial(x.flip(1), arm))
    t = torch.full((5,1), .5)
    feats = b.flow.basis32(basis, t)
    assert feats.shape == (5,9,32)
    m = b.flow.ConditionalLabelEndpoint(9)
    m.predict_from_basis(feats, t, t).sum().backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(m.gate.grad).all()


def test_final_gate_score():
    g = np.arange(512.) * -1
    n = np.ones_like(g)
    n[2] = 500
    assert b.ranking(g,n) == [2,511,510,509,508,507]
    with pytest.raises(ValueError):
        b.ranking(g,np.zeros_like(g))
    n[0] = np.nan
    with pytest.raises(ValueError):
        b.ranking(g,n)


def test_screening():
    data = dict(fm=[4,4,4,4], power=[5,4,4,4], fold=[6,6,3,3], soft=[4,4,4,4])
    assert b.select(data) is None
    data["soft"] = data["power"] = [5,5,4,4]
    assert b.select(data) == "power"
    data["soft"] = [5,5,5,4]
    assert b.select(data) == "soft"
    assert not set(b.DEV) & set(b.NEW)
