import math

import pytest
import torch

from experiments.ours_vs_lasso import conditional_flow as flow
from experiments.ours_vs_lasso.current_method import fit_current


def test_raw_gate_threshold_and_shared_rescaling():
    model = flow.ConditionalLabelEndpoint(3, width=4)
    with torch.no_grad():
        model.endpoint[0].weight.fill_(.125)
        model.gate.copy_(torch.tensor([1., -.8, .001]))
    z = torch.zeros(3)
    dual = torch.tensor([.1, -.1, .001])
    center = model.gate.detach() + dual
    norm = .125 * math.sqrt(4 * 32)
    shrunk = center.sign() * (center.abs() - .02 / (norm + 1e-8) / flow.RHO).clamp_min(0)
    flow.update_ratio_admm(model, z, dual, .02)
    scale = z[0] / shrunk[0]
    coefficient = .02 / flow.RHO * shrunk.abs().sum() / (shrunk.norm() + 1e-8)**3
    torch.testing.assert_close(scale**3 - scale, coefficient)
    torch.testing.assert_close(z, scale * shrunk)
    torch.testing.assert_close(dual, center - z)
    assert z[2] == 0 and model.gate[2] != 0


def test_fit_phases_and_score_contract(monkeypatch):
    for name, steps in (("X_STEPS", 3), ("WARMUP_STEPS", 4), ("ADMM_STEPS", 33)):
        monkeypatch.setattr(flow, name, steps)
    training, updates = [], []
    segment, update = flow.fit_y_segment, flow.update_ratio_admm

    def record_segment(model, spatial, y, optimizer, rng, steps, **kwargs):
        masks = kwargs.get("masks")
        if masks is not None:
            assert masks.shape == (4, 5) and set(masks.unique().tolist()) == {0., 2.}
        training.append((steps, masks is not None, kwargs.get("penalty"), id(optimizer)))
        return segment(model, spatial, y, optimizer, rng, steps, **kwargs)

    def record_update(model, z, dual, penalty):
        updates.append(penalty)
        return update(model, z, dual, penalty)

    monkeypatch.setattr(flow, "fit_y_segment", record_segment)
    monkeypatch.setattr(flow, "update_ratio_admm", record_update)
    # Training-fold callers can supply a NumPy view in a different column order.
    x = torch.randn(12, 5).numpy()[:, ::-1]
    y = torch.arange(12) % 2
    before = torch.get_rng_state()
    state = fit_current(x, y, task="ring", device="cpu")
    assert torch.equal(torch.get_rng_state(), before)
    assert training == [(4, True, None, training[0][-1]), (33, False, flow.PENALTIES["ring"], training[0][-1])]
    assert updates == [flow.PENALTIES["ring"]] * 2
    model = flow.ConditionalLabelEndpoint(5)
    model.load_state_dict(state["model"])
    weights = model.endpoint[0].weight[:, :5 * 32].reshape(128, 5, 32)
    torch.testing.assert_close(state["scores"], weights.norm(dim=(0, 2)) * state["gate"].abs())
    other = fit_current(x, (2 * y - 1)[:, None], task="ring", device="cpu")
    torch.testing.assert_close(state["scores"], other["scores"], rtol=0, atol=0)


def test_reject_invalid_inputs():
    x = torch.ones(2, 3)
    with pytest.raises(ValueError, match="positive penalty"):
        fit_current(x, [0, 1], task="other")
    with pytest.raises(ValueError, match="labels"):
        fit_current(x, [0, 2], device="cpu")
