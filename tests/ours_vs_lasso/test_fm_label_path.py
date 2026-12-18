"""Numerical checks for the five matched label objectives, without benchmark data."""

import numpy as np
import pytest
import torch

from experiments.ours_vs_lasso import conditional_flow as flow
from experiments.ours_vs_lasso import fm_label_path as study
from experiments.ours_vs_lasso import xor_label_objective as reference


def test_endpoint_is_weighted_velocity_and_weighted_correction():
    net = flow.ConditionalLabelEndpoint(5).double()
    rng = torch.Generator().manual_seed(89)
    t = torch.linspace(0, .999, 256, dtype=torch.float64)[:, None]
    eps = torch.randn(t.shape, dtype=t.dtype, generator=rng)
    y = torch.where(torch.arange(256)[:, None] % 2 == 1, 1., -1.).double()
    yt = (1 - t) * eps + t * y
    spatial = flow.spatial_basis(torch.randn(256, 5, generator=rng, dtype=t.dtype))
    basis = flow.basis32(spatial, t)
    s = torch.hypot(t, 1 - t)
    result = net.predict_from_basis(basis, yt, t)
    correction = net.endpoint(torch.cat([(net.gate[:, None] * basis).flatten(1),
                                         net.time(t), yt / s], dim=1))
    error = (result - y).square()
    velocity_error = (1 - t).square() * ((result - yt) / (1 - t) - (y - eps)).square()
    residual = correction - ((1 - t) * y - t * eps) / s
    torch.testing.assert_close(error, velocity_error, atol=1e-13, rtol=1e-10)
    torch.testing.assert_close(error, ((1 - t) / s * residual).square(), atol=1e-13, rtol=1e-10)


def eager_subrange(model, x, y, masks, arm):
    opt = torch.optim.AdamW(model.parameters(), lr=y.new_tensor(.001), weight_decay=.0001,
                            fused=True, capturable=True)
    rng = torch.Generator().manual_seed(17)
    space = flow.spatial_basis(x)
    for i in range(99):
        idx = torch.randint(len(x), (256,), generator=rng).cuda()
        raw = torch.rand(256, 1, generator=rng).cuda()
        eps = torch.randn(256, 1, generator=rng).cuda()
        t = {"FM-0": raw * 0, "FM-low": raw / 2, "FM-high": (raw + 1) / 2}[arm]
        basis = flow.basis32(space[idx], t)
        if i < 32:
            basis = basis * masks[i, :, None]
        if i == 32:
            z, dual = model.gate.detach().clone(), torch.zeros_like(model.gate)
        pred = model.predict_from_basis(basis, torch.lerp(eps, y[idx], t), t)
        loss = (pred - y[idx]).square().mean()
        if i >= 32:
            loss = loss + .5 * flow.RHO * (model.gate - z + dual).square().sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if i in (63, 95, 98):
            flow.update_ratio_admm(model, z, dual, flow.PENALTIES["xor"])
    return dict(scores=model.column_norm() * model.gate.abs(), z=z, dual=dual)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Needs CUDA graph replay")
@pytest.mark.parametrize("arm", study.ARMS)
def test_captured_updates_match_eager(monkeypatch, arm):
    monkeypatch.setattr(flow, "WARMUP_STEPS", 32)
    monkeypatch.setattr(flow, "ADMM_STEPS", 67)
    with torch.cuda.stream(torch.cuda.Stream()), torch.random.fork_rng():
        torch.manual_seed(201)
        x = torch.randn(120, 14, device="cuda")
        y = (torch.arange(120, device="cuda") % 2).reshape(-1, 1).float() * 2 - 1
        base = flow.ConditionalLabelEndpoint(14).cuda()
        draws, _ = study.schedule(len(x), 14, x.device, 99, 32)
        result = study.fit(arm, base, flow.spatial_basis(x), y, draws)
        if arm in ("Direct", "FM-full"):
            kind = "direct" if arm == "Direct" else "denoise"
            expected = reference.train_arm(kind, x, y, base.state_dict())
        else:
            model = flow.ConditionalLabelEndpoint(14).cuda()
            model.load_state_dict(base.state_dict())
            expected = eager_subrange(model, x, y, draws["masks"], arm)
        for key in ("scores", "z", "dual"):
            output = result[key][-1] if key == "scores" else result[key]
            np.testing.assert_array_equal(output, expected[key].detach().cpu().numpy())
