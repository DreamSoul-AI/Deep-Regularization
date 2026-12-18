import pytest
import torch

from experiments.ours_vs_lasso import conditional_flow as flow
from experiments.ours_vs_lasso import xor_label_objective as paired
from experiments.ours_vs_lasso.current_method import fit_current


def test_direct_has_no_label_path_and_returns_raw_prediction():
    model = paired.DirectEndpoint(4)
    x = torch.randn(13, 4)
    t = torch.rand(13, 1)
    basis = flow.basis32(flow.spatial_basis(x), t)
    condition = (model.gate[:, None] * basis).flatten(1)
    expected = model.endpoint(torch.cat([condition, model.time(t), torch.zeros_like(t)], 1))
    for mixed in (torch.randn_like(t), torch.full_like(t, 90)):
        torch.testing.assert_close(model.predict_from_basis(basis, mixed, t), expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_paired_denoiser_replays_reference(monkeypatch, device):
    for name, value in (("X_STEPS", 3), ("WARMUP_STEPS", 4), ("ADMM_STEPS", 33)):
        monkeypatch.setattr(flow, name, value)
    torch.set_num_threads(1)
    x = torch.rand((20, 8), generator=torch.Generator().manual_seed(331)).to(device)
    y = (2 * (torch.arange(20, device=device) % 2) - 1).float().reshape(-1, 1)
    ref = fit_current(x, y, task="xor", device=device)
    start = paired.pretrain(x)
    init = {n:v.clone() for n,v in start.items()}
    paired.train_arm("direct", x, y, start)
    state = paired.train_arm("denoise", x, y, start)
    for name, value in start.items():
        assert torch.equal(value, init[name])
        torch.testing.assert_close(state["model"][name], ref["model"][name], rtol=0, atol=0)
    for name in ("scores", "dual", "z"):
        torch.testing.assert_close(state[name], ref[name], rtol=0, atol=0)
