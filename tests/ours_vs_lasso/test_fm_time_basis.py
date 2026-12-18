"""Synthetic numerical tests of the per-column time ablation."""
import numpy as np
import pytest
import torch
from scipy.integrate import quad

from experiments.ours_vs_lasso import fm_time_basis as study


def test_static_basis_matches_mean_square():
    centers = [0, 1/3, 2/3, 1]
    exact = [quad(lambda t: np.exp(-20 * (t-c)**2), 0, 1)[0] for c in centers]
    coeff = study.static_coefficients()
    np.testing.assert_allclose(np.square(coeff), exact, atol=1e-13, rtol=1e-13)
    x = torch.randn(7, 9, dtype=torch.float64)
    spatial = study.flow.spatial_basis(x)
    fixed = study.fixed_features(spatial)
    assert fixed.shape == (7, 9, 32)
    torch.testing.assert_close(fixed.reshape(7, 9, 8, 4).square(),
                               spatial.square().unsqueeze(-1) * torch.tensor(exact, dtype=x.dtype))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Needs CUDA graph replay")
@pytest.mark.parametrize("arm", study.NEW)
def test_static_against_minibatch_replay(arm):
    flow = study.flow
    with torch.cuda.stream(torch.cuda.Stream()), torch.random.fork_rng():
        torch.manual_seed(17)
        x = torch.randn(120, 14, device="cuda")
        y = 2*(torch.arange(120, device="cuda") % 2).float().reshape(-1, 1)-1
        cls = study.DirectEndpoint if arm == "A" else flow.ConditionalLabelEndpoint
        model = cls(14).cuda()
        start = {k:v.cpu().clone() for k,v in model.state_dict().items()}
        draws, _ = study.parent.schedule(len(x), 14, x.device, 99, 32)
        space = flow.spatial_basis(x)
        result = study.fit(arm, start, study.fixed_features(space), y, draws)
        opt = torch.optim.AdamW(model.parameters(), lr=y.new_tensor(.001), weight_decay=.0001,
                                fused=True, capturable=True)
        rng = torch.Generator().manual_seed(17)
        masks = torch.rand(32, 14, generator=torch.Generator().manual_seed(19))
        a = x.new_tensor([quad(lambda t: np.exp(-20*(t-c)**2), 0, 1)[0]**.5
                          for c in (0., 1/3, 2/3, 1.)])
        for i in range(99):
            idx = torch.randint(len(x), (256,), generator=rng).cuda()
            t = torch.rand(256, 1, generator=rng).cuda()
            eps = torch.randn(256, 1, generator=rng).cuda()
            basis = (space[idx].unsqueeze(-1) * a).flatten(-2)
            if i < 32:
                basis = basis * (2*(masks[i, :, None] > .5).float()).cuda()
            if i == 32:
                z = model.gate.detach().clone()
                dual = torch.zeros_like(z)
            pred = model.predict_from_basis(basis, torch.lerp(eps, y[idx], t), t)
            loss = (pred-y[idx]).square().mean()
            if i >= 32:
                loss = loss + .5 * flow.RHO * (model.gate-z+dual).square().sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if i in (63, 95, 98):
                flow.update_ratio_admm(model, z, dual, flow.PENALTIES["xor"])
            if i in (31, 98):
                np.testing.assert_array_equal(result["gate"][0 if i == 31 else 1],
                                              model.gate.detach().cpu().numpy())
        for name, expected in [("z", z), ("dual", dual), ("scores", model.gate.abs()*model.column_norm())]:
            found = result[name][-1] if name == "scores" else result[name]
            np.testing.assert_array_equal(found, expected.detach().cpu().numpy())
