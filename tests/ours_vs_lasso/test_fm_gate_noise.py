import numpy as np
import torch
import pytest

from experiments.ours_vs_lasso import fm_gate_noise as study


def test_bernoulli_gate_identity():
    rng = torch.Generator().manual_seed(11)
    b = torch.randn(24, 13, 32, generator=rng, dtype=torch.double, requires_grad=True)
    g = torch.randn(13, generator=rng, dtype=torch.double, requires_grad=True)
    m = study.perturbations(1, 13)["drop"][0].double()
    x = (b*m[:, None])*g[:, None]
    y = b*(g*m)[:, None]
    assert torch.equal(x, y)
    loss = lambda a:a.sin().square().sum()
    for u, v in zip(torch.autograd.grad(loss(x), (b, g)), torch.autograd.grad(loss(y), (b, g))):
        torch.testing.assert_close(u, v, rtol=1e-13, atol=1e-13)


def test_noise_and_window():
    p = study.perturbations(3000, 512)
    assert set(p) == set(study.ARMS)
    assert torch.equal(p["end"][:2000], p["drop"][:2000])
    assert torch.all(p["end"][2000:] == 1) and torch.all(p["none"] == 1)
    assert torch.equal(p["mult"], 1+p["add"])
    for a in ["drop", "mult", "pos"]:
        assert abs(p[a].mean().item()-1) < .006 and abs(p[a].var().item()-1) < .01
    assert p["pos"].min() > 0 and p["mult"].min() < 0


def test_independent_confirmation_rule():
    s = {a:[3]*6 for a in study.ARMS}
    s["mult"] = [4,3,3,3,3,3]
    s["none"] = [6,2,3,3,3,3]
    assert study.select(s)["candidate"] is None
    s["end"] = [5,3,3,3,3,3]
    s["add"] = [4,4,3,3,3,3]
    assert study.select(s)["candidate"] == "end"
    s["add"] = [4,4,4,3,3,3]
    assert study.select(s)["candidate"] == "add"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA replay")
@pytest.mark.parametrize("arm", study.ARMS)
def test_replay_against_eager(arm):
    flow = study.flow
    with torch.cuda.stream(torch.cuda.Stream()), torch.random.fork_rng():
        torch.manual_seed(201)
        x = torch.randn(120, 14, device="cuda")
        y = 2*(torch.arange(120, device="cuda") % 2).float().reshape(-1,1)-1
        base = flow.ConditionalLabelEndpoint(14).cuda()
        space = flow.spatial_basis(x)
        draws, _ = study.parent.schedule(len(x), 14, x.device, 99, 32)
        noise = study.perturbations(32, 14, switch=21)[arm].cuda()
        observed = study.fit(base, space, y, draws, noise, arm)
        if arm == "drop":
            prior = study.parent.fit("FM-full", base, space, y, draws)
            for name in prior:
                np.testing.assert_array_equal(prior[name], observed[name])
        model = study.copy.deepcopy(base)
        opt = torch.optim.AdamW(model.parameters(), lr=y.new_tensor(.001), weight_decay=.0001,
                                fused=True, capturable=True)
        rng = torch.Generator().manual_seed(17)
        for i in range(99):
            idx = torch.randint(len(x), (256,), generator=rng).cuda()
            t = torch.rand(256, 1, generator=rng).cuda()
            eps = torch.randn(256, 1, generator=rng).cuda()
            yt = torch.lerp(eps, y[idx], t)
            b = flow.basis32(space[idx], t)
            if i == 32:
                z, dual = model.gate.detach().clone(), torch.zeros_like(model.gate)
            if i < 32 and arm == "add":
                # Call the archived forward with a differentiable substitute gate.
                params = {"gate": model.gate + noise[i]}
                pred = torch.func.functional_call(model, params, (x[idx], yt, t))
            else:
                if i < 32:
                    b = b * noise[i, :, None]
                pred = model.predict_from_basis(b, yt, t)
            loss = (pred-y[idx]).square().mean()
            if i >= 32:
                loss = loss + .5*flow.RHO*(model.gate-z+dual).square().sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if i in (63,95,98):
                flow.update_ratio_admm(model, z, dual, flow.PENALTIES["xor"])
            if i in (31,98):
                np.testing.assert_array_equal(model.gate.detach().cpu().numpy(),
                                              observed["gate"][0 if i == 31 else 1])
        for name, value in [("scores", model.gate.abs()*model.column_norm()), ("z",z), ("dual",dual)]:
            output = observed[name][-1] if name=="scores" else observed[name]
            np.testing.assert_array_equal(output, value.detach().cpu().numpy())
