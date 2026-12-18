import numpy as np
import pytest

from experiments.ours_vs_lasso import report_fm_xor_centered as r


def test_contrasts_and_shared_control():
    # Every row is a seed. Reference changes from p2 to centered after the first comparison.
    values = [(0, 1, 2, 1, 0, 2 if i < 2 else 1) for i in range(6)]
    rows = [dict(seed=s, arm=a, hits=h) for s, v in zip(r.SEEDS, values) for a, h in zip(r.ARMS, v)]
    out = r.aggregate(rows)
    c, rms, taper, gate, ramp = out["contrasts.csv"]
    assert c["control"] == "p2" and c["wins"] == rms["wins"] == 6
    assert all(x["control"] == "centered" for x in (rms, taper, gate, ramp))
    assert c["holm"] == gate["holm"] == rms["holm"] == 5/32
    assert taper["p"] == 1 and taper["ties"] == 6 and not taper["candidate"]
    assert gate["losses"] == 6 and not gate["candidate"]
    assert ramp["wins"] == 2 and ramp["candidate"] and ramp["net_hits"] == 2
    assert ramp["p"] == .5 and ramp["holm"] == 1.
    assert out["summary.csv"][1]["partial"] == 6
    with pytest.raises(AssertionError):
        r.aggregate(rows[::-1])


def test_training_only_inputs_and_diagnostics(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from experiments.ours_vs_lasso import fm_xor_centered as s
    seed = r.SEEDS[0]
    data, p = s.ref.sample(seed)
    cfg = dict(samples={str(seed):dict(train=s.ref.digest(data), perm=s.ref.digest(dict(p=p)))},
               warm_source={"centered":"centered", "ramp":"centered"})
    x, order = r.inputs(seed, cfg)
    np.testing.assert_array_equal(x, data["x"])
    np.testing.assert_array_equal(order, p)
    # Exercise the CPU model checker on a small random input and random, unfitted weights.
    model = s.ref.build("mlp", 1024).eval()
    state = model.state_dict()
    info = dict(shared={str(seed):s.ref.digest(state)})
    s.ref.save(tmp_path/"design.json", cfg)
    s.ref.save(tmp_path/"status.json", info)
    folder = tmp_path/str(seed)
    folder.mkdir()
    torch.save({"model":state}, folder/"x.pt")
    gate, norm, _ = s.ref.endpoint(model)
    expected = r.ranks(gate, norm, order)
    arms = ("centered", "ramp")
    for a in arms:
        d = folder/a
        d.mkdir()
        if a == "centered":
            opt = dict(state={0:dict(step=1500)}, param_groups=[dict(lr=torch.tensor(.001))])
            torch.save(dict(model=state, optimizer=opt), d/"warm.pt")
        opt = dict(state={0:dict(step=3000)}, param_groups=[dict(lr=torch.tensor(.001))])
        torch.save(dict(model=state, optimizer=opt, z=torch.ones(1024), dual=torch.zeros(1024)), d/"sparse.pt")
        torch.save(dict(model=state), d/"final.pt")
        np.savez(d/"endpoint.npz", gate=gate, norm=norm)
    fake = np.random.default_rng(21).standard_normal((16, 1024)).astype("f4")
    monkeypatch.setattr(r, "inputs", lambda *args:(fake, order))
    monkeypatch.setattr(r, "SEEDS", (seed,))
    monkeypatch.setattr(r, "ARMS", arms)
    obs = r.diagnostics(tmp_path, [dict(seed=seed, arm=a, **expected) for a in arms])
    assert len(obs) == 6 and obs[0]["interaction"] == obs[3]["interaction"]
