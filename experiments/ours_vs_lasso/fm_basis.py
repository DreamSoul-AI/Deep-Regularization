"""Frozen, equal-width FM spatial maps. Only training inputs reach fit()."""
import sys
import time
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))
    from experiments.ours_vs_lasso import fm_warmup_local as offline_guard

import numpy as np
import torch
from experiments.ours_vs_lasso import fm_early_stop as parent

cm, flow = parent.cm, parent.flow
OUT = Path("results/studies/fm_basis_20261213")
PLAN = Path("docs/plans/PLAN_20261213_FM_BASIS.md")
TEST = Path("tests/ours_vs_lasso/test_fm_basis.py")
DEV, NEW = list(range(121321, 121325)), list(range(121361, 121369))
ARMS = ["power", "fold", "soft"]
PREVIOUS = "1bece8d7c4f4ecb388c0e74c77c1f372079ff5a94be06b1474dda456568a3927"
original = flow.spatial_basis


def spatial(x, arm):
    base = original(x)
    if arm == "fm":
        return base
    if arm == "power":
        u = x.clamp(-1, 1).square()
        left, right = 1.8 * (u - 1/3), 2.2 * (u.pow(4) - 1/9)
    elif arm == "fold":
        r = x.abs().unsqueeze(-1)
        centers = x.new_tensor([.125, .375, .625, .875])
        bumps = (-(r - centers).square() / .02).exp()
        return torch.cat([bumps[..., :2], base[..., 2:5], bumps[..., 2:], base[..., 7:]], -1)
    elif arm == "soft":
        r = x.abs()
        left = .8 * (torch.sigmoid(32 * (r - .5)) - .5)
        right = 1.65 * (torch.sigmoid(32 * (r - .75)) - .25)
    else:
        raise ValueError(arm)
    return torch.cat([left[..., None], base[..., 1:6], right[..., None], base[..., 7:]], -1)


def fit(train, draws, arm):
    x, y = parent.tensors(train, "cuda")
    torch.default_generator.manual_seed(0)
    model = flow.ConditionalLabelEndpoint(parent.D).cuda()
    with patch.object(flow, "spatial_basis", lambda u: spatial(u, arm)):
        flow.pretrain_x(model, x)
        parent.run_segments(model, x, y, draws, lambda: None)
    w = model.endpoint[0].weight.detach().cpu().numpy()[:, :parent.D*32].reshape(-1, parent.D, 32)
    norm = model.column_norm().detach().cpu().numpy()
    np.testing.assert_allclose(norm, np.sqrt((w.astype(float)**2).sum((0, 2))), rtol=2e-5, atol=1e-6)
    return dict(gate=model.gate.detach().cpu().numpy(), norm=norm)


def ranking(gate, norm):
    score = np.abs(gate) * norm
    if score.shape != (parent.D,) or not np.isfinite(score).all() or (norm < 0).any():
        raise ValueError("invalid gate or norm")
    order = np.argsort(-score, kind="stable")
    if score[order[parent.K - 1]] == score[order[parent.K]]:
        raise ValueError("boundary tie")
    return order[:parent.K].tolist()


def select(hits):
    totals = {a: sum(v) for a, v in hits.items()}
    eligible = [a for a in ARMS if totals[a] >= totals["fm"] + 2 and
                np.sign(np.subtract(hits[a], hits["fm"])).sum() > 0]
    return max(eligible, key=totals.get, default=None)


def digest_inputs(train, p):
    return dict(train=cm.digest(train), perm=cm.digest(dict(p=p)))


def design():
    assert cm.sha(parent.OUT / "status.json") == PREVIOUS
    hist = cm.read(parent.OUT / "status.json")
    assert hist["done"] and hist["design"] == cm.sha(parent.OUT / "design.json")
    old = cm.read(parent.OUT / "design.json")
    files = dict(old["files"])
    for f in [Path(__file__), TEST, PLAN, parent.OUT/"status.json", parent.OUT/"design.json"]:
        files[str(f.resolve().relative_to(Path.cwd()))] = cm.sha(f)
    inputs = {}
    for seed in DEV + NEW:
        data, p = parent.sample(seed)
        h = digest_inputs(data["train"], p)
        if seed in DEV:
            assert all(old["inputs"][str(seed)][k] == v for k, v in h.items())
            name = f"{seed}/step_7500.npz"
            files[str(parent.OUT/name)] = hist["files"][name]
        inputs[str(seed)] = h
    assert all(cm.sha(Path(f)) == v for f, v in files.items())
    draws = cm.digest({k:v.numpy() for k,v in parent.schedule().items()})
    assert draws == old["schedule"] and str(torch.__version__) == old["torch"]
    return dict(dev=DEV, confirm=NEW, arms=ARMS, inputs=inputs, files=files, draws=draws,
                steps=[flow.X_STEPS, parent.Y_STEPS, parent.S_STEPS], seconds=1500,
                torch=str(torch.__version__), gpu=torch.cuda.get_device_name(), numpy=np.__version__)


def check_files(files):
    for path, h in files.items():
        assert cm.sha(OUT/path) == h, path


def evaluate(group, seeds, methods, state):
    # Rank lock precedes access to the original coordinate IDs for evaluation.
    lock = {f"{seed}/{a}": state["picks"][f"{seed}/{a}"] for seed in seeds for a in methods}
    cm.save(OUT/f"{group}_ranks.json", lock)
    state["files"][f"{group}_ranks.json"] = cm.sha(OUT/f"{group}_ranks.json")
    hits = {a: [] for a in methods}
    rows = []
    for seed in seeds:
        _, p = parent.sample(seed)
        for a in methods:
            picked = p[lock[f"{seed}/{a}"]]
            h = int((picked < parent.K).sum())
            hits[a].append(h)
            rows.append(dict(seed=seed, arm=a, hits=h, original_ids=picked.tolist(),
                             parts=[int(((picked >= i) & (picked < i+2)).sum()) for i in (0,2,4)]))
    result = dict(hits=hits, rows=rows)
    if group == "dev":
        result["winner"] = select(hits)
    cm.save(OUT/f"{group}.json", result)
    state["files"][f"{group}.json"] = cm.sha(OUT/f"{group}.json")
    print(group, hits, result.get("winner"), flush=True)
    return result


def batch(limit=1):
    cfg = cm.read(OUT/"design.json")
    key = cm.sha(OUT/"design.json")
    assert cfg == design()
    status = OUT/"status.json"
    if not status.exists():
        assert set(OUT.iterdir()) == {OUT/"design.json"}
        state = dict(design=key, fits=0, seconds=0., picks={}, files={}, done=False)
        with (OUT/"run.lock").open("x") as f:
            f.write(key)
    else:
        state = cm.read(status)
        assert state["design"] == key == (OUT/"run.lock").read_text() and not state["done"]
        check_files(state["files"])
    start, count = time.monotonic(), 0
    used = state["seconds"]
    draws = {k:v.cuda() for k,v in parent.schedule().items()}

    def save():
        state.update(at=cm.now(), seconds=used + time.monotonic() - start)
        assert state["seconds"] < cfg["seconds"]
        cm.save(status, state)

    for group, seeds in (("dev", DEV), ("confirm", NEW)):
        if group in state:
            continue
        methods = ["fm"] + (ARMS if group == "dev" else [state["dev"]])
        for seed in seeds:
            data, p = parent.sample(seed)
            train = data["train"]
            assert digest_inputs(train, p) == cfg["inputs"][str(seed)]
            del p, data
            for a in methods:
                tag = f"{seed}/{a}"
                if tag in state["picks"]:
                    continue
                assert used + time.monotonic() - start < cfg["seconds"]
                if group == "dev" and a == "fm":
                    with np.load(parent.OUT/str(seed)/"step_7500.npz") as old:
                        arrays = {k:old[k] for k in ("gate","norm")}
                else:
                    if count >= limit:
                        return
                    (OUT/str(seed)).mkdir(exist_ok=True)
                    with (OUT/(tag+".lock")).open("x") as f:
                        f.write(key)
                    arrays = fit(train, draws, a)
                    parent.warm.old.save_npz(OUT/(tag+".npz"), arrays)
                    state["files"][tag+".npz"] = cm.sha(OUT/(tag+".npz"))
                    count += 1
                    state["fits"] += 1
                state["picks"][tag] = ranking(**arrays)
                save()
                print(cm.now(), tag, state["fits"], round(state["seconds"], 1), flush=True)
        check_files(state["files"])
        result = evaluate(group, seeds, methods, state)
        state[group] = result.get("winner", True)
        state["done"] = group == "confirm" or state[group] is None
        save()
        if state["done"]:
            print("COMPLETE", state["fits"], flush=True)
            return


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1:] == ["test"]:
        import pytest
        raise SystemExit(pytest.main(["-q", "-p", "no:cacheprovider", str(TEST), str(parent.TEST)]))
    elif sys.argv[1:] == ["freeze"]:
        cfg = design()
        OUT.mkdir()
        cm.save(OUT/"design.json", cfg)
        print("Frozen", cm.sha(OUT/"design.json"))
    elif sys.argv[1:] in (["batch"], ["run"]):
        with torch.cuda.stream(torch.cuda.Stream()):
            batch(1 if sys.argv[1] == "batch" else 28)
    else:
        raise SystemExit("test | freeze | run | batch")
