"""Verify final Top-2 ranks and the paired two-by-four schedule comparison.

Use --export with a new directory to audit local checkpoint weights (requires
PyTorch). The default reads only the portable evidence and requires NumPy.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import zipfile

import numpy as np

from .report_fm_xor_p2 import csv_bytes, digest, inputs, ranks, read, sha
from .report_fm_xor_centered import contrast

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT/"results/studies/fm_xor_schedules_20261213"
DOC = ROOT/"docs/ours-vs-lasso/xor-schedules"
LOCK = "295e6df7369740059dd21b38fca46099d3ece472e13d8902c941c72c754999b3"
SEEDS = tuple(range(121501, 121507))
WARMS = ("p2", "centered")
SCHEDULES = ("fixed", "linear", "delay", "cosine")
ARMS = tuple(f"{a}_{b}" for a in WARMS for b in SCHEDULES)
STAGES = ("warm", "sparse", "final")


def verify_coefficients(cfg):
    grid = cfg["grid"]
    steps = [*range(32, 6001, 32), 6000]
    assert grid["steps"] == steps
    r = np.minimum(1., np.array(steps)/1500.)
    expected = dict(fixed=np.ones_like(r), linear=r, delay=(np.array(steps)>750),
                    cosine=np.sin(.5*np.pi*r)**2)
    records = []
    for schedule, weights in expected.items():
        cs = grid["values"][schedule]
        np.testing.assert_allclose(cs, cfg["c"]*weights, atol=1e-15, rtol=1e-12)
    for i, step in enumerate(steps):
        records.append(dict(step=step, **{k:grid["values"][k][i] for k in SCHEDULES}))
    return records


def header(run, full):
    cfg, state = read(run/"design.json"), read(run/"status.json")
    assert state["done"] and state["last"] == "complete"
    assert state["design"] == sha(run/"design.json") == (run/"run.lock").read_text() == LOCK
    assert tuple(cfg["seeds"]) == SEEDS and tuple(cfg["arms"]) == ARMS
    assert cfg["steps"] == [1500, 1500, 6000] and cfg["k"] == 2
    assert state["seconds"] <= cfg["seconds"] and len(state["shared"]) == 6
    assert state["count"] == len(state["picks"]) == 48 and len(state["files"]) == 163
    assert read(run/"locked.json") == state["picks"]
    assert sha(run/"locked.json") == state["files"]["locked.json"]
    for f, fingerprint in cfg["files"].items():
        actual = hashlib.sha256((ROOT/f).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        assert fingerprint == actual, f
    if full:
        for f, fingerprint in state["files"].items():
            assert sha(run/f) == fingerprint, f
    assert len(state["handoffs"]) == 48
    for seed in SEEDS:
        for arm in ARMS:
            key = f"{seed}/{arm}"
            source = arm.split("_")[0]
            assert state["handoffs"][key] == state["files"][f"{seed}/{source}.pt"]
        assert len({state["handoffs"][f"{seed}/{a}"] for a in ARMS}) == 2
    return cfg, state


def aggregate(rows):
    assert [(r["seed"], r["arm"]) for r in rows] == [(s, a) for s in SEEDS for a in ARMS]
    hits = np.asarray([r["hits"] for r in rows], dtype=int).reshape(len(SEEDS), len(ARMS))
    assert np.isin(hits, [0, 1, 2]).all()
    summary, pairs = [], []
    for j, arm in enumerate(ARMS):
        h = hits[:, j]
        summary.append(dict(arm=arm, hits=int(h.sum()), recall=float(h.mean()/2),
                            exact=int((h == 2).sum()), partial=int((h == 1).sum()),
                            missed=int((h == 0).sum())))
        if j:
            base = 0 if j <= len(SCHEDULES) else len(SCHEDULES)
            pairs.append(contrast(h, hits[:, base], arm, ARMS[base]))
    adj = 0.
    for i, row in enumerate(sorted(pairs, key=lambda r:r["p"])):
        adj = max(adj, min(1., row["p"]*(len(pairs)-i)))
        row["holm"] = adj
    return {"paired.csv":rows, "summary.csv":summary, "contrasts.csv":pairs}


def endpoints(run, full):
    cfg, state = header(run, full)
    rows = []
    with io.BytesIO() if full else zipfile.ZipFile(run/"endpoints.zip") as z:
        if not full:
            assert len(z.namelist()) == 48
        for seed in SEEDS:
            _, perm = inputs(seed, cfg)
            for arm in ARMS:
                key = f"{seed}/{arm}"
                path = key+"/endpoint.npz"
                blob = (run/path).read_bytes() if full else z.read(path)
                assert hashlib.sha256(blob).hexdigest() == state["files"][path]
                with np.load(io.BytesIO(blob), allow_pickle=False) as data:
                    stats = ranks(data["gate"], data["norm"], perm, state["picks"][key])
                rows.append(dict(seed=seed, arm=arm, **stats))
    return dict(aggregate(rows), **{"coefficients.csv":verify_coefficients(cfg)})


def diagnostics(raw, rows):
    import torch
    from .conditional_flow import ConditionalLabelEndpoint, basis32, spatial_basis

    def load(path):
        return torch.load(path, weights_only=True, map_location="cpu")

    torch.set_num_threads(4)
    cfg, status = read(raw/"design.json"), read(raw/"status.json")
    model = ConditionalLabelEndpoint(1024).eval()
    result = []
    with torch.inference_mode():
        for seed in SEEDS:
            x, perm = inputs(seed, cfg)
            x = torch.from_numpy(x)
            loc = np.argsort(perm)[:2].tolist()
            pre = load(raw/str(seed)/"x.pt")["model"]
            assert digest(**{k:v.numpy() for k, v in pre.items()}) == status["shared"][str(seed)]
            t = torch.zeros(len(x), 1)
            basis = basis32(spatial_basis(x), t)
            delta = basis32(spatial_basis(-x[:, loc]), t)-basis[:, loc]
            for arm in ARMS:
                for stage in STAGES:
                    source = arm.split("_")[0]
                    path = source+".pt" if stage == "warm" else f"{arm}/{stage}.pt"
                    state = load(raw/str(seed)/path)
                    model.load_state_dict(state["model"], strict=True)
                    if stage != "final":
                        opt = state["optimizer"]
                        expected = 1500 if stage == "warm" else 3000
                        assert all(int(p["step"]) == expected for p in opt["state"].values())
                        assert all(abs(g["lr"].item()-.001) < 1e-9 for g in opt["param_groups"])
                        if stage == "sparse":
                            for name in ("z", "dual"):
                                assert state[name].shape == (1024,) and torch.isfinite(state[name]).all()
                    g, norm = model.gate.detach(), model.column_norm()
                    if stage == "final":
                        with np.load(raw/str(seed)/arm/"endpoint.npz", allow_pickle=False) as f:
                            np.testing.assert_array_equal(g.numpy(), f["gate"])
                            np.testing.assert_allclose(norm.numpy(), f["norm"], rtol=2e-5, atol=1e-6)
                            norm = torch.from_numpy(f["norm"])
                    stats = ranks(g.numpy(), norm.numpy(), perm)
                    if stage == "final":
                        assert dict(seed=seed, arm=arm, **stats) == rows[len(result)//3]
                    first, tail = model.endpoint[0], model.endpoint[1:]
                    # Evaluate four paired sign flips, reusing the unaffected linear contributions.
                    h = first(torch.cat(((basis*g[:, None]).flatten(1), model.time(t), t), dim=1))
                    w = first.weight[:, :-17].reshape(128, 1024, 32)[:, loc, :]
                    d = delta*g[loc, None]
                    da, db = (d[:, j]@w[:, j].T for j in (0, 1))
                    pred = [tail(a) for a in (h, h+da, h+db, h+da+db)]
                    for cols, v in zip(([], loc[:1], loc[1:], loc), pred):
                        probe = x[:12].clone()
                        probe[:, cols] *= -1
                        torch.testing.assert_close(model(probe, t[:12], t[:12]), v[:12],
                                                   rtol=1e-4, atol=1e-4)
                    strength = (pred[0]-pred[1]-pred[2]+pred[3]).abs().mean().item()/4
                    assert np.isfinite(strength)
                    result.append(dict(seed=seed, arm=arm, stage=stage, interaction=strength, **stats))
            print("Full weights verified", seed, flush=True)
    return result


def export(raw, dest):
    outputs = endpoints(raw, True)
    stages = diagnostics(raw, outputs["paired.csv"])
    dest.mkdir(parents=True, exist_ok=False)
    run = dest/"run"
    run.mkdir()
    for name in ("design.json", "status.json", "locked.json", "run.lock"):
        shutil.copyfile(raw/name, run/name)
    with zipfile.ZipFile(run/"endpoints.zip", "x") as z:
        for seed in SEEDS:
            for arm in ARMS:
                path = f"{seed}/{arm}/endpoint.npz"
                z.writestr(zipfile.ZipInfo(path), (raw/path).read_bytes())
    for name, records in {**outputs, "trajectory.csv":stages}.items():
        (dest/name).write_bytes(csv_bytes(records))
    files = {f.relative_to(dest).as_posix(): sha(f) for f in sorted(dest.rglob("*")) if f.is_file()}
    receipt = dict(design=LOCK, endpoints=48, pretrains=6, warmups=12, stage_readouts=len(stages),
                   distinct_stage_models=108, files=files)
    (dest/"verification.json").write_bytes((json.dumps(receipt, indent=2)+"\n").encode())


def verify(dest):
    receipt = read(dest/"verification.json")
    assert receipt["design"] == LOCK and receipt["stage_readouts"] == 144
    for f, expected in receipt["files"].items():
        assert sha(dest/f) == expected, f
    outputs = endpoints(dest/"run", False)
    for name, records in outputs.items():
        assert (dest/name).read_bytes() == csv_bytes(records), name
    with (dest/"trajectory.csv").open(encoding="utf8", newline="") as f:
        stages = list(csv.DictReader(f))
    assert len(stages) == 144
    for i, row in enumerate(outputs["paired.csv"]):
        for j, stage in enumerate(STAGES):
            obs = stages[3*i+j]
            assert (int(obs["seed"]), obs["arm"], obs["stage"]) == (row["seed"], row["arm"], stage)
            assert math.isfinite(float(obs["interaction"]))
            if stage == "final":
                assert all(obs[k] == str(v) for k, v in row.items())
            if stage == "warm":
                reference = stages[3*(i-i%len(SCHEDULES))]
                assert dict(reference, arm=row["arm"]) == obs
    for name in ("summary.csv", "contrasts.csv"):
        print(csv_bytes(outputs[name]).decode(), end="")
    print("Verified 48 endpoints, seven paired contrasts and 12 shared handoffs.")


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--verify", type=Path, default=DOC)
    args = parser.parse_args()
    if args.export:
        export(args.raw, args.export)
    verify(args.export or args.verify)


if __name__ == "__main__":
    main()
