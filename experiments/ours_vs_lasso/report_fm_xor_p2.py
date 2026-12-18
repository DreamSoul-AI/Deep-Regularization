"""Read-only verification of the 30 XOR endpoints, or export from full local weights.

Default mode checks the lightweight evidence with NumPy. --export DIR additionally
needs PyTorch and the original local checkpoints. It writes only a new directory.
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


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT/"results/studies/fm_xor_p2_20261213"
DOC = ROOT/"docs/ours-vs-lasso/xor-p2"
LOCK = "d75385ecbba8fb6ab184ce69cba7d74c05557d32ea3d4bbec3b620afc691e748"
SEEDS = tuple(range(121471, 121477))
ARMS = ("fixed", "p2", "group", "reverse", "centered")
STAGES = ("warm", "sparse", "final")
RECOVERY = "84245a5b13ad0915cd279f175af4b8b7fdf04aeb420bfb873c955734967210f7"
INTERRUPTED = "397cea712067517d54a541af9f0555fcd39d0fce5f8fdd5ce1232b896fad6202"


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def read(f):
    return json.loads(f.read_bytes())


def digest(**values):
    h = hashlib.sha256()
    for name, v in sorted(values.items()):
        h.update(repr((name, v.shape, v.dtype.str)).encode("ascii"))
        h.update(np.ascontiguousarray(v).tobytes())
    return h.hexdigest()


def inputs(seed, cfg):
    r = np.random.RandomState(seed)
    raw = r.uniform(size=(1000, 1024))
    r.uniform(size=raw.shape)
    perm = r.permutation(1024)
    rows = np.random.default_rng(15).permutation(np.arange(167, 1000))[128:]
    x = (2*raw[rows][:, perm]-1).astype("f4")
    y = np.where(raw[rows, 0:1] > .5, raw[rows, 1:2] <= .5, raw[rows, 1:2] >= .5)
    y = (y.astype("f4")*2-1)
    assert cfg["samples"][str(seed)] == dict(train=digest(x=x, y=y, idx=rows),
                                            perm=digest(p=perm))
    return x, perm


def ranks(g, norm, perm, locked=None):
    assert g.shape == norm.shape == perm.shape == (1024,)
    score = np.abs(g)*norm
    assert np.isfinite(score).all() and np.all(norm >= 0)
    order = np.argsort(-score, kind="stable")
    if locked is not None:
        assert score[order[1]] > score[order[2]] and order[:2].tolist() == locked
    ids = perm[order]
    a, b = (np.argsort(ids)[:2]+1).tolist()
    hits = int(a <= 2)+int(b <= 2)
    return dict(hits=hits, recall=hits/2, exact=int(hits == 2), first=int(ids[0]),
                second=int(ids[1]), rank0=a, rank1=b)


def tables(rows):
    hits = np.asarray([r["hits"] for r in rows], dtype=int).reshape(len(SEEDS), len(ARMS))
    summary, comparisons = [], []
    for j, arm in enumerate(ARMS):
        h = hits[:, j]
        summary.append(dict(arm=arm, hits=int(h.sum()), recall=float(h.mean()/2),
                            exact=int((h == 2).sum()), partial=int((h == 1).sum()),
                            missed=int((h == 0).sum())))
        if j < 2:
            continue
        diff = h-hits[:, 1]
        w, l = int((diff > 0).sum()), int((diff < 0).sum())
        n = w+l
        prob = min(1., sum(math.comb(n, k) for k in range(min(w, l)+1))*2./2**n)
        comparisons.append(dict(arm=arm, control="p2", net_hits=int(diff.sum()),
                                delta_pp=float(diff.mean()*50), wins=w, ties=len(SEEDS)-n,
                                losses=l, p=prob, candidate=bool(diff.sum() >= 2 and w > l)))
    adjusted = 0.
    for i, row in enumerate(sorted(comparisons, key=lambda r: r["p"])):
        adjusted = max(adjusted, min(1., row["p"]*(len(comparisons)-i)))
        row["holm"] = adjusted
    return {"paired.csv": rows, "summary.csv": summary, "contrasts.csv": comparisons}


def check_recovery(run, status):
    audit = status["recovery"]
    assert audit["runner"] == (run/"continuation.lock").read_text() == RECOVERY
    source = Path(__file__).with_name("continue_fm_xor_p2.py")
    assert hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == RECOVERY
    assert sha(run/"interrupted.json") == audit["interrupted"] == INTERRUPTED
    before = read(run/"interrupted.json")
    assert before["design"] == LOCK and before["last"] == "121474/fixed"
    assert before["count"] == 15 and not before["done"]
    assert before["seconds"] == audit["interruption_after_seconds"] < status["seconds"]
    for field in ("picks", "shared", "files"):
        assert all(status[field][k] == v for k, v in before[field].items())
    snapshots = {
        "121474/fixed/warm.pt": "3fea1b178e8155c7160c945dcc2d898feb1caa237072dd42e1efd83916f736fc",
        "121474/fixed/sparse.pt": "eba1671a8de88216bdca12867d56a12c1b8c8a4a29d57f0606bbdc1d3e230e29",
    }
    assert audit["checked"] == list(snapshots)
    assert all(status["files"][k] == v for k, v in snapshots.items())


def check_header(run, original):
    cfg, status = (read(run/f) for f in ("design.json", "status.json"))
    assert sha(run/"design.json") == status["design"] == (run/"run.lock").read_text() == LOCK
    assert status["done"] and status["last"] == "complete" and status["seconds"] <= cfg["seconds"]
    assert status["count"] == len(status["picks"]) == 30 and len(status["shared"]) == 6
    assert tuple(cfg["seeds"]) == SEEDS and tuple(cfg["arms"]) == ARMS
    assert cfg["steps"] == [1500, 1500, 6000] and cfg["k"] == 2
    assert len(status["files"]) == 127 and read(run/"locked.json") == status["picks"]
    assert sha(run/"locked.json") == status["files"]["locked.json"]
    if "recovery" in status:
        check_recovery(run, status)
    for f, expected in cfg["files"].items():
        assert hashlib.sha256((ROOT/f).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == expected
    if original:
        for f, expected in status["files"].items():
            assert sha(run/f) == expected, f
    return cfg, status


def endpoints(run, original):
    cfg, status = check_header(run, original)
    rows = []
    with zipfile.ZipFile(run/"endpoints.zip") if not original else io.BytesIO() as z:
        if not original:
            assert len(z.namelist()) == 30
        for seed in SEEDS:
            _, perm = inputs(seed, cfg)
            for arm in ARMS:
                key = f"{seed}/{arm}"
                path = key+"/endpoint.npz"
                b = (run/path).read_bytes() if original else z.read(path)
                assert hashlib.sha256(b).hexdigest() == status["files"][path]
                with np.load(io.BytesIO(b), allow_pickle=False) as data:
                    out = ranks(data["gate"], data["norm"], perm, status["picks"][key])
                rows.append(dict(seed=seed, arm=arm, **out))
    return tables(rows)


def csv_bytes(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def diagnostics(run, rows):
    import torch
    from . import conditional_flow as flow

    torch.set_num_threads(4)
    cfg = read(run/"design.json")
    status = read(run/"status.json")
    model = flow.ConditionalLabelEndpoint(1024).eval()
    stage_rows = []
    with torch.inference_mode():
        for seed in SEEDS:
            x, perm = inputs(seed, cfg)
            x = torch.from_numpy(x)
            pos = np.argsort(perm)[:2].tolist()
            init = torch.load(run/str(seed)/"pretrain.pt", map_location="cpu", weights_only=True)
            assert digest(**{k: v.numpy() for k, v in init.items()}) == status["shared"][str(seed)]
            t = torch.zeros(len(x), 1)
            # At t=0 the label skip vanishes. Reuse the first-layer projections
            # for the 1,022 other columns and check against full forwards.
            basis = flow.basis32(flow.spatial_basis(x), t)
            delta = flow.basis32(flow.spatial_basis(-x[:, pos]), t)-basis[:, pos]
            for arm in ARMS:
                folder = run/str(seed)/arm
                for stage in STAGES:
                    weights = torch.load(folder/(stage+".pt"), map_location="cpu", weights_only=True)
                    model.load_state_dict(weights, strict=True)
                    g, norm = model.gate.detach(), model.column_norm()
                    if stage == "final":
                        with np.load(folder/"endpoint.npz", allow_pickle=False) as a:
                            np.testing.assert_array_equal(a["gate"], g.numpy())
                            np.testing.assert_allclose(a["norm"], norm.numpy(), rtol=2e-5, atol=1e-6)
                            norm = torch.from_numpy(a["norm"])
                    stats = ranks(g.numpy(), norm.numpy(), perm)
                    if stage == "final":
                        assert dict(seed=seed, arm=arm, **stats) == rows[len(stage_rows)//3]
                    first, tail = model.endpoint[0], model.endpoint[1:]
                    h = first(torch.cat(((basis*g[:, None]).flatten(1), model.time(t), t), dim=1))
                    w = first.weight[:, :-17].reshape(128, 1024, 32)[:, pos, :]
                    v = delta*g[pos, None]
                    d0, d1 = (v[:, j]@w[:, j].T for j in (0, 1))
                    outputs = [tail(z) for z in (h, h+d0, h+d1, h+d0+d1)]
                    for cols, out in zip(([], pos[:1], pos[1:], pos), outputs):
                        probe = x[:12].clone()
                        probe[:, cols] *= -1
                        torch.testing.assert_close(model(probe, t[:12], t[:12]), out[:12],
                                                   rtol=1e-4, atol=1e-4)
                    a, b, c, d = outputs
                    response = (a-b-c+d).abs().mean().item()/4
                    assert np.isfinite(response)
                    stage_rows.append(dict(seed=seed, arm=arm, stage=stage,
                                           interaction=response, **stats))
            print("Verified all checkpoints for", seed, flush=True)
    return stage_rows


def export(raw, dest):
    outcomes = endpoints(raw, True)
    stages = diagnostics(raw, outcomes["paired.csv"])
    dest.mkdir(parents=True, exist_ok=False)
    run = dest/"run"
    run.mkdir()
    names = ["design.json", "run.lock", "status.json", "locked.json"]
    if "recovery" in read(raw/"status.json"):
        names.extend(["interrupted.json", "continuation.lock"])
    for name in names:
        shutil.copyfile(raw/name, run/name)
    with zipfile.ZipFile(run/"endpoints.zip", mode="x") as z:
        for seed in SEEDS:
            for arm in ARMS:
                name = f"{seed}/{arm}/endpoint.npz"
                z.writestr(zipfile.ZipInfo(name), (raw/name).read_bytes())
    for name, table in {**outcomes, "trajectory.csv": stages}.items():
        (dest/name).write_bytes(csv_bytes(table))
    files = {f.relative_to(dest).as_posix(): sha(f) for f in sorted(dest.rglob("*")) if f.is_file()}
    receipt = dict(design=LOCK, training_jobs=30, shared_pretrains=6,
                   checkpoint_readouts=len(stages), files=files)
    (dest/"verification.json").write_bytes((json.dumps(receipt, indent=2)+"\n").encode())


def verify(dest):
    receipt = read(dest/"verification.json")
    assert receipt["design"] == LOCK and receipt["checkpoint_readouts"] == 90
    for f, fingerprint in receipt["files"].items():
        assert sha(dest/f) == fingerprint, f
    outputs = endpoints(dest/"run", False)
    for name, records in outputs.items():
        assert (dest/name).read_bytes() == csv_bytes(records), name
    with (dest/"trajectory.csv").open(encoding="utf-8", newline="") as f:
        stages = list(csv.DictReader(f))
    assert len(stages) == 90
    for i, row in enumerate(outputs["paired.csv"]):
        for j, label in enumerate(STAGES):
            obs = stages[3*i+j]
            assert (int(obs["seed"]), obs["arm"], obs["stage"]) == (row["seed"], row["arm"], label)
            assert math.isfinite(float(obs["interaction"]))
            if label == "final":
                assert all(obs[k] == str(v) for k, v in row.items())
    for name in ("summary.csv", "contrasts.csv"):
        print(csv_bytes(outputs[name]).decode(), end="")
    print("Verified 30 terminal selections, 90 stage records and all paired contrasts.")


def visibility(dest):
    """Count updates with at least one jointly unmasked pair after locking."""
    import torch
    from . import fm_xor_p2 as exp

    torch.set_num_threads(1)
    cfg, _ = check_header(dest/"run", False)
    masks = exp.make_masks(exp.ref.training_draws()["u"])
    assert {a: digest(m=m.numpy()) for a, m in masks.items()} == cfg["masks"]
    records = []
    for seed in SEEDS:
        _, perm = inputs(seed, cfg)
        for arm, mask in masks.items():
            kept = (mask.numpy()[..., perm < 2] != 0).all(axis=-1).reshape(1500, -1)
            seen = kept.any(axis=1)
            records.append(dict(seed=seed, arm=arm, first750=int(seen[:750].sum()),
                                last750=int(seen[750:].sum()), updates=int(seen.sum()),
                                row_draws=int(kept.sum())*(256//kept.shape[1])))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--verify", type=Path, default=DOC)
    parser.add_argument("--visibility", type=Path, help="Write joint mask counts to a new CSV.")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    if args.export:
        export(args.raw, args.export)
    dest = args.export or args.verify
    verify(dest)
    if args.visibility:
        counts = csv_bytes(visibility(dest))
        with args.visibility.open("xb") as f:
            f.write(counts)


if __name__ == "__main__":
    main()
