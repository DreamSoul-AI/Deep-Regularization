"""Reconstruct support, verify the matched schedules, and score every saved readout."""
import csv
from collections import defaultdict
from io import StringIO
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import quad
from scipy.special import ndtr
from scipy.stats import binomtest

from . import fm_label_path as training
from . import flow_dimension_dag as common


OUT = training.OUT
ARMS = training.ARMS
STEPS = (3000, 9000)


def write_rows(path, records):
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    common.atomic(path, buffer.getvalue())


def check_inputs(job):
    """Reproduce the data directly from independent draws and the benchmark rule."""
    dim = job["dim"]
    rng = np.random.RandomState(job["seed"])
    raw = rng.rand(1000, dim)
    if job["task"] == "xor":
        label = (raw[:, 0] >= .5) != (raw[:, 1] >= .5)
    else:
        radius = np.linalg.norm(raw[:, :2] - .5, axis=1)
        ring = np.abs(radius - .35) <= .0704
        xor = (raw[:, 2] - .5) * (.5 - raw[:, 3]) >= .0337
        label = ring | xor
    rng.rand(1000, dim)
    perm = rng.permutation(dim)
    rows = np.random.default_rng(15).permutation(np.arange(167, 1000))[128:]
    assert len(np.unique(rows)) == 705 and min(rows) >= 167
    data = dict(x=(2 * raw[rows][:, perm] - 1).astype(np.float32),
                y=np.where(label[rows, None], 1, -1).astype(np.float32),
                permutation=perm, rows=rows)
    assert common.digest(data) == job["input_hash"]
    return perm


def schedule_check(dim):
    rng = torch.Generator().manual_seed(17)
    draws = [(torch.randint(705, (256,), generator=rng), torch.rand((256, 1), generator=rng),
              torch.randn((256, 1), generator=rng)) for _ in range(9000)]
    rows, uniform, gaussian = [torch.stack(series) for series in zip(*draws)]
    mask = torch.rand((3000, dim), generator=torch.Generator().manual_seed(19))
    key = common.digest(dict(rows=rows.numpy(), uniform=uniform.numpy(), noise=gaussian.numpy(),
                             masks=2 * (mask > .5).float().numpy()))
    return key, uniform


def path_weights(uniform):
    """Separate endpoint parameterization from the information in the label input."""
    rows = []
    ranges = {"FM-low": (0., .5), "FM-high": (.5, 1.), "FM-full": (0., 1.)}
    for arm in ARMS:
        t = training.time_grid(arm, uniform).double()
        scale = t.square() + (1 - t).square()
        w = torch.ones_like(t) if arm == "Direct" else (1 - t).square() / scale
        # For Y in {-1,+1}, the probability that Y_t has the wrong sign is
        # Phi(-t/(1-t)) for either label. This calculation uses no fitted model.
        flip = ""
        if arm in ranges:
            lo, hi = ranges[arm]
            flip = quad(lambda a: ndtr(-a / (1 - a)), lo, hi)[0] / (hi - lo)
        elif arm == "FM-0":
            flip = .5
        velocity = "" if arm == "Direct" else float((1 - t).square().mean())
        rows.append(dict(arm=arm, t_min=float(t.min()), t_max=float(t.max()),
                         correction_weight=float(w.mean()), velocity_weight=velocity,
                         theoretical_sign_flip=flip))
    return rows


def evaluate_arm(path, job, perm, arm):
    k = job["k"]
    support = np.flatnonzero(perm < k)
    with np.load(path) as data:
        assert set(data.files) == {"gate", "norm", "scores", "z", "dual"}
        for name in data.files:
            dim = job["dim"]
            expected = (dim,) if name in ("z", "dual") else (18, dim)
            assert data[name].shape == expected and np.isfinite(data[name]).all()
        assert np.all(data["norm"] >= 0)
        scores = np.abs(data["gate"]) * data["norm"]
        np.testing.assert_array_equal(scores, data["scores"])
    for index, values in enumerate(scores, 1):
        result = common.metrics(values, support)
        order = np.lexsort((np.arange(len(values)), -values))
        selected = perm[order[:k]]
        assert order[:k].tolist() == result["selected"]
        hits = int((selected < k).sum())
        assert hits == result["hits"] and result["low"] <= hits <= result["high"]
        ring = int((selected < 2).sum()) if k == 4 else 0
        yield dict(task=job["task"], dim=dim, seed=job["seed"], arm=arm, step=index * 500,
                   k=k, hits=hits, recall=hits / k, exact=int(hits == k),
                   ring_hits=ring if k == 4 else "", xor_hits=hits - ring,
                   tie=int(result["boundary_tie"]), low=result["low"], high=result["high"],
                   original_columns=" ".join(map(str, selected)))


def verify():
    design = common.read(OUT / "design.json")
    key = common.sha(OUT / "design.json")
    status = common.read(OUT / "status.json")
    assert status["completed"] == status["total"] == 60 and status["design"] == key
    assert design["arms"] == list(ARMS)
    assert len(design["jobs"]) == 12
    for path, expected in design["files"].items():
        assert common.sha(Path(path)) == expected
    hashes = {"design.json": key, "status.json": common.sha(OUT / "status.json")}
    schedules = {}
    rows = []
    for job in design["jobs"]:
        perm = check_inputs(job)
        folder = OUT / job["key"]
        initial = folder / "pretrain.pt"
        state = training.load(initial)
        assert state["design"] == key and state["case"] == job
        assert torch.all(state["state"]["gate"] == 1)
        assert all(torch.isfinite(t).all() for t in state["state"].values())
        shared = common.sha(initial)
        hashes[initial.relative_to(OUT).as_posix()] = shared
        if job["dim"] not in schedules:
            draw_key, uniform = schedule_check(job["dim"])
            schedules[job["dim"]] = draw_key
        for arm in ARMS:
            path = folder / (arm + ".npz")
            meta = folder / (arm + ".json")
            record = common.read(meta)
            assert record == dict(case=job["key"], arm=arm, steps=9000, start=shared,
                                  schedule=schedules[job["dim"]], design=key, sha256=common.sha(path))
            for saved in (meta, path):
                hashes[saved.relative_to(OUT).as_posix()] = common.sha(saved)
            rows.extend(evaluate_arm(path, job, perm, arm))
    assert len(rows) == 1080 and len(hashes) == 134
    return rows, hashes, path_weights(uniform)


def aggregate(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row["task"], row["step"]][row["arm"]].append(row)
    means, differences = [], []
    pairs = [(arm, "Direct") for arm in ARMS[1:]]
    pairs += [("FM-full", arm) for arm in ARMS[1:4]] + [("FM-low", "FM-high")]
    for (task, step), group in groups.items():
        base = dict(task=task, step=step)
        ids = [r["seed"] for r in group["Direct"]]
        assert len(set(ids)) == len(ids) == 6
        for arm in ARMS:
            sample = group[arm]
            assert [r["seed"] for r in sample] == ids
            k = sample[0]["k"]
            recall = np.asarray([r["recall"] for r in sample])
            means.append(dict(**base, arm=arm, k=k, recall_pct=100 * recall.mean(),
                              sd_pp=100 * recall.std(ddof=1), exact=sum(r["exact"] for r in sample),
                              hits=" ".join(str(r["hits"]) for r in sample),
                              ring_pct=50 * np.mean([r["ring_hits"] for r in sample]) if k == 4 else "",
                              xor_pct=50 * np.mean([r["xor_hits"] for r in sample]),
                              tied=sum(r["tie"] for r in sample)))
        if step not in STEPS:
            continue
        for a, b in pairs:
            delta = np.array([left["recall"] - right["recall"]
                              for left, right in zip(group[a], group[b])]) * 100
            wins, losses = int((delta > 0).sum()), int((delta < 0).sum())
            primary = (a, b, step) == ("FM-full", "Direct", 9000)
            p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.
            differences.append(dict(**base, left=a, right=b, mean_pp=delta.mean(), wins=wins,
                                    ties=len(ids)-wins-losses, losses=losses, sign_p=p if primary else "",
                                    holm_p="", by_seed_pp=" ".join(f"{x:g}" for x in delta)))
    first, second = sorted((d for d in differences if d["sign_p"] != ""), key=lambda d: d["sign_p"])
    first["holm_p"] = min(1., 2 * first["sign_p"])
    second["holm_p"] = max(first["holm_p"], second["sign_p"])
    return means, differences


def main():
    torch.set_num_threads(1)
    rows, hashes, weights = verify()
    means, differences = aggregate(rows)
    for name, records in [("trajectory", rows), ("means", means), ("contrasts", differences),
                          ("endpoint_weights", weights)]:
        write_rows(OUT / (name + ".csv"), records)
    common.save(OUT / "verification.json", dict(fits=60, cases=12, total_readouts=len(rows),
                                                boundary_ties=sum(r["tie"] for r in rows),
                                                ambiguous=sum(r["low"] != r["high"] for r in rows),
                                                artifacts=hashes))
    for m in means:
        if m["step"] in STEPS:
            print(m["task"], m["step"], m["arm"], m["hits"], round(m["recall_pct"], 2))


if __name__ == "__main__":
    main()
