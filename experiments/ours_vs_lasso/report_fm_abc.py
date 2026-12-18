"""Recompute paired FM results from the saved gate vectors, norms and test predictions."""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

import abc_inputs as inputs
import fm_abc as study


ROOT = inputs.STUDY
READOUTS = (("early_", 3000), ("", 9000))


def rank(scores, targets):
    k = len(targets)
    order = np.lexsort((np.arange(len(scores)), -scores))
    cutoff = scores[order[k - 1]]
    strict = np.flatnonzero(scores > cutoff)
    equal = np.flatnonzero(scores == cutoff)
    open_slots = k - len(strict)
    must = len(np.intersect1d(targets, strict))
    possible = len(np.intersect1d(targets, equal))
    hits = len(np.intersect1d(targets, order[:k]))
    lower = must + max(0, open_slots - (len(equal) - possible))
    upper = must + min(open_slots, possible)
    assert lower <= hits <= upper
    return dict(hits=hits, low=lower, high=upper, boundary_tie=int(len(equal) > open_slots),
                selected=" ".join(map(str, order[:k])))


def difference_interval(delta):
    """A paired difference on the two-signal task is in {-1, -.5, 0, .5, 1}."""
    assert np.isin(delta, [-1, -.5, 0, .5, 1]).all()
    # E[d] = (P[d>=.5] + P[d>=1] - P[d<=-.5] - P[d<=-1])/2.
    low = high = 0.
    for sign in (1, -1):
        for level in (.5, 1.):
            n = int(np.sum(sign * delta >= level))
            ci = binomtest(n, len(delta)).proportion_ci(confidence_level=1 - .05 / 4, method="exact")
            low += ci.low if sign == 1 else -ci.high
            high += ci.high if sign == 1 else -ci.low
    assert low / 2 <= np.mean(delta) <= high / 2
    return low / 2, high / 2


def verify_case(key, case, arms, files):
    ds, percent, seed = key.split("-")
    synthetic = ds in inputs.SYNTHETIC
    k, d = case["k"], case["x"].shape[1]
    targets = case["support"] if synthetic else np.arange(k)
    if synthetic:
        recovered = np.logical_xor(*[case["x"][case["ids"], j] < 0 for j in targets])
        np.testing.assert_array_equal(recovered, case["y"])
    paired_states = set()
    results = []
    for arm in arms:
        path = ROOT / key / arm
        values, log = study.load_fit(path)
        assert (log["case"], log["arm"]) == (key, arm)
        assert log["labeled"] == len(case["ids"])
        assert log["x_pool"] == {"A": 0, "B": len(case["ids"]), "C": len(case["x"]),
                                 "D": len(case["x"])}[arm]
        assert log["x_steps"] == (0 if arm == "A" else 1500)
        assert log["supervised_steps"] == 9000
        paired_states.add((log["initial"], log["supervised_rng"]))
        assert all(x.shape == (d,) and np.isfinite(x).all() for x in values.values())
        assert set(values) == {"gate", "norm", "scores", "z", "dual",
                               "early_gate", "early_norm", "early_scores"}
        for name in ("fit.json", "scores.npz"):
            files[str((path / name).relative_to(ROOT))] = study.sha(path / name)
        for prefix, step in READOUTS:
            gate, norm = values[prefix + "gate"], values[prefix + "norm"]
            assert (norm >= 0).all()
            scores = np.abs(gate) * norm
            np.testing.assert_array_equal(scores, values[prefix + "scores"])
            ranking = rank(scores, targets)
            entry = dict(task=ds, percent=int(percent), seed=int(seed), step=step, arm=arm,
                         labeled=log["labeled"], x_pool=log["x_pool"], k=k, **ranking,
                         recall_at_2="", retained_fraction="", noise="", correct="", n="", accuracy="")
            if synthetic:
                entry["recall_at_2"] = ranking["hits"] / k
            else:
                entry["retained_fraction"] = ranking["hits"] / k
                entry["noise"] = k - ranking["hits"]
                if step == 9000:
                    pred_file = path / "mlp.npy"
                    pred = np.load(pred_file)
                    assert pred.shape == case["test_y"].shape
                    assert np.isin(pred, np.arange(case["classes"])).all()
                    files[str(pred_file.relative_to(ROOT))] = study.sha(pred_file)
                    correct = int(np.sum(pred == case["test_y"]))
                    entry.update(correct=correct, n=len(pred), accuracy=correct / len(pred))
            results.append(entry)
    assert len(paired_states) == 1
    return results


def aggregate(rows, arms):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = row["task"], row["percent"], row["step"]
        groups[key][row["arm"]].append(row)
    means, contrasts = [], []
    for (ds, percent, step), group in groups.items():
        base = dict(task=ds, percent=percent, step=step)
        first = [r["seed"] for r in group["A"]]
        synthetic = ds in inputs.SYNTHETIC
        assert len(set(first)) == len(first) == (6 if synthetic else 3)
        metrics = ["recall_at_2"] if synthetic else ["noise", "retained_fraction"]
        if not synthetic and step == 9000:
            metrics.append("accuracy")
        for metric in metrics:
            samples = {}
            for arm in arms:
                assert [r["seed"] for r in group[arm]] == first
                v = np.array([r[metric] for r in group[arm]], dtype=float)
                samples[arm] = v
                means.append(dict(**base, metric=metric, arm=arm, n=len(v), mean=v.mean(),
                                  exact=int((v == 1).sum()) if synthetic else "",
                                  by_instance=" ".join(f"{a:.6g}" for a in v)))
            pairs = ["CB", "BA", "CA"] + (["CD", "DB"] if "D" in arms else [])
            for left, right in pairs:
                delta = samples[left] - samples[right]
                low, high = difference_interval(delta) if synthetic else ("", "")
                contrasts.append(dict(**base, metric=metric, difference=f"{left}-{right}",
                                      n=len(delta), mean=delta.mean(), ci95_low=low, ci95_high=high,
                                      positive=int((delta > 0).sum()), same=int((delta == 0).sum()),
                                      negative=int((delta < 0).sum()),
                                      by_instance=" ".join(f"{a:.6g}" for a in delta)))
    return means, contrasts


def write_table(path, records):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--masked", action="store_true")
    args = parser.parse_args()
    design = ROOT / "design.json"
    manifest = json.loads(design.read_text())
    assert study.freeze(args.data) == manifest
    arms = (*study.ARMS, "D") if args.masked else study.ARMS
    rows = []
    files = {"design.json": study.sha(design)}
    for key, case in inputs.cases(args.data):
        rows.extend(verify_case(key, case, arms, files))
    means, contrasts = aggregate(rows, arms)
    assert len(rows) == 2 * len(arms) * len(manifest["cases"])
    folder = ROOT / ("comparison" if args.masked else "abc")
    folder.mkdir(exist_ok=True)
    for name, records in (("instances", rows), ("means", means), ("contrasts", contrasts)):
        write_table(folder / (name + ".csv"), records)
    summary = dict(fits=len(rows) // 2, readouts=len(rows),
                   boundary_ties=sum(r["boundary_tie"] for r in rows),
                   ambiguous=sum(r["low"] != r["high"] for r in rows),
                   paired_groups=len(manifest["cases"]), artifacts=files)
    if args.masked:
        prior = json.loads((ROOT / "abc/verification.json").read_text())
        assert all(files[k] == v for k, v in prior["artifacts"].items())
    study.write_record(folder / "verification.json", summary)
    print({k: v for k, v in summary.items() if k != "artifacts"})
    for record in means:
        if record["metric"] in ("recall_at_2", "noise", "accuracy") and record["step"] == 9000:
            print(*[record[k] for k in ("task", "percent", "metric", "arm", "by_instance")])


if __name__ == "__main__":
    main()
