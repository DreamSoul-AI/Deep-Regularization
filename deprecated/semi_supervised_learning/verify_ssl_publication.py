"""Verify the published summaries from Git files only. No GPU or raw data required."""
import csv
import hashlib
import json
from itertools import product
from math import isclose
from pathlib import Path
from statistics import fmean


RECORD = Path(__file__).resolve().parents[2] / "docs/记录 Records/研究记录 Research Record"
RESULTS = RECORD / "20261226-ssl-two-columns"
CLOSEOUT = RECORD / "20261226-ssl-volume-closeout"


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def read_csv(path, count):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == count, (path.name, len(rows)))
    return rows


def check_earlier_results():
    manifest = json.loads((CLOSEOUT / "closeout-manifest.json").read_bytes())
    require(len(manifest) == 16, "incomplete high-dimensional results")
    for name, digest in manifest.items():
        require(Path(name).name == name, name)
        require(hashlib.sha256((CLOSEOUT / name).read_bytes()).hexdigest() == digest, name)
    read_csv(RECORD / "20261224-xy-bootstrap-ranking512/round-rankings.csv", 432)
    for name, n in [("folds", 36), ("real-only-replay", 36), ("softmatch-phase", 36),
                    ("consistency-folds", 252), ("few-noise-folds", 2268)]:
        read_csv(RESULTS / (name + ".csv"), n)


def key(row):
    return row["task"], int(row["k"]), int(row["d"]), row["method"]


def verify_grid():
    cells = list(product(("ring", "xor"), (2, 3, 5, 8, 10, 20, 40, 70), (2, 7, 12, 32, 64, 128)))
    pairs = list(product(range(3), range(6)))
    by_group = {}
    for row in read_csv(RESULTS / "final-grid-folds.csv", 5184):
        group = by_group.setdefault(key(row), {})
        pair = int(row["seed"]), int(row["fold"])
        require(pair not in group, ("duplicate", key(row), pair))
        require(isclose(int(row["correct"]) / int(row["n_test"]), float(row["accuracy"])), pair)
        group[pair] = row
    summary = {key(r): r for r in read_csv(RESULTS / "final-grid-summary.csv", 288)}
    expected = {(*cell, method) for cell in cells for method in ("plain", "fix", "soft")}
    require(set(summary) == set(by_group) == expected, "grid does not match protocol")
    for method in ("plain", "fix", "soft"):
        gains, passes = [], 0
        for cell in cells:
            group = by_group[*cell, method]
            plain = by_group[*cell, "plain"]
            require(set(group) == set(plain) == set(pairs), cell)
            require(all(group[p]["n_test"] == plain[p]["n_test"] and
                        group[p]["near_n"] == plain[p]["near_n"] for p in pairs), cell)
            diffs = [100 * (float(group[p]["accuracy"]) - float(plain[p]["accuracy"])) for p in pairs]
            seeds = [fmean(diffs[i:i + 6]) for i in (0, 6, 12)]
            gain = fmean(diffs)
            delta_nll = fmean(float(group[p]["nll"]) - float(plain[p]["nll"]) for p in pairs)
            passed = int(gain >= 1 and min(seeds) > 0 and delta_nll <= 0)
            near_gain = sum(int(group[p]["near_correct"]) - int(plain[p]["near_correct"]) for p in pairs)
            published = summary[*cell, method]
            values = dict(gain_pp=gain, seed0=seeds[0], seed1=seeds[1], seed2=seeds[2],
                          nll_diff=delta_nll, near_gain=near_gain, meets_rule=passed)
            for name, value in values.items():
                require(isclose(float(published[name]), value, abs_tol=1e-9), (cell, method, name))
            gains.append(gain)
            passes += passed
        print(f"{method}: {fmean(gains):+.6f} pp, {passes}/{len(cells)} meet the rule")


if __name__ == "__main__":
    check_earlier_results()
    verify_grid()
