"""Audit the portable ablation evidence using Python's standard library only."""
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read_rows(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify():
    rows = read_rows(HERE / "results.jsonl")
    manifest = read(HERE / "manifest.json")
    receipt = read(HERE / "verification.json")
    for name in ("manifest", "results"):
        suffix = "jsonl" if name == "results" else "json"
        # The execution receipt used Windows file bytes. Git may check out LF.
        raw = (HERE / f"{name}.{suffix}").read_bytes()
        lf = raw.replace(b"\r\n", b"\n")
        assert receipt[f"{name}_sha256"] in {sha256(data).hexdigest() for data in (lf, lf.replace(b"\n", b"\r\n"))}
    cells = ["".join(bits) for bits in product("01", repeat=3)]
    schedules = list(manifest["arms"])
    matrix = {(r["cell"], r["arm"], r["fold"]): r for r in rows}
    assert set(matrix) == set(product(cells, schedules, range(6)))
    assert len(rows) == 96 and sum(r["source"] == "new" for r in rows) == 72
    for row in rows:
        case = manifest["cases"][row["fold"]]
        assert row["support"] == case["support"] and row["data_sha256"] == case["sha256"]
        for metric in (row["metrics"], row["epoch120"]):
            selected = metric["selected"]
            assert len(selected) == len(set(selected)) <= 2
            assert len(set(selected) & set(case["support"])) / 2 == metric["recall"]
            assert all(1 <= rank <= 512 for rank in metric["true_ranks"])
    for cell, directory in [("000", "warmup-20261130"), ("111", "legacy-recipe-20261130")]:
        for old in read_rows(HERE.parent / directory / "results.jsonl"):
            row = matrix[cell, old["arm"], old["fold"]]
            assert row["source"] != "new"
            assert all(old[k] == row[k] for k in ("checkpoint_sha256", "data_sha256", "metrics", "epoch120"))
    stored = read(HERE / "summary.json")
    for arm in schedules:
        sums = {c: sum(Fraction(matrix[c, arm, f]["metrics"]["recall"]) for f in range(6)) / 6 for c in cells}
        assert {c: float(v) for c, v in sums.items()} == stored[arm]["mean_recall"]
        for i, name in enumerate(manifest["factors"]):
            paired = []
            result = stored[arm]["effects"][name]
            for off in cells:
                if off[i] == "0":
                    on = off[:i] + "1" + off[i+1:]
                    # Compare within each fold first, then average across folds.
                    differences = [matrix[on, arm, f]["metrics"]["recall"] - matrix[off, arm, f]["metrics"]["recall"] for f in range(6)]
                    mean = sum(differences) / 6
                    assert isclose(mean, result["paired_differences"][f"{off}->{on}"], abs_tol=1e-14)
                    paired.append(mean)
            assert isclose(sum(paired) / 4, result["mean"], abs_tol=1e-14)
    print("Verified 96 paired rows, both historical endpoints and all factorial contrasts.")


if __name__ == "__main__":
    verify()
