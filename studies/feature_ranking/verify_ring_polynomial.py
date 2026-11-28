"""Verify the paired polynomial Ring fits and write evidence for the dashboard."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

import torch
import numpy as np
from sklearn.metrics import average_precision_score

from .ranking_lassonet_path import NATIVE
from .ranking_polynomial import cross_readouts, gate_readouts, parent_scores
from .summarize_ranking_penalty_sweep import load, readout
from .train_ranking_penalty_sweep import sha256, write_json


def verify_lassonet(row):
    scores = np.asarray(row["channel_scores"])
    if row["basis"] == "square":
        assert scores.shape == (1024,)
        scores = parent_scores(scores)
    np.testing.assert_array_equal(row["scores"], scores)
    assert row["path"][0]["penalty"] == 0 and row["path"][-1]["active"] == 0
    penalties = [h["penalty"] for h in row["path"][1:]]
    assert penalties[0] == NATIVE["lambda_start"]
    np.testing.assert_allclose(np.divide(penalties[1:], penalties[:-1]), NATIVE["path_multiplier"], atol=1e-12, rtol=0)
    return {"path": scores}


def correlation_ranks(x, y, support):
    x, y = x - x.mean(0), y - y.mean()
    score = np.abs(y @ x) / (np.linalg.norm(y) * np.linalg.norm(x, axis=0))
    return (np.argsort(np.argsort(-score, kind="stable"))[support] + 1).tolist()


def verify_gate_extension(cases, square_gate, runs, same_cases):
    """Reload the frozen Gate models for the raw XOR control and cross-term comparison."""
    results = {}
    for task, bases in (("xor", ("linear", "square", "cross")), ("ring", ("cross",))):
        results[task] = {}
        for basis in bases:
            folds = []
            for fold in range(6):
                name = f"{task}-fold{fold}"
                case_path = cases / f"{name}.npz"
                reference_path = square_gate / f"{name}.pt"
                receipt_path = runs / f"gate-{basis}-{name}.json"
                checkpoint = reference_path if basis == "square" else receipt_path.with_suffix(".pt")
                receipt = load(receipt_path)
                assert (receipt["task"], receipt["fold"], receipt["basis"]) == (task, fold, basis)
                assert receipt["case_sha256"] == sha256(case_path) == same_cases[name]["sha256"]
                assert receipt["reference_sha256"] == sha256(reference_path)
                assert receipt["checkpoint_sha256"] == sha256(checkpoint)

                reference = torch.load(reference_path, map_location="cpu", weights_only=True)
                state = reference if basis == "square" else torch.load(checkpoint, map_location="cpu", weights_only=True)
                assert state["config"] == reference["config"] == receipt["config"]
                assert all(torch.equal(state["initial"][key], value) for key, value in reference["initial"].items())
                if basis == "linear":
                    assert not state["model"]["square_weight"].any()
                with np.load(case_path, allow_pickle=False) as case:
                    support = case["support"]
                    inputs = case["x"][:, case["permutation"]][case["train"]]
                assert support.tolist() == receipt["support"] == same_cases[name]["support"]
                np.testing.assert_array_equal(state["mean"].numpy(), inputs.mean(0))
                np.testing.assert_array_equal(state["std"].numpy(), inputs.std(0) + 1e-8)

                scores = gate_readouts(state)
                if basis == "cross":
                    scores.update(cross_readouts(state, inputs))
                assert scores.keys() == receipt["scores"].keys() == receipt["rankings"].keys()
                for key, score in scores.items():
                    np.testing.assert_array_equal(score, receipt["scores"][key])
                    assert np.isfinite(score).all() and readout(score, support) == receipt["rankings"][key]
                identity = {key: receipt[key] for key in ("case_sha256", "reference_sha256", "checkpoint_sha256")}
                folds.append(dict(fold=fold, support=support.tolist(), **identity, rankings=receipt["rankings"]))
            averages = {key: mean(fold["rankings"][key]["recall"] for fold in folds) for key in scores}
            results[task][basis] = dict(recall=averages, folds=folds)
    return dict(dimension=512, data_seed=0, results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--square-gate", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--gate-extension-runs", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parents[2]
    same_cases = load(root / "docs/ranking-dashboard/512/cases.json")
    baseline = load(root / "docs/ranking-dashboard/512/summary.json")
    rows = []
    correlation = []
    grouped = defaultdict(list)
    for fold in range(6):
        name = f"ring-fold{fold}"
        case_hash = sha256(args.cases / f"{name}.npz")
        assert case_hash == same_cases[name]["sha256"]
        with np.load(args.cases / f"{name}.npz", allow_pickle=False) as case:
            truth = case["support"]
            assert truth.tolist() == same_cases[name]["support"]
            # These are 2*X-1 benchmark inputs, so ring radii are doubled.
            ring_radius2 = np.square(case["x"][:, case["permutation"][truth]]).sum(1)
            from_squares = ((2 * (0.35 - 0.1151))**2 <= ring_radius2) & (ring_radius2 <= (2 * (0.35 + 0.1151))**2)
            assert np.array_equal(from_squares, case["y"])
            train = case["train"]
            inputs = case["x"][train][:, case["permutation"]]
            standardized = (inputs - inputs.mean(0)) / (inputs.std(0) + 1e-8)
            correlation.append(dict(fold=fold, linear=correlation_ranks(standardized, case["y"][train], truth),
                                    square=correlation_ranks(standardized**2, case["y"][train], truth)))
        square_checkpoint = args.square_gate / f"{name}.pt"
        square = torch.load(square_checkpoint, map_location="cpu", weights_only=True)
        for method in ("gate", "lassonet"):
            for basis in ("linear", "square"):
                file = args.runs / f"{method}-{basis}-{name}.json"
                row = load(file)
                assert (row["fold"], row["method"], row["basis"], row["case_sha256"]) == (fold, method, basis, case_hash)
                assert row["support"] == truth.tolist()
                if method == "gate":
                    checkpoint = square_checkpoint if basis == "square" else file.with_suffix(".pt")
                    assert row["checkpoint_sha256"] == sha256(checkpoint)
                    state = square if basis == "square" else torch.load(checkpoint, map_location="cpu", weights_only=True)
                    assert row["config"] == state["config"] == square["config"]
                    if basis == "linear":
                        assert all(torch.equal(state["initial"][k], v) for k, v in square["initial"].items())
                        assert not state["model"]["square_weight"].any()
                    scores = gate_readouts(state)
                    for key, values in scores.items():
                        np.testing.assert_array_equal(row["scores"][key], values)
                else:
                    scores = verify_lassonet(row)
                labels = np.isin(np.arange(512), truth)
                for key, values in scores.items():
                    rank = row["rankings"][key]
                    assert np.isfinite(values).all() and rank == readout(values, truth)
                    order = np.argsort(-values, kind="stable")
                    rank["support_ranks"] = (np.argsort(order)[truth] + 1).tolist()
                    rank["ap"] = float(average_precision_score(labels, values))
                    grouped[method, basis, key].append(rank)
                rows.append(row)
    results = [dict(method=method, basis=basis, readout=key, folds=len(scores),
                    recall=mean(r["recall"] for r in scores), ap=mean(r["ap"] for r in scores),
                    fully_recovered=sum(r["recall"] == 1 for r in scores))
               for (method, basis, key), scores in grouped.items()]
    saved_baselines = {key: baseline[key]["tasks"]["ring"]["recall_at_k"] for key in ("rf", "lassonet")}
    assert next(row["recall"] for row in results if (row["method"], row["basis"], row["readout"])
                == ("gate", "square", "effective")) == baseline["effective_gate_oct9_reference"]["tasks"]["ring"]["recall_at_k"]
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "summary.json", dict(task="ring", dimension=512, data_seed=0,
               squared_radius_labels_exact=True, train_correlation_ranks=correlation,
               saved_linear_baselines=saved_baselines, results=results))
    evidence_path = args.output / "verified-folds.jsonl"
    temporary = evidence_path.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    temporary.replace(evidence_path)
    print(f"Verified {len(rows)} model/fold results for 512-D Ring on identical data")
    if args.gate_extension_runs is not None:
        extension = verify_gate_extension(args.cases, args.square_gate, args.gate_extension_runs, same_cases)
        write_json(args.output / "gate-extension-summary.json", extension)
        print("Verified 24 Gate model/fold results for the raw XOR and cross-term comparisons")


if __name__ == "__main__":
    main()
