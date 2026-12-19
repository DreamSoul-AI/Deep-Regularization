"""Verify paired ranking pilots against their checkpoints and original case files."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

import torch
import numpy as np

from .ranking_candidate_gates import TASKS
from .ranking_seed_sweep import SEEDS, digest
from .summarize_ranking_penalty_sweep import readout
from .summarize_ranking_seed_sweep import paired_summary
from .train_ranking_penalty_sweep import sha256, write_json
from src.deep_regularization.global_gate_admm import normalize_fold
from src.deep_regularization.hierarchical_admm import hierarchy_violation

DIMENSIONS = (128, 512)
GATE_MODES = ("shared", "effective", "per_sample")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verified_state(receipt, case_path, case):
    result = load(receipt)
    checkpoint = receipt.with_suffix(".pt")
    assert result["case_sha256"] == sha256(case_path) and result["checkpoint_sha256"] == sha256(checkpoint), receipt
    assert result["support"] == case["support"].tolist(), receipt
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert state["config"] == result["config"] and state["mode"] == result["mode"], receipt
    train, held_out = case["train"], case["test"]
    assert state["train_ids"].tolist() == train.tolist() and not np.intersect1d(train, held_out).size, receipt
    _, mean_, std = normalize_fold(case["x"][train][:, case["permutation"]])
    np.testing.assert_array_equal(mean_, state["mean"].numpy())
    np.testing.assert_array_equal(std, state["std"].numpy())
    assert state["trace"][-1] == result["final"] and state["z"].isfinite().all(), receipt
    return result, state


def verify_gate(result, state, support):
    gate, z = state["model"]["gate"], state["z"]
    assert gate.shape == z.shape == state["dual"].shape and gate.isfinite().all()
    rows = len(state["train_ids"]) if result["mode"] == "per_sample" else 1
    assert len(gate) == result["gate_rows"] == rows
    magnitude = gate.abs().mean(0)
    scores = {"gate": magnitude, "effective": magnitude * state["model"]["layers.1.weight"].norm(dim=0)}
    if result.get("local_deletion"):
        local = state["local_deletion_losses"]
        assert local.shape == (len(state["train_ids"]), gate.shape[1]) and local.isfinite().all()
        scores["deletion"] = local.abs().mean(0)
    assert result["rankings"] == {mode: readout(values.numpy(), support) for mode, values in scores.items()}
    assert result["final"]["active_z"] == int(z.count_nonzero())
    assert result["active_z_columns"] == int(z.ne(0).any(0).sum())
    result["mean_active_z_per_row"] = result["final"]["active_z"] / rows
    result["gate_row_std_mean"] = float(gate.std(dim=0, correction=0).mean())


def verify_lassonet(result, state, support):
    score = state["z"].norm(dim=0)
    assert result["ranking"] == readout(score.numpy(), support) and result["final"]["active_z"] == int(score.count_nonzero())
    model, config = state["model"], state["config"]
    M = config["hierarchy"]
    assert result["anchor"] == state["anchor"]
    assert float(hierarchy_violation(model["skip.weight"], model["layers.0.weight"], M)) == result["final"]["raw_hierarchy_violation"]
    assert result["max_copy_hierarchy_violation"] <= 1e-6
    assert float(hierarchy_violation(state["export_skip"], state["export_first"], M)) <= 1e-6
    assert not state["export_skip"][:, score == 0].any() and not state["export_first"][:, score == 0].any()
    if result["mode"] == "pqi":
        result["max_prox_kkt_residual"] = max(row["prox_kkt_residual"] for row in state["trace"])
        assert np.isfinite(result["max_prox_kkt_residual"])


def summarize(rows, group_keys, measure):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in group_keys)].append(row)
    return [dict(zip(group_keys, group), folds=len(items), **measure(items)) for group, items in sorted(groups.items())]


def gate_metrics(rows):
    return dict(recall={name: mean(row["rankings"][name]["recall"] for row in rows) for name in rows[0]["rankings"]},
                mean_active_z_per_row=mean(row["mean_active_z_per_row"] for row in rows),
                mean_gate_row_std=mean(row["gate_row_std_mean"] for row in rows),
                mean_primal=mean(row["final"]["primal"] for row in rows))


def lasso_metrics(rows):
    return dict(recall=mean(row["ranking"]["recall"] for row in rows),
                mean_active_z=mean(row["final"]["active_z"] for row in rows),
                empty_folds=sum(row["final"]["active_z"] == 0 for row in rows),
                mean_primal=mean(row["final"]["primal"] for row in rows),
                max_raw_hierarchy_violation=max(row["final"]["raw_hierarchy_violation"] for row in rows),
                max_copy_hierarchy_violation=max(row["max_copy_hierarchy_violation"] for row in rows),
                max_export_hierarchy_violation=max(row["export_hierarchy_violation"] for row in rows),
                max_prox_kkt_residual=max((row.get("max_prox_kkt_residual", 0) for row in rows), default=0))


def verify_replicated_gates(runs, penalty_sweep):
    rows = []
    for seed in SEEDS:
        for task in TASKS:
            for fold in range(6):
                name = f"{task}-fold{fold}"
                folder = runs / "replication-cases" / str(seed)
                case_path = folder / f"{name}.npz"
                checkpoint = folder / f"{name}-column_norm.pt"
                warm_hash = sha256(checkpoint)
                original = load(penalty_sweep / f"0.1-{seed}" / f"{name}.json")
                assert original["checkpoint_sha256"] == warm_hash
                with np.load(case_path, allow_pickle=False) as case:
                    assert original["data_sha256"] == digest(case)
                    model = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
                    initial = readout((model["gate"].abs() * model["layers.1.weight"].norm(dim=0)).numpy(), case["support"])
                    for mode in ("shared", "per_sample"):
                        out = runs / "replication" / str(seed) / mode / f"{name}.json"
                        row, state = verified_state(out, case_path, case)
                        assert row["warm_checkpoint_sha256"] == warm_hash and row["local_deletion"]
                        verify_gate(row, state, case["support"])
                        rows.append(dict(data_seed=seed, legacy_start=initial, **row))
    by_task = {}
    for task in TASKS:
        initial = [r["legacy_start"]["recall"] for r in rows if r["task"] == task and r["mode"] == "shared"]
        task_rows = [r for r in rows if r["task"] == task]
        seed_pairs = {}
        for seed in SEEDS:
            shared = [r for r in task_rows if r["data_seed"] == seed and r["mode"] == "shared"]
            sample = [r for r in task_rows if r["data_seed"] == seed and r["mode"] == "per_sample"]
            seed_pairs[str(seed)] = dict(legacy_start=mean(r["legacy_start"]["recall"] for r in shared),
                shared=gate_metrics(shared)["recall"], per_sample=gate_metrics(sample)["recall"])
        by_task[task] = dict(folds_per_mode=len(initial), legacy_start=mean(initial),
            shared=gate_metrics([r for r in task_rows if r["mode"] == "shared"])["recall"],
            per_sample=gate_metrics([r for r in task_rows if r["mode"] == "per_sample"])["recall"],
            per_sample_minus_start=paired_summary([r["per_sample"]["effective"] - r["legacy_start"] for r in seed_pairs.values()]),
            per_sample_minus_shared=paired_summary([r["per_sample"]["effective"] - r["shared"]["effective"] for r in seed_pairs.values()]),
            by_seed=seed_pairs)
    return rows, dict(data_seeds=SEEDS, by_task=by_task)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", required=True, type=Path)
    p.add_argument("--cases-128", required=True, type=Path)
    p.add_argument("--cases-512", required=True, type=Path)
    p.add_argument("--anchors", nargs="+", default=("0.25", "0.5"))
    p.add_argument("--pqi-extra", nargs="+", default=("0.75", "1"))
    p.add_argument("--penalty-sweep", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parents[2]
    dashboard = root / "docs/ranking-dashboard"
    original_cases = {128: load(dashboard / "score-readout/128/cases.json"), 512: load(dashboard / "512/cases.json")}
    baselines = {128: load(root / "docs/记录 Records/研究记录 Research Record/20261128-baseline-repairs/128/summary.json"),
                 512: load(dashboard / "512/summary.json")}
    gate_rows, lasso_rows, start_rows, scout_rows = [], [], [], []
    for dim, directory in zip(DIMENSIONS, (args.cases_128, args.cases_512)):
        for task in TASKS:
            for fold in range(6):
                name = f"{task}-fold{fold}"
                case_path = directory / f"{name}.npz"
                assert sha256(case_path) == original_cases[dim][name]["sha256"], case_path
                with np.load(case_path, allow_pickle=False) as case:
                    support = case["support"]
                    checkpoint = directory / f"{name}-column_norm.pt"
                    start = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
                    gate = start["gate"].abs()
                    start_rows.append(dict(stage="legacy_start", dimension=dim, task=task, fold=fold,
                        rankings={"gate": readout(gate.numpy(), support),
                                  "effective": readout((gate * start["layers.1.weight"].norm(dim=0)).numpy(), support)}))
                    for stage in ("cold", "warm-start"):
                        run = args.runs if stage == "cold" else args.runs / stage
                        for mode in GATE_MODES:
                            row, state = verified_state(run / mode / str(dim) / f"{name}.json", case_path, case)
                            if stage == "warm-start":
                                assert row["warm_checkpoint_sha256"] == sha256(checkpoint)
                            verify_gate(row, state, support)
                            gate_rows.append(dict(stage=stage, **row))
                    dense_start = None
                    for factor in args.anchors:
                        anchored = []
                        for mode in ("l1", "pqi"):
                            receipt = args.runs / f"anchor-{factor}" / mode / str(dim) / f"{name}.json"
                            row, state = verified_state(receipt, case_path, case)
                            assert row["config"]["anchor_multiplier"] == float(factor)
                            verify_lassonet(row, state, support)
                            anchored.append(row["anchor"]["warm_sha256"])
                            lasso_rows.append(dict(factor=factor, **row))
                        assert anchored[0] == anchored[1], (dim, task, fold, factor)
                        if dense_start is None:
                            dense_start = anchored[0]
                        assert anchored[0] == dense_start
                    for factor in args.pqi_extra:
                        receipt = args.runs / f"anchor-{factor}" / "pqi" / str(dim) / f"{name}.json"
                        row, state = verified_state(receipt, case_path, case)
                        assert row["config"]["anchor_multiplier"] == float(factor) and row["anchor"]["warm_sha256"] == dense_start
                        verify_lassonet(row, state, support)
                        lasso_rows.append(dict(factor=factor, **row))
                    strong, state = verified_state(args.runs / "l1" / str(dim) / f"{name}.json", case_path, case)
                    verify_lassonet(strong, state, support)
                    scout_rows.append(dict(factor="1", **strong))
                    if fold == 0:
                        for factor in ("0.00390625", "0.015625", "0.0625", "0.125", "0.75"):
                            receipt = args.runs / f"anchor-{factor}" / "l1" / str(dim) / f"{name}.json"
                            scout, state = verified_state(receipt, case_path, case)
                            verify_lassonet(scout, state, support)
                            scout_rows.append(dict(factor=factor, **scout))
                        for factor in ("1.5", "2"):
                            receipt = args.runs / f"anchor-{factor}" / "pqi" / str(dim) / f"{name}.json"
                            scout, state = verified_state(receipt, case_path, case)
                            verify_lassonet(scout, state, support)
                            scout_rows.append(dict(factor=factor, **scout))
    baseline_metrics = {str(dim): {mode: {task: baselines[dim][mode]["tasks"][task]["recall_at_k"] for task in TASKS}
                                  for mode in ("lassonet", "rf")} for dim in DIMENSIONS}
    gate_readout = load(args.runs / "gate-readout/summary.json")
    frozen_folds = [dict(penalty=c, **row) for c in ("0.05", "0.1") for row in load(args.runs / "gate-readout" / f"folds-{c}.json")]
    assert len(frozen_folds) == 240
    replicated, replication_summary = verify_replicated_gates(args.runs, args.penalty_sweep)
    result = dict(gate_readout=gate_readout, recorded_case_seed=0, baselines=baseline_metrics,
                  legacy_start=summarize(start_rows, ("dimension", "task"), lambda items: dict(
                      recall={key: mean(r["rankings"][key]["recall"] for r in items) for key in ("gate", "effective")})),
                  gate_fits=summarize(gate_rows, ("stage", "mode", "dimension", "task"), gate_metrics),
                  gate_replication=replication_summary,
                  lassonet_fits=summarize(lasso_rows, ("factor", "mode", "dimension", "task"), lasso_metrics),
                  anchor_scout=summarize(scout_rows, ("mode", "factor", "dimension", "task"), lasso_metrics))
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "summary.json", result)
    with (args.output / "verified_folds.jsonl").open("w", encoding="utf-8") as out:
        for phase, rows in (("gate_readout", frozen_folds), ("legacy_start", start_rows), ("gate_fits", gate_rows),
                            ("gate_replication", replicated), ("lassonet_fits", lasso_rows), ("anchor_scout", scout_rows)):
            for row in rows:
                out.write(json.dumps(dict(phase=phase, **row)) + "\n")
    print(f"Verified {len(gate_rows) + len(replicated)} fitted gate models, {len(lasso_rows)} fitted LassoNet models and {len(frozen_folds)} paired original checkpoints")


if __name__ == "__main__":
    main()
