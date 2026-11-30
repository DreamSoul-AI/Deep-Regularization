"""Report authenticated saved-outcome exploration and freeze future predictions.

No evidence re-audit or scientific worker launch. Root supplies evidence.json,
rows.json and a prewritten analysis_specification.json in the new analysis root.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import shutil
import sys

SOURCE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SOURCE_ROOT))
from experiments.deep_regularization import relationship_models as model

FAMILIES = (*model.MODEL_IDS, "constant", "zero")
LABELS = {"product": "Product", "product_lr": "Product + LR (anisotropic)",
          "full3d": "Full 3D (anisotropic)", "quadratic_additive": "Additive quadratic",
          "quadratic_full": "Pairwise quadratic", "constant": "Training mean", "zero": "Always zero"}
COHORT_LABELS = {"main_nested_cv": "Main: nested smoothing CV", "upper_C": "Upper-C: retrospective",
                 "scaling": "Larger scales: retrospective", "all_development_cv": "All data: development CV"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def future_configs():
    return [{"config_id": f"rel_c{ci}_r{ri}_l{li}", "C": C, "rho": rho, "lr": lr}
            for ci, C in enumerate((.02, .08)) for ri, rho in enumerate((1., 4.))
            for li, lr in enumerate((.0002, .001, .005))]


def _cell_record(cell, task):
    return {"task": task, "config_id": cell["cell_id"],
            **{k: cell[k] for k in model.PARAMETERS},
            "region": cell["region"], "instance_recalls": cell["instance_recalls"],
            "source_job_ids": cell["source_job_ids"], "target": cell["mean_recall_at_2"]}


def fold_records(artifact, scope, nested):
    records = []
    for task in model.TASKS:
        table = artifact["tasks"][task][scope]
        cells, targets = table["training_cells"], table["training_mean_recall_at_2"]
        for fold_index, fold in enumerate(table["cv_folds"]):
            constant = sum(targets[i] for i in fold["train_indices"])/len(fold["train_indices"])
            models = {}
            for family in model.MODEL_IDS:
                fitted = table["models"][family]
                record = fitted["nested_cv"]["folds"][fold_index] if nested else fitted["cv_oof"][fold_index]
                if record["fold_id"] != fold["fold_id"] or record["test_indices"] != fold["test_indices"]:
                    raise ValueError("Model folds are not matched")
                models[family] = record["predictions"]
            for position, cell_index in enumerate(fold["test_indices"]):
                records.append({**_cell_record(cells[cell_index], task), "outer_fold": fold["fold_id"],
                                "predictions": {**{f: models[f][position] for f in model.MODEL_IDS},
                                                "constant": constant, "zero": 0.}})
    return records


def extra_records(artifact, region):
    records = []
    for task in model.TASKS:
        main = artifact["tasks"][task]["main"]
        constant = sum(main["training_mean_recall_at_2"])/125
        cells = [cell for cell in artifact["tasks"][task]["all_development"]["training_cells"]
                 if cell["region"] == region]
        configs = [{"config_id": c["cell_id"], "task": task, **{k: c[k] for k in model.PARAMETERS}} for c in cells]
        predictions = model.predict_relationships(artifact, configs, training_scope="main")
        indexed = {(r["config_id"], r["model_id"]): r for r in predictions}
        for cell in cells:
            records.append({**_cell_record(cell, task),
                            "predictions": {**{f: indexed[cell["cell_id"], f]["predicted_recall_at_2"] for f in model.MODEL_IDS},
                                            "constant": constant, "zero": 0.},
                            "support": {f: indexed[cell["cell_id"], f]["support"] for f in model.MODEL_IDS}})
    return records


def score(records, cohort):
    for record in records:
        if set(record["predictions"]) != set(FAMILIES) or record["target"] != sum(record["instance_recalls"])/2:
            raise ValueError("Incomplete matched prediction record")
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in record["predictions"].values()):
            raise ValueError("Invalid model prediction")
        record["absolute_errors"] = {f: abs(record["target"]-p) for f, p in record["predictions"].items()}
    tasks = []
    for task in model.TASKS:
        group = [r for r in records if r["task"] == task]
        tasks.append({"cohort": cohort, "task": task, "scored_cases": len(group),
                      "unique_configurations": len({r["config_id"] for r in group}),
                      "zero_target_cases": sum(r["target"] == 0 for r in group),
                      "models": {f: {"mae": sum(r["absolute_errors"][f] for r in group)/len(group),
                                     "worst_error": max(r["absolute_errors"][f] for r in group),
                                     "per_instance_deviation": [sum(abs(r["predictions"][f]-r["instance_recalls"][i])
                                                                    for r in group)/len(group) for i in (0, 1)]}
                                 for f in FAMILIES}})
    tasks.append({"cohort": cohort, "task": "macro", "scored_cases": len(records),
                  "unique_configurations": sum(t["unique_configurations"] for t in tasks),
                  "models": {f: {"mae": sum(t["models"][f]["mae"] for t in tasks)/2,
                                 "worst_error": max(t["models"][f]["worst_error"] for t in tasks)} for f in FAMILIES}})
    return tasks


def aliasing(artifact):
    import numpy as np
    output, counterexamples = [], []
    for task in model.TASKS:
        for scope in ("main", "all_development"):
            cells = artifact["tasks"][task][scope]["training_cells"]
            for representation in ("product", "product_lr"):
                groups = defaultdict(list)
                for cell in cells:
                    key = (round(math.log10(cell["C"])+math.log10(cell["rho"]), 12),)
                    if representation == "product_lr":
                        key += (round(math.log10(cell["lr"]), 12),)
                    groups[key].append(cell)
                total_error, ranges, group_records = 0., [], []
                for key, group in sorted(groups.items()):
                    values = [c["mean_recall_at_2"] for c in group]
                    median = float(np.median(values))
                    error = sum(abs(v-median) for v in values)
                    total_error += error
                    spread = max(values)-min(values)
                    ranges.append(spread)
                    group_records.append({"coordinates": list(key), "count": len(group), "median": median,
                                          "range": spread, "absolute_error_sum": error,
                                          "cell_ids": [c["cell_id"] for c in group]})
                    if representation == "product_lr" and spread > 0:
                        low, high = min(group, key=lambda c: c["mean_recall_at_2"]), max(group, key=lambda c: c["mean_recall_at_2"])
                        counterexamples.append({"task": task, "scope": scope, "log10_product": key[0],
                                                "log10_lr": key[1], "mean_recall_range": spread,
                                                "low": _cell_record(low, task), "high": _cell_record(high, task),
                                                "group": [_cell_record(c, task) for c in sorted(group, key=lambda c: c["C"])]})
                output.append({"task": task, "scope": scope, "representation": representation,
                               "cells": len(cells), "groups": len(groups),
                               "repeated_groups": sum(len(g) > 1 for g in groups.values()),
                               "conflicting_groups": sum(v > 0 for v in ranges), "maximum_observed_range": max(ranges),
                               "empirical_minimum_mae": total_error/len(cells), "group_records": group_records})
    counterexamples.sort(key=lambda row: (-row["mean_recall_range"], row["task"], row["scope"], row["log10_product"], row["log10_lr"]))
    return {"definition": "Minimum MAE on observed paired-cell means for any deterministic response of the stated rounded coordinates, attained by each group's median",
            "limits": "Empirical descriptive aliasing bound on previously seen points only; not a population impossibility result or evidence about unobserved datasets; log-coordinate equality rounded to 12 decimals",
            "summaries": output, "same_product_and_lr_counterexamples": counterexamples}


def freeze_predictions(artifact, root):
    configs = future_configs()
    predictions = model.predict_relationships(artifact, configs)
    for config in configs:
        for task in model.TASKS:
            targets = artifact["tasks"][task]["all_development"]["training_mean_recall_at_2"]
            for family, value in (("constant", sum(targets)/len(targets)), ("zero", 0.)):
                predictions.append({**config, "task": task, "model_id": family, "training_scope": "all_development",
                                    "predicted_recall_at_2": value, "unclipped_prediction": value, "support": None})
    expected = {(c["config_id"], task, family) for c in configs for task in model.TASKS for family in FAMILIES}
    if len(predictions) != 168 or {(r["config_id"], r["task"], r["model_id"]) for r in predictions} != expected:
        raise ValueError("Future prediction identity coverage differs from fixed design")
    return {"schema": "relationship_predictions_v1", "metric": "mean_recall_at_2", "before_new_training": True,
            "training_scope": "all_development", "models_sha256": sha(root/"models.json"),
            "development_rows_sha256": sha(root/"rows.json"), "analysis_specification_sha256": sha(root/"analysis_specification.json"),
            "families": list(FAMILIES), "configs": configs,
            "limits": "Point estimates learned from two previously observed datasets per task; future old-instance and fresh-instance assessment must remain separate; no fitted uncertainty",
            "rows": predictions}


def figures(root, assessment, aliases, forecasts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    directory = root/"figures"
    directory.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.4), constrained_layout=True)
    for ax, cohort in zip(axes, ("main_nested_cv", "upper_C", "scaling")):
        indexed = {r["task"]: r for r in assessment if r["cohort"] == cohort}
        matrix = np.asarray([[100*indexed[t]["models"][f]["mae"] for t in (*model.TASKS, "macro")] for f in FAMILIES])
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=75, aspect="auto")
        ax.set_xticks(range(3), ("Ring", "XOR", "Macro"))
        ax.set_yticks(range(7), [LABELS[f] for f in FAMILIES])
        ax.set_title(COHORT_LABELS[cohort])
        for i, j in np.ndindex(matrix.shape):
            ax.text(j, i, f"{matrix[i,j]:.1f}", ha="center", va="center", color="white" if matrix[i,j] > 47 else "black")
    fig.suptitle("Recall@2 estimation MAE (percentage points; lower is better)\nSaved-outcome exploration; cohorts kept separate")
    fig.savefig(directory/"01_retrospective_errors.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for ax, task in zip(axes, model.TASKS):
        example = next(r for r in aliases["same_product_and_lr_counterexamples"] if r["task"] == task and r["scope"] == "all_development")
        cells = example["group"]
        xs = np.arange(len(cells))
        ax.plot(xs, [r["target"] for r in cells], "o-", color="#102c54", label="Paired mean")
        ax.scatter(xs-.07, [r["instance_recalls"][0] for r in cells], marker="x", color="#e58820", label="Instance 1")
        ax.scatter(xs+.07, [r["instance_recalls"][1] for r in cells], marker="+", color="#258571", label="Instance 2")
        ax.set_xticks(xs, [f"C={r['C']:.4g}\nrho={r['rho']:.4g}" for r in cells])
        ax.set_ylim(-.05, 1.05)
        ax.set_ylabel("Top-K recovery (Recall@2)")
        ax.set_title(f"{task.upper()}: fixed C*rho={10**example['log10_product']:.4g}, LR={10**example['log10_lr']:.4g}")
        ax.legend(loc="best", fontsize=8)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Equal product and learning rate can retain different observed recovery\nStrongest saved counterexample per task; no fresh-data claim")
    fig.savefig(directory/"02_same_product_lr_counterexamples.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(13.5, 7.5), constrained_layout=True)
    configs = forecasts["configs"]
    for ax, task in zip(axes, model.TASKS):
        indexed = {(r["config_id"], r["model_id"]): r["predicted_recall_at_2"] for r in forecasts["rows"] if r["task"] == task}
        matrix = np.asarray([[indexed[c["config_id"], f] for c in configs] for f in FAMILIES])
        ax.imshow(matrix, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
        ax.set_yticks(range(7), [LABELS[f] for f in FAMILIES])
        ax.set_xticks(range(12), [c["config_id"].replace("rel_", "") for c in configs], rotation=30, ha="right")
        for i, j in np.ndindex(matrix.shape):
            ax.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center", fontsize=8, color="white" if matrix[i,j] > .65 else "black")
        ax.set_title(task.upper())
    fig.suptitle("Frozen forecasts for the fixed 12-setting experiment\nPredicted mean Recall@2; these are predictions, not new outcomes")
    fig.savefig(directory/"03_frozen_predictions.png", dpi=170)
    plt.close(fig)


def markdown(root, artifact, assessment, aliases, forecasts):
    lines = ["# Exploring the C, rho and learning-rate relationship", "",
             "**Saved-outcome exploration; Top-K Recall@2 only.** All 600 existing outcomes have already been inspected. The response models describe observed parameter behavior; they do not establish a governing law.", "",
             "## Matched retrospective error", "", "MAE is in percentage points of the paired mean Recall@2. Each cohort is kept separate; macro averages Ring and XOR equally.", "",
             "| Assessment | Task | Product | Product + LR | Full 3D | Additive quadratic | Pairwise quadratic | Training mean | Zero |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in assessment:
        if row["cohort"] == "all_development_cv":
            continue
        lines.append(f"| {COHORT_LABELS[row['cohort']]} | {row['task']} | "+" | ".join(f"{100*row['models'][f]['mae']:.2f}" for f in FAMILIES)+" |")
    lines += ["", "![Retrospective errors](figures/01_retrospective_errors.png)", "", "## What adding coordinates changes", "",
              "The anisotropic product-plus-learning-rate model includes infinite learning-rate bandwidth: it can exactly recover product-only behavior. Unlike the previous isotropic comparison, adding a coordinate therefore does not force that coordinate to influence distances. Full 3D retains the C/rho information lost by the product. Additive and pairwise quadratic models compare six main terms against nine terms that also include log-coordinate interactions.", "",
              "| Task | Fitting scope | Product+LR bandwidths (product, LR) | Full 3D bandwidths (C, rho, LR) | Development-selected family |",
              "|---|---|---|---|---|"]
    for task in model.TASKS:
        for scope in ("main", "all_development"):
            table = artifact["tasks"][task][scope]
            band = lambda name: ", ".join("infinity (ignored)" if v is None else str(v) for v in table["models"][name]["fitted"]["bandwidths"])
            lines.append(f"| {task} | {scope} | {band('product_lr')} | {band('full3d')} | {table['nominated_model']} |")
    lines += ["", "Candidate counts differ: product 9, product+LR 36, full3D 81, additive quadratic 5, pairwise quadratic 5. Main nested CV tunes candidates within each outer training set, but cannot undo choosing these model families after observing historical results.", "",
              "## What a product coordinate necessarily loses on these observed points", "",
              "For every set of identical represented coordinates, the median paired outcome minimizes absolute error. Pooling those within-group errors gives an empirical minimum MAE for any deterministic function of those coordinates on this saved set. This is a descriptive finite-data bound, not a population impossibility theorem. Log-coordinate equality uses rounding to 12 decimals.", "",
              "| Task | Saved scope | Coordinates | Cells / groups | Conflicting groups | Minimum empirical MAE (pp) | Largest observed recovery range (pp) |",
              "|---|---|---|---:|---:|---:|---:|"]
    for row in aliases["summaries"]:
        lines.append(f"| {row['task']} | {row['scope']} | {row['representation']} | {row['cells']} / {row['groups']} | {row['conflicting_groups']} | {100*row['empirical_minimum_mae']:.2f} | {100*row['maximum_observed_range']:.1f} |")
    lines += ["", "![Saved counterexamples](figures/02_same_product_lr_counterexamples.png)", "",
              "Both instance outcomes are retained in the counterexamples. Differences between paired means can reflect parameter effects on these particular training runs; they do not identify a population law from two datasets.", "",
              "## All-data development selection and frozen next-step predictions", "",
              "After assessing main-only fits, each response model is separately fitted to all 150 saved paired cells per task. The following development CV scores use these already-seen outcomes and are not another external validation set.", "",
              "| Task | Product | Product + LR | Full 3D | Additive quadratic | Pairwise quadratic | Training mean | Zero |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in assessment:
        if row["cohort"] == "all_development_cv":
            lines.append(f"| {row['task']} | "+" | ".join(f"{100*row['models'][f]['mae']:.2f}" for f in FAMILIES)+" |")
    lines += ["", "![Frozen predictions](figures/03_frozen_predictions.png)", "",
              "The 12 parameter settings were fixed before these new outcomes: C={0.02,0.08}, rho={1,4}, LR={0.0002,0.001,0.005}. IDs c0/c1, r0/r1 and l0/l1/l2 index those lists in order. predictions.json stores 168 forecasts: 12 settings x 2 tasks x 7 predictors, saved before new training. Old-instance and fresh-instance results must be assessed separately; no response model may be refitted using those outcomes.", "",
              "## Evidence and limits", "",
              "- Main nested assessment: 15 outer parameter-plane holdouts; 14 inner level holdouts on each 100-cell training set. Held-out counts weight inner MAE, so every cell contributes three times. Both original instances are aggregated before any split.",
              "- Upper-C and larger-scale scores use only main-fitted models. Their outcomes never enter these fits; nevertheless all were already observed, so these comparisons remain retrospective.",
              "- Main and all-data training-mean baselines are estimated within their applicable training folds; zero forecasts are fixed.",
              "- Only two previously observed datasets per task underlie these 600 rows. Repeated hyperparameters and folds do not create new independent datasets. Per-instance deviations and worst errors are in summary.json.",
              "- Kernel responses can return toward their training mean outside support. Quadratic responses can extrapolate sharply and are clipped to [0,1]. No predictive confidence intervals are claimed.",
              "- Numeric parameters, every candidate score, selected OOF predictions, nested fits and source identities are saved. evidence.json is the separately supplied source audit; provenance.json and completion.json bind the new artifacts.",
              "- No previous frozen report, result or source was modified, and this script launches no neural training.", ""]
    (root/"SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


def run(root):
    root = Path(root).resolve()
    if (root/"completion.json").exists():
        raise FileExistsError("Completed analysis is closed")
    for required in ("rows.json", "evidence.json", "analysis_specification.json"):
        if not (root/required).is_file():
            raise FileNotFoundError(root/required)
    inputs = {name: sha(root/name) for name in ("rows.json", "evidence.json", "analysis_specification.json")}
    payload = read(root/"rows.json")
    rows = payload["rows"] if isinstance(payload, dict) else payload
    artifact = model.fit_relationships(rows)
    write(root/"models.json", artifact)
    records = {"main_nested_cv": fold_records(artifact, "main", True),
               "upper_C": extra_records(artifact, "upper_C"), "scaling": extra_records(artifact, "scaling"),
               "all_development_cv": fold_records(artifact, "all_development", False)}
    assessment = [row for cohort, values in records.items() for row in score(values, cohort)]
    aliases = aliasing(artifact)
    forecasts = freeze_predictions(artifact, root)
    write(root/"records.json", records)
    write(root/"aliasing.json", aliases)
    write(root/"predictions.json", forecasts)
    summary = {"analysis_id": root.name, "metric": "mean_recall_at_2", "post_outcome_development": True,
               "assessment": assessment, "nominated_models": {t: artifact["tasks"][t]["all_development"]["nominated_model"] for t in model.TASKS},
               "fixed_future_configurations": future_configs(), "future_prediction_rows": len(forecasts["rows"])}
    write(root/"summary.json", summary)
    print(json.dumps({"first_results": summary, "aliasing": [{k:v for k,v in r.items() if k != 'group_records'} for r in aliases['summaries']]}, allow_nan=False), flush=True)
    figures(root, assessment, aliases, forecasts)
    markdown(root, artifact, assessment, aliases, forecasts)
    source_files = ["experiments/deep_regularization/analyze_relationship.py", "experiments/deep_regularization/relationship_models.py",
                    "experiments/deep_regularization/predictive_model.py", "tests/study/test_relationship_models.py"]
    source_hashes = {}
    for name in source_files:
        target = root/"source_snapshot"/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SOURCE_ROOT/name, target)
        source_hashes[name] = sha(target)
    if any(sha(root/name) != digest for name, digest in inputs.items()):
        raise ValueError("Supplied analysis input changed during reporting")
    generated = ["models.json", "records.json", "aliasing.json", "predictions.json", "summary.json", "SUMMARY.md"]
    generated += [str(path.relative_to(root)).replace("\\", "/") for path in sorted((root/"figures").glob("*.png"))]
    outputs = {name: sha(root/name) for name in generated}
    timestamp = datetime.now(timezone.utc).isoformat()
    provenance = {"analysis_id": root.name, "created_utc": timestamp, "input_sha256": inputs,
                  "source_sha256": source_hashes, "output_sha256": outputs,
                  "output_hashes": {**inputs, **outputs,
                                    **{f"source_snapshot/{name}": digest for name, digest in source_hashes.items()}},
                  "packages": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "matplotlib", "threadpoolctl")},
                  "scientific_jobs_launched": 0, "new_predictions_before_training": True}
    write(root/"provenance.json", provenance)
    write(root/"completion.json", {"status": "complete", "completed_utc": timestamp,
                                   "analysis_id": root.name, "input_sha256": inputs,
                                   "output_sha256": outputs, "provenance_sha256": sha(root/"provenance.json"),
                                   "development_rows": 600, "future_predictions": 168})
    print(json.dumps({"status": "complete", "root": str(root), "models_sha256": outputs['models.json'],
                      "predictions_sha256": outputs['predictions.json']}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    run(parser.parse_args().root)
