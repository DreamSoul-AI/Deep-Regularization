"""Read-only assessment of predictions frozen before scale-validation outcomes.

Only controller-accepted Recall@2 is used. The primary target is the mean of
the two declared instances; an incomplete pair never supplies a target or error.
This module never imports a fitter or training code.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from experiments.deep_regularization import study as common

FAMILIES = ("constant", "alpha", "alpha_beta", "learned_index", "full3d")
COMPACT = ("alpha", "alpha_beta", "learned_index")
TASKS = ("ring", "xor")
TERMINAL = ("complete", "stopped_failure", "stopped_budget", "stopped_interrupted")
PATH_LABELS = {"joint": "C, rho increase; learning rate fixed",
               "inverse_lr": "C, rho increase; learning rate decreases",
               "all_up": "C, rho, learning rate increase"}


def _number(value, name, low=0., high=1.):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Nonfinite or nonnumeric {name}")
    if not low <= value <= high:
        raise ValueError(f"Out-of-range {name}")
    return float(value)


def _atomic_text(path, text):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _load_predictions(root, protocol):
    """Authenticate frozen model identities without fitting or predicting again."""
    freeze_hash = common.sha(root / "freeze.json")
    status = common.read_json(root / "run_status.json")
    if status.get("freeze_sha256") != freeze_hash:
        raise ValueError("Report freeze differs from recorded launch identity")
    frozen = common.read_json(root / "freeze.json")["files"]
    if (frozen.get("study.json") != common.sha(root / "study.json")
            or common.read_json(root / "study.json") != protocol):
        raise ValueError("Report protocol differs from frozen study")
    artifacts = protocol.get("prediction_artifacts", {})
    if not {"models.json", "predictions.json"} <= set(artifacts):
        raise ValueError("Frozen models and predictions are required")
    for name, digest in artifacts.items():
        path = common._inside(root, name)
        if frozen.get(name) != digest or common.sha(path) != digest:
            raise ValueError(f"Frozen prediction artifact changed: {name}")
    models = common.read_json(root / "models.json")
    predictions = common.read_json(root / "predictions.json")
    if (predictions.get("before_new_training") is not True
            or predictions.get("metric") != "mean_recall_at_2"):
        raise ValueError("Predictions must declare the pre-outcome paired-mean target")
    return freeze_hash, models, predictions["rows"]


def _validate_design(protocol, models, predictions):
    configs = protocol.get("configurations", protocol.get("configs", []))
    lookup = {c["config_id"]: c for c in configs}
    if len(configs) != 16 or len(lookup) != 16:
        raise ValueError("Validation requires 16 distinct configurations")
    triples = set()
    for c in configs:
        triple = tuple(_number(c[k], k, low=1e-300, high=float("inf")) for k in ("C", "rho", "lr"))
        if triple in triples:
            raise ValueError("Duplicate scientific configuration")
        triples.add(triple)
    jobs = protocol["jobs"]
    expected = {(task, cid, instance) for task in TASKS for cid in lookup for instance in (1, 2)}
    identities, ids = set(), set()
    for job in jobs:
        identity = (job["task"], job["config_id"], job["instance"])
        if identity not in expected or identity in identities or job["job_id"] in ids:
            raise ValueError("Duplicate or undeclared job identity")
        identities.add(identity)
        ids.add(job["job_id"])
        if job.get("method") != "current" or job.get("p") != 128:
            raise ValueError("Validation requires current-method p128 fits")
        if any(job["config"][k] != lookup[job["config_id"]][k] for k in ("C", "rho", "lr")):
            raise ValueError("Job parameters differ from frozen configuration")
    if identities != expected or len(jobs) != 64 or protocol.get("total_jobs") != 64:
        raise ValueError("Validation requires the complete 64-job declaration")
    nominations = {}
    for task in TASKS:
        nomination = models["tasks"][task]["nominated_compact"]
        if nomination not in COMPACT or set(models["tasks"][task]["models"]) != set(FAMILIES):
            raise ValueError("Invalid frozen compact nomination or model families")
        nominations[task] = nomination
    predicted = {}
    expected_predictions = {(task, cid, family) for task in TASKS for cid in lookup for family in FAMILIES}
    for row in predictions:
        identity = (row["task"], row["config_id"], row["model_id"])
        if identity not in expected_predictions or identity in predicted:
            raise ValueError("Duplicate or undeclared frozen prediction")
        if any(row[k] != lookup[row["config_id"]][k] for k in ("C", "rho", "lr")):
            raise ValueError("Prediction parameters differ from frozen configuration")
        predicted[identity] = _number(row["predicted_recall_at_2"], "predicted Recall@2")
    if set(predicted) != expected_predictions:
        raise ValueError("All 160 frozen model predictions are required")
    thresholds = protocol.get("assessment", {})
    if thresholds != {"practical_mae": .15, "baseline_improvement": .05, "full3d_gap": .025}:
        raise ValueError("Assessment thresholds differ from the fixed design")
    return configs, nominations, predicted


def _read_rows(root, protocol, state, expected):
    rows, unavailable = [], {}
    for job in protocol["jobs"]:
        output = root / "jobs" / job["job_id"]
        if not (output / "accepted_job.json").exists():
            worker_status = output / "run_status.json"
            status = common.read_json(worker_status) if worker_status.exists() else {}
            unavailable[job["job_id"]] = {"status": status.get("status", "unrun"),
                                          "error": status.get("error", status.get("reason"))}
            continue
        result, identities = common.verified_job_result(
            root, job, verify_payloads=state == "complete", expected=expected)
        evaluation = result.get("evaluation", {})
        recall = _number(evaluation.get("recall_at_k"), "accepted Recall@2")
        lower = _number(evaluation.get("recall_at_k_lower", recall), "Recall@2 lower bound")
        upper = _number(evaluation.get("recall_at_k_upper", recall), "Recall@2 upper bound")
        if not lower <= recall <= upper or recall not in (0., .5, 1.):
            raise ValueError("Accepted Recall@2 or its tie bounds are inconsistent")
        row = {key: job[key] for key in ("job_id", "config_id", "task", "p", "instance")}
        row.update({key: job["config"][key] for key in ("C", "rho", "lr")})
        row.update(recall_at_2=recall, recall_lower=lower, recall_upper=upper,
                   boundary_tie=bool(evaluation.get("boundary_crossed_by_tie", False)),
                   elapsed_seconds=result.get("elapsed_seconds"), result_identity=identities)
        rows.append(row)
    if state == "complete" and len(rows) != 64:
        raise ValueError("Complete validation requires all 64 accepted results")
    return rows, unavailable


def _assessment(cells, nominations, state):
    by_task, all_models = {}, []
    for task in TASKS:
        completed = [c for c in cells if c["task"] == task and c["status"] == "complete"]
        maes, worst = {}, {}
        for family in FAMILIES:
            errors = [c["absolute_errors"][family] for c in completed]
            mae = sum(errors) / len(errors) if errors else None
            maes[family] = mae
            worst[family] = max(errors) if errors else None
            all_models.append({"task": task, "model_id": family, "complete_configurations": len(errors),
                               "mae": mae, "worst_absolute_error": worst[family]})
        compact, constant, full = (maes[nominations[task]], maes["constant"], maes["full3d"])
        by_task[task] = {"task": task, "nominated_compact": nominations[task],
                         "complete_configurations": len(completed), "expected_configurations": 16,
                         "mae": compact, "constant_mae": constant, "full3d_mae": full,
                         "worst_absolute_error": worst[nominations[task]],
                         "tie_ambiguous_configurations": sum(c["observed_mean_lower"] != c["observed_mean_upper"] for c in completed)}
    macro = {"task": "task_macro", "nominated_compact": "preselected separately by task",
             "complete_configurations": sum(v["complete_configurations"] for v in by_task.values()),
             "expected_configurations": 32}
    for key in ("mae", "constant_mae", "full3d_mae"):
        values = [by_task[task][key] for task in TASKS]
        macro[key] = sum(values) / 2 if all(v is not None for v in values) else None
    available_worst = [v["worst_absolute_error"] for v in by_task.values() if v["worst_absolute_error"] is not None]
    macro["worst_absolute_error"] = max(available_worst) if available_worst else None
    macro["tie_ambiguous_configurations"] = sum(v["tie_ambiguous_configurations"] for v in by_task.values())
    assessments = list(by_task.values()) + [macro]
    for row in assessments:
        available = row["mae"] is not None
        row["constant_improvement"] = row["constant_mae"] - row["mae"] if available else None
        row["compact_minus_full3d_mae"] = row["mae"] - row["full3d_mae"] if available else None
        final = state == "complete" and not row["tie_ambiguous_configurations"]
        row["provisional"] = state != "complete"
        row["verdict_status"] = "pending" if state != "complete" else ("ambiguous_ties" if not final else "final")
        row["practical_target_met"] = (row["mae"] <= .15 + 1e-12 and row["constant_improvement"] >= .05 - 1e-12) if final else None
        row["descriptively_competitive_with_full3d"] = (row["compact_minus_full3d_mae"] <= .025 + 1e-12) if final else None
    for family in FAMILIES:
        values = [r["mae"] for r in all_models if r["model_id"] == family]
        all_models.append({"task": "task_macro", "model_id": family,
                           "complete_configurations": macro["complete_configurations"],
                           "mae": sum(values) / 2 if all(v is not None for v in values) else None,
                           "worst_absolute_error": max((r["worst_absolute_error"] for r in all_models
                                                         if r["model_id"] == family and r["worst_absolute_error"] is not None), default=None)})
    return assessments, all_models


def _build(protocol, models, predictions, rows, unavailable, state, freeze_hash):
    configs, nominations, predicted = _validate_design(protocol, models, predictions)
    accepted = {row["job_id"]: row for row in rows}
    jobs = {(j["task"], j["config_id"], j["instance"]): j for j in protocol["jobs"]}
    cells = []
    for task in TASKS:
        for config in configs:
            cid = config["config_id"]
            forecasts = {f: predicted[task, cid, f] for f in FAMILIES}
            instances = []
            for instance in (1, 2):
                job = jobs[task, cid, instance]
                outcome = accepted.get(job["job_id"])
                item = {"instance": instance, "job_id": job["job_id"], "status": "accepted" if outcome else unavailable[job["job_id"]]["status"],
                        "recall_at_2": outcome["recall_at_2"] if outcome else None,
                        "recall_lower": outcome["recall_lower"] if outcome else None,
                        "recall_upper": outcome["recall_upper"] if outcome else None,
                        "error": None if outcome else unavailable[job["job_id"]]["error"],
                        "absolute_deviation_from_predicted_pair_mean": {
                            f: abs(outcome["recall_at_2"] - forecasts[f]) if outcome else None for f in FAMILIES}}
                instances.append(item)
            count = sum(item["recall_at_2"] is not None for item in instances)
            mean = sum(item["recall_at_2"] for item in instances) / 2 if count == 2 else None
            cell = {**config, "task": task, "nominated_compact": nominations[task],
                    "accepted_instances": count, "expected_instances": 2,
                    "status": "complete" if count == 2 else ("provisional" if count else "unrun"),
                    "per_instance": instances, "observed_mean_recall_at_2": mean,
                    "observed_mean_lower": sum(i["recall_lower"] for i in instances) / 2 if count == 2 else None,
                    "observed_mean_upper": sum(i["recall_upper"] for i in instances) / 2 if count == 2 else None,
                    "predictions": forecasts,
                    "absolute_errors": {f: abs(mean - forecasts[f]) if mean is not None else None for f in FAMILIES}}
            cells.append(cell)
    assessments, all_models = _assessment(cells, nominations, state)
    contrasts = []
    path_cells = {(c["task"], c["anchor"], c["multiplier"], c["path"]): c for c in cells}
    for baseline in cells:
        if baseline["path"] != "joint":
            continue
        for path in ("inverse_lr", "all_up"):
            alternative = path_cells.get((baseline["task"], baseline["anchor"], baseline["multiplier"], path))
            if alternative is None:
                continue
            if any(alternative[k] != baseline[k] for k in ("C", "rho")):
                raise ValueError("Learning-rate path contrast changes C or rho")
            complete = baseline["status"] == alternative["status"] == "complete"
            family = baseline["nominated_compact"]
            contrasts.append({"task": baseline["task"], "anchor": baseline["anchor"], "multiplier": baseline["multiplier"],
                              "contrast": path + " minus joint", "baseline_config_id": baseline["config_id"],
                              "alternative_config_id": alternative["config_id"],
                              "predicted_compact_delta": alternative["predictions"][family] - baseline["predictions"][family],
                              "observed_mean_delta": alternative["observed_mean_recall_at_2"] - baseline["observed_mean_recall_at_2"] if complete else None,
                              "per_instance_delta": [b["recall_at_2"] - a["recall_at_2"] for a, b in zip(baseline["per_instance"], alternative["per_instance"])] if complete else None})
    return {"schema": 1, "study_id": protocol["study_id"], "status": state,
            "freeze_sha256": freeze_hash, "prediction_artifacts": protocol["prediction_artifacts"],
            "metric": "Recall@2", "prediction_target": "equal mean of the two declared observed instances",
            "completed_jobs": len(rows), "total_jobs": 64, "complete_configurations": sum(c["status"] == "complete" for c in cells),
            "expected_configurations": 32, "rows": rows, "cells": cells,
            "assessment": assessments, "all_model_mae": all_models,
            "learning_rate_path_contrasts": contrasts,
            "frozen_model_details": {task: {family: {key: models["tasks"][task]["models"][family].get(key)
                                                     for key in ("integer_exponents", "projection", "bandwidth", "ridge", "cv_mae")}
                                            for family in FAMILIES} for task in TASKS},
            "nominated_compact": nominations, "thresholds": protocol["assessment"],
            "limits": ["Only four previously observed datasets: two Ring and two XOR p128 instances.",
                       "New parameter triples validate parameter extrapolation, not fresh-dataset generalization.",
                       "Predictions and compact nominations are frozen; no refitting or outcome-based model selection.",
                       "Full3D smoothing can revert toward its training target mean outside support; it is a reference, not ground truth.",
                       "An incomplete or failed fit has undefined error; only complete instance pairs enter MAE.",
                       "Tie-ambiguous recovery keeps the frozen point convention and bounds; it blocks a definitive threshold verdict.",
                       "Per-instance deviations from a predicted pair mean are displayed but do not define primary MAE."]}


def _fmt(value):
    return "—" if value is None else f"{value:.3f}"


def _markdown(summary, models):
    lines = ["# Frozen prediction test: larger C, rho and learning rate", "",
             f"Status: **{summary['status']}**. Accepted fits: **{summary['completed_jobs']}/64**; complete instance pairs: **{summary['complete_configurations']}/32**.", "",
             "The sole research criterion is Top-K feature recovery, reported as Recall@2. Predictions target the equal mean of two declared instances. MAE uses complete pairs only and equal task weighting for the task macro. Partial results are provisional, with no pass/fail decision.", "",
             "## Predictions and assessment fixed before outcomes", "",
             "Compact nominees were chosen by development cross-validation and remain fixed:", "",
             "| Task | Frozen compact model | Development CV MAE | Integer exponents (C, rho, lr) | Bandwidth | Ridge |", "|---|---|---:|---|---:|---:|"]
    for task, family in summary["nominated_compact"].items():
        model = models["tasks"][task]["models"][family]
        lines.append(f"| {task.title()} | {family} | {_fmt(model.get('cv_mae'))} | {model.get('integer_exponents')} | {_fmt(model.get('bandwidth'))} | {_fmt(model.get('ridge'))} |")
    lines += ["", "These are development selection scores, not independent test evidence. The fitted kernel operates on the declared projection of `(log10 C, log10 rho, log10 learning rate)`; projection matrices and smoothing parameters remain in `models.json` and `summary.json`."]
    for task, family in summary["nominated_compact"].items():
        model = models["tasks"][task]["models"][family]
        if model.get("integer_exponents") == [1, 1, 0]:
            lines += ["", f"**{task.title()} frozen hypothesis:** the learned index is `log10(C*rho)/sqrt(2)`; the learning-rate exponent is zero. The approximation therefore predicts identical recovery for the three learning-rate paths at the same C and rho. Different observed path outcomes would contradict this invariance; the selected product is not yet an established parameter law."]
    if summary.get("stoppage"):
        stopped = summary["stoppage"]
        lines += ["", f"Stopped job: `{stopped.get('current_job')}`. Recorded error: {stopped.get('error')}. Unaccepted outcomes remain undefined."]
    lines += ["", "Practical target: compact MAE ≤ 0.15 **and** an improvement over the constant baseline of at least 0.05. A compact-minus-full3D MAE gap ≤ 0.025 is only a descriptive competitiveness check. These thresholds concern conditional pair-mean prediction, not a universal parameter law.", "",
              "| Task | Pairs | Compact MAE | Worst error | Constant MAE | Full3D MAE | Gain vs constant | Gap vs full3D | Practical target |", "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for row in summary["assessment"]:
        verdict = row["verdict_status"] if row["practical_target_met"] is None else ("met" if row["practical_target_met"] else "not met")
        lines.append(f"| {row['task']} | {row['complete_configurations']}/{row['expected_configurations']} | {_fmt(row['mae'])} | {_fmt(row['worst_absolute_error'])} | {_fmt(row['constant_mae'])} | {_fmt(row['full3d_mae'])} | {_fmt(row['constant_improvement'])} | {_fmt(row['compact_minus_full3d_mae'])} | {verdict} |")
    lines += ["", "Tie-ambiguous pairs are counted in `summary.json`; their point estimates remain descriptive and do not yield a definitive threshold verdict. Worst error is the largest configuration-level absolute error, including across both tasks in the macro row.", "", "## All predeclared models", "", "No model is promoted or renamed after seeing these outcomes.", "", "| Task | Model | Complete pairs | MAE | Worst absolute error |", "|---|---|---:|---:|---:|"]
    for row in summary["all_model_mae"]:
        lines.append(f"| {row['task']} | {row['model_id']} | {row['complete_configurations']} | {_fmt(row['mae'])} | {_fmt(row['worst_absolute_error'])} |")
    lines += ["", "## Frozen predictions and observed outcomes", "",
              "Numbers are Recall@2 fractions (1.0 means both true features recovered). I1 and I2 remain visible because their mean can hide disagreement. An em dash means the outcome or complete-pair error is undefined. The two individual deviations are in `summary.json`; they do not enter primary MAE.", "",
              "| Task | Configuration | C | rho | Learning rate | Compact prediction | Constant | Full3D | I1 | I2 | Mean | Compact absolute error |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in summary["cells"]:
        p = c["predictions"]
        i1, i2 = (i["recall_at_2"] for i in c["per_instance"])
        lines.append(f"| {c['task']} | {c['config_id']} | {c['C']:.5g} | {c['rho']:.5g} | {c['lr']:.5g} | {_fmt(p[c['nominated_compact']])} | {_fmt(p['constant'])} | {_fmt(p['full3d'])} | {_fmt(i1)} | {_fmt(i2)} | {_fmt(c['observed_mean_recall_at_2'])} | {_fmt(c['absolute_errors'][c['nominated_compact']])} |")
    lines += ["", "## Learning-rate path contrasts at the same C and rho", "",
              "Each contrast changes learning rate while holding C, rho, data and initialization fixed. Differences are Recall@2 fractions; individual paired changes remain visible.", "",
              "| Task | Anchor | Scale | Contrast | Compact predicted change | Observed mean change | I1 change | I2 change |", "|---|---|---:|---|---:|---:|---:|---:|"]
    for contrast in summary["learning_rate_path_contrasts"]:
        individual = contrast["per_instance_delta"] or [None, None]
        lines.append(f"| {contrast['task']} | {contrast['anchor']} | {contrast['multiplier']:.5g} | {contrast['contrast']} | {_fmt(contrast['predicted_compact_delta'])} | {_fmt(contrast['observed_mean_delta'])} | {_fmt(individual[0])} | {_fmt(individual[1])} |")
    if summary["status"] in TERMINAL:
        lines += ["", "## Figures", "", "Each plot preserves the frozen forecasts. Grey dots show individual instances; only paired means define primary errors.", "",
                  "![Predicted versus observed Recall@2](figures/predicted_vs_observed.png)", "",
                  "![Ring scale paths](figures/paths_ring.png)", "",
                  "![XOR scale paths](figures/paths_xor.png)", "",
                  "Scale-path plots show the three matched paths from each anchor; single-parameter controls remain in the table. Multipliers use a logarithmic x axis. Lines connect tested points only and do not imply a measured continuous response."]
    lines += ["", "## Evidence limits", ""] + [f"- {limit}" for limit in summary["limits"]]
    lines += ["", "Failure and budget stoppage retain their evidence. Missing outcomes never count as zero recovery or zero prediction error. No automatic retry, extension, refitting or default promotion is part of this report.", ""]
    return "\n".join(lines)


def _plots(root, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    destination = root / "figures"
    destination.mkdir(exist_ok=True)
    colors = {"compact": "#1769aa", "constant": "#777777", "full3d": "#d06b16"}
    styles = {"compact": "--", "constant": ":", "full3d": "-."}

    def save(fig, name):
        fig.savefig(destination / f"{name}.png", dpi=180, bbox_inches="tight")
        fig.savefig(destination / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.2), sharex=True, sharey=True)
    for ax, task in zip(axes, TASKS):
        cells = [c for c in summary["cells"] if c["task"] == task and c["status"] == "complete"]
        for label, marker in (("compact", "o"), ("constant", "s"), ("full3d", "^")):
            family = summary["nominated_compact"][task] if label == "compact" else label
            ax.scatter([c["predictions"][family] for c in cells],
                       [c["observed_mean_recall_at_2"] for c in cells],
                       color=colors[label], marker=marker, label=label, alpha=.72, s=44)
        ax.plot([0, 1], [0, 1], color="black", lw=1, alpha=.45)
        ax.set(xlim=(-.04, 1.04), ylim=(-.04, 1.04), xlabel="Frozen predicted mean Recall@2",
               title=f"{task.title()}: {len(cells)}/16 complete pairs")
        ax.set_aspect("equal")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Observed mean Recall@2 (two instances)")
    axes[1].legend(loc="lower right")
    fig.suptitle("Prospective parameter test on four observed datasets")
    fig.text(.5, .005, f"{summary['status']}; no refitting. Incomplete pairs omitted; overlap is not additional independent evidence.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .035, 1, .94))
    save(fig, "predicted_vs_observed")

    for task in TASKS:
        fig, axes = plt.subplots(2, 3, figsize=(12.2, 7.1), sharex=True, sharey=True)
        for row_index, anchor in enumerate(("A", "B")):
            for col_index, path in enumerate(PATH_LABELS):
                ax = axes[row_index, col_index]
                cells = sorted((c for c in summary["cells"] if c["task"] == task and c["anchor"] == anchor and c["path"] == path), key=lambda c: c["multiplier"])
                x = [c["multiplier"] for c in cells]
                for label in ("compact", "constant", "full3d"):
                    family = summary["nominated_compact"][task] if label == "compact" else label
                    ax.plot(x, [c["predictions"][family] for c in cells], color=colors[label], linestyle=styles[label], lw=1.8)
                observed = [c["observed_mean_recall_at_2"] if c["observed_mean_recall_at_2"] is not None else float("nan") for c in cells]
                ax.plot(x, observed, "o-", color="black", lw=1.8, markersize=5, zorder=5)
                for c in cells:
                    values = [v["recall_at_2"] for v in c["per_instance"] if v["recall_at_2"] is not None]
                    ax.scatter([c["multiplier"]] * len(values), values, color="#aaaaaa", marker="x", s=35, zorder=4)
                ax.set_xscale("log")
                ax.set_xticks([math.sqrt(1000), 100], ["31.62", "100"])
                ax.minorticks_off()
                ax.set_ylim(-.04, 1.04)
                ax.grid(alpha=.2)
                if row_index == 0:
                    ax.set_title(PATH_LABELS[path], fontsize=10)
                if col_index == 0:
                    ax.set_ylabel(f"Anchor {anchor}\nRecall@2")
                if row_index == 1:
                    ax.set_xlabel("Scale multiplier (log axis)")
        handles = [Line2D([], [], color="black", marker="o", label="Observed pair mean"),
                   Line2D([], [], color="#aaaaaa", marker="x", linestyle="none", label="Individual instance")]
        handles += [Line2D([], [], color=colors[name], linestyle=styles[name], label=f"Frozen {name}") for name in ("compact", "constant", "full3d")]
        fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=9, bbox_to_anchor=(.5, .025))
        fig.suptitle(f"{task.title()}: scale paths and frozen predictions ({summary['status']})", fontsize=13)
        fig.text(.5, .005, "Anchors: A=(C=.01, rho=1, lr=.001); B=(.01, .1, .001). Same observed datasets; controls tabulated separately.", ha="center", fontsize=9)
        fig.tight_layout(rect=(0, .09, 1, .94))
        save(fig, f"paths_{task}")


def summarize(root, protocol, state):
    """Authenticate accepted outcomes, write a provisional/final report, return rows."""
    root = Path(root)
    if state not in ("prepared", "running", *TERMINAL):
        raise ValueError(f"Unsupported report state: {state}")
    freeze_hash, models, predictions = _load_predictions(root, protocol)
    _validate_design(protocol, models, predictions)
    rows, unavailable = _read_rows(root, protocol, state, freeze_hash)
    summary = _build(protocol, models, predictions, rows, unavailable, state, freeze_hash)
    failure = root / "controller_failure.json"
    if state.startswith("stopped") and failure.exists():
        failure_record = common.read_json(failure)
        summary["stoppage"] = {key: failure_record.get(key) for key in ("status", "current_job", "error", "stopped_utc")}
    if state in TERMINAL:
        _plots(root, summary)
    _atomic_text(root / "summary.json", json.dumps(summary, indent=2, allow_nan=False) + "\n")
    _atomic_text(root / "SUMMARY.md", _markdown(summary, models))
    return rows
