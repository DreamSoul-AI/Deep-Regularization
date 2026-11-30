"""Reports for the authorized 27-point grid and LassoNet skip comparison.

Consumes only controller-accepted scalar rows. It never loads checkpoints or
imports training code. Running reports are Markdown/JSON only; figures are
rendered once the controller reports completion or a stopped state.
"""

from __future__ import annotations

from datetime import datetime, timezone
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean


GRID_LEVELS = {"C": [0.001, 0.01, 0.1], "rho": [0.1, 1.0, 10.0],
               "lr": [0.0001, 0.001, 0.01]}
INSTANCES = (1, 2)
METRICS = ("recall_at_2", "recall_lower", "recall_upper", "test_auc",
           "test_accuracy", "train_auc", "elapsed_seconds", "optimizer_steps",
           "path_points", "sparse_points", "total_epochs")


def _atomic_text(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _metric_stats(rows: list[dict]) -> dict:
    """Publish two-instance means only after both independent jobs are accepted."""
    complete = {row["instance"] for row in rows} == set(INSTANCES)
    result = {}
    for name in METRICS:
        values = [row[name] for row in rows if row.get(name) is not None]
        usable = complete and len(values) == len(INSTANCES)
        result[name] = {
            "mean": mean(values) if usable else None,
            "instance_min": min(values) if usable else None,
            "instance_max": max(values) if usable else None,
        }
    return result


def _cell(rows: list[dict], **identity) -> dict:
    rows = sorted(rows, key=lambda row: row["instance"])
    complete = {row["instance"] for row in rows} == set(INSTANCES)
    return {
        **identity,
        "status": "complete" if complete else "provisional" if rows else "unrun",
        "accepted_instances": len(rows), "required_instances": len(INSTANCES),
        "accepted_job_ids": [row["job_id"] for row in rows],
        "per_instance": rows, "metrics": _metric_stats(rows),
    }


def _validate(protocol: dict, rows: list[dict], state: str) -> dict:
    levels = protocol.get("grid_levels", GRID_LEVELS)
    if levels != GRID_LEVELS:
        raise ValueError("report requires the authorized round-two grid levels")
    job_ids, identities = set(), set()
    for row in rows:
        job_id = row["job_id"]
        if job_id in job_ids:
            raise ValueError(f"duplicate accepted job: {job_id}")
        job_ids.add(job_id)
        if row["instance"] not in INSTANCES:
            raise ValueError(f"unexpected independent instance: {job_id}")
        if row["stage"] == "grid":
            if row["task"] not in ("ring", "xor") or row["p"] != 128 or row["method"] != "current":
                raise ValueError(f"unexpected grid identity: {job_id}")
            for parameter in GRID_LEVELS:
                if row[parameter] not in levels[parameter]:
                    raise ValueError(f"unexpected {parameter}: {job_id}")
            identity = ("grid", row["task"], row["instance"], row["C"], row["rho"], row["lr"])
        elif row["stage"] == "skip":
            if (row["task"] != "xor" or row["p"] not in (128, 512)
                    or row["method"] != "lassonet" or type(row["skip_prediction"]) is not bool):
                raise ValueError(f"unexpected skip identity: {job_id}")
            identity = ("skip", row["p"], row["instance"], row["skip_prediction"])
        else:
            raise ValueError(f"unknown study stage: {job_id}")
        if identity in identities:
            raise ValueError(f"duplicate scientific identity: {job_id}")
        identities.add(identity)
        for metric in METRICS:
            value = row.get(metric)
            if value is not None and (not isinstance(value, (int, float)) or not math.isfinite(value)):
                raise ValueError(f"nonfinite or nonnumeric {metric}: {job_id}")
        for metric in ("recall_at_2", "recall_lower", "recall_upper", "test_auc", "test_accuracy", "train_auc"):
            value = row.get(metric)
            if value is not None and not 0 <= value <= 1:
                raise ValueError(f"out-of-range {metric}: {job_id}")
        if not row["recall_lower"] <= row["recall_at_2"] <= row["recall_upper"]:
            raise ValueError(f"inconsistent recovery tie bounds: {job_id}")
    declared = protocol.get("jobs", [])
    if declared:
        expected = {job["job_id"] for job in declared}
        if not job_ids <= expected:
            raise ValueError("accepted rows contain an undeclared job")
        if state == "complete" and job_ids != expected:
            raise ValueError("complete report requires every declared job")
    if state == "complete" and len(rows) != 116:
        raise ValueError("complete report requires all 116 accepted jobs")
    return levels


def _summarize(protocol: dict, rows: list[dict], state: str) -> dict:
    levels = _validate(protocol, rows, state)
    grid_cells = []
    for task, C, rho, lr in product(("ring", "xor"), levels["C"], levels["rho"], levels["lr"]):
        selected = [row for row in rows if row["stage"] == "grid" and row["task"] == task
                    and (row["C"], row["rho"], row["lr"]) == (C, rho, lr)]
        grid_cells.append(_cell(selected, stage="grid", task=task, p=128, C=C, rho=rho, lr=lr))
    skip_cells = []
    skip_pairs = []
    for p in (128, 512):
        for skip_prediction in (True, False):
            selected = [row for row in rows if row["stage"] == "skip" and row["p"] == p
                        and row["skip_prediction"] == skip_prediction]
            skip_cells.append(_cell(selected, stage="skip", task="xor", p=p,
                                    skip_prediction=skip_prediction))
        for instance in INSTANCES:
            selected = [row for row in rows if row["stage"] == "skip" and row["p"] == p
                        and row["instance"] == instance]
            arms = {row["skip_prediction"]: row for row in selected}
            complete = set(arms) == {True, False}
            skip_pairs.append({
                "task": "xor", "p": p, "instance": instance,
                "status": "complete" if complete else "provisional" if selected else "unrun",
                "skip_on": arms.get(True), "skip_off": arms.get(False),
                "delta_off_minus_on": {
                    name: arms[False][name] - arms[True][name]
                    if complete and arms[False].get(name) is not None and arms[True].get(name) is not None
                    else None for name in METRICS
                },
            })
    return {
        "schema": 1, "study_id": protocol.get("study_id", "grid_skip_20261029_v1"),
        "status": state, "updated_utc": datetime.now(timezone.utc).isoformat(),
        "completed_jobs": len(rows), "total_jobs": 116,
        "accepted_counts": {stage: sum(row["stage"] == stage for row in rows)
                            for stage in ("grid", "skip")},
        "expected_counts": {"grid": 108, "skip": 8}, "grid_levels": levels,
        "independent_instances": list(INSTANCES), "rows": rows,
        "grid_cells": grid_cells, "skip_cells": skip_cells, "skip_pairs": skip_pairs,
        "evidence_limits": [
            "Two independent datasets per condition, with one fixed split per dataset; no fold replication or confidence intervals.",
            "Aggregate means require both independent instances. Incomplete cells retain individual observations only.",
            "Feature recovery and native prediction are different evaluations; no RF refitting.",
            "Skip-off removes additive skip prediction while retaining the selector and hierarchy; it is not a hierarchy ablation.",
            "A paired skip difference is off minus on on the same instance, not a comparison of unrelated datasets.",
            "Both LassoNet arms use the official implementation plus the same documented zero-norm radial boundary adapter; this is not a byte-identical unmodified baseline.",
        ],
    }


def _format(value, *, percent=False, signed=False) -> str:
    if value is None:
        return "—"
    if percent:
        return f"{value * 100:+.1f}" if signed else f"{value * 100:.1f}%"
    return f"{value:+.4f}" if signed else f"{value:.4f}"


def _cell_value(cell: dict, metric: str, *, percent=False) -> str:
    value = cell["metrics"][metric]["mean"]
    if value is not None:
        return _format(value, percent=percent)
    if cell["status"] == "provisional":
        observed = cell["per_instance"][0].get(metric)
        return f"{_format(observed, percent=percent)} (single instance; provisional)"
    return "unrun"


def _markdown(summary: dict, figures: bool) -> str:
    counts = summary["accepted_counts"]
    lines = [
        "# Round-two parameter grid and LassoNet skip study", "",
        f"Status: **{summary['status']}**. Accepted jobs: **{summary['completed_jobs']}/116** "
        f"(grid {counts['grid']}/108; skip {counts['skip']}/8).", "",
        "Each instance is one independent dataset with one fixed train/validation/test split. "
        "There are two instances per condition. Single-instance rows are provisional; "
        "two-instance ranges are descriptive, not confidence intervals.", "",
        "Recovery is Recall@2. Native test AUC and accuracy evaluate the neural predictor. "
        "No selected-feature RF refitting was run. Unrun cells are not zero recovery.", "",
        "## Parameter grid", "",
        "The full grid has 27 C/rho/learning-rate triples for each task at p128. "
        "Each completed cell is the equally weighted mean of its two independent datasets.", "",
    ]
    if figures:
        lines += [
            "![Grid feature recovery](figures/grid_recovery.png)", "",
            "[Recovery PDF](figures/grid_recovery.pdf)", "",
            "![Grid native prediction](figures/grid_native_auc.png)", "",
            "[Native AUC PDF](figures/grid_native_auc.pdf)", "",
        ]
    else:
        lines += ["Heatmaps will be written when the study completes or stops.", ""]
    lines += [
        "| Task | C | rho | Learning rate | Accepted instances | Status | Mean Recall@2 | Mean native test AUC |",
        "|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for cell in summary["grid_cells"]:
        lines.append(f"| {cell['task']} | {cell['C']:g} | {cell['rho']:g} | {cell['lr']:g} | "
                     f"{cell['accepted_instances']}/2 | {cell['status']} | "
                     f"{_cell_value(cell, 'recall_at_2', percent=True)} | {_cell_value(cell, 'test_auc')} |")
    lines += ["", "### Individual grid datasets", "",
              "Every row below is one accepted dataset result; these rows are not independent folds.", "",
              "| Task | Instance | C | rho | Learning rate | Recall@2 | Tie bounds | Native test AUC | Native test accuracy | Train AUC |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    grid_rows = sorted((row for row in summary["rows"] if row["stage"] == "grid"),
                       key=lambda row: (row["task"], row["C"], row["rho"], row["lr"], row["instance"]))
    for row in grid_rows:
        lines.append(f"| {row['task']} | {row['instance']} | {row['C']:g} | {row['rho']:g} | {row['lr']:g} | "
                     f"{_format(row['recall_at_2'], percent=True)} | "
                     f"{_format(row['recall_lower'], percent=True)}–{_format(row['recall_upper'], percent=True)} | "
                     f"{_format(row.get('test_auc'))} | {_format(row.get('test_accuracy'), percent=True)} | "
                     f"{_format(row.get('train_auc'))} |")
    if not grid_rows:
        lines.append("| No accepted grid jobs yet | — | — | — | — | — | — | — | — | — |")
    lines += [
        "", "## LassoNet additive skip prediction", "",
        "On/off arms share the same dataset. Skip-off masks the additive prediction branch while "
        "retaining selector variables and the hierarchical constraint. This isolates the prediction "
        "branch intervention, not removal of the entire skip/hierarchy selection mechanism.", "",
        "Both arms use official LassoNet 0.0.20 plus the same zero-norm radial numerical adapter. "
        "Ordinary columns retain the original proximal routine. Per-arm activation counts and "
        "first-hit details are retained in each accepted row of [summary.json](summary.json).", "",
        "Differences are **off minus on**. Recovery differences are percentage points; "
        "AUC differences are in AUC units. Missing partners produce no paired difference.", "",
        "| p | Instance | Pair status | On Recall@2 | Off Recall@2 | Delta recall (pp) | On test AUC | Off test AUC | Delta AUC |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for pair in summary["skip_pairs"]:
        on, off, delta = pair["skip_on"] or {}, pair["skip_off"] or {}, pair["delta_off_minus_on"]
        lines.append(f"| {pair['p']} | {pair['instance']} | {pair['status']} | "
                     f"{_format(on.get('recall_at_2'), percent=True)} | {_format(off.get('recall_at_2'), percent=True)} | "
                     f"{_format(delta['recall_at_2'], percent=True, signed=True)} | "
                     f"{_format(on.get('test_auc'))} | {_format(off.get('test_auc'))} | "
                     f"{_format(delta['test_auc'], signed=True)} |")
    lines += ["", "| p | Skip prediction | Accepted instances | Status | Mean Recall@2 | Mean native test AUC |",
              "|---:|---|---:|---|---:|---:|"]
    for cell in summary["skip_cells"]:
        lines.append(f"| {cell['p']} | {'on' if cell['skip_prediction'] else 'off'} | "
                     f"{cell['accepted_instances']}/2 | {cell['status']} | "
                     f"{_cell_value(cell, 'recall_at_2', percent=True)} | {_cell_value(cell, 'test_auc')} |")
    lines += ["", "Individual skip tie bounds, native accuracy, training AUC, runtime, path lengths and update counts "
              "are retained in [summary.json](summary.json). A recovery tie bound describes ranking ambiguity, "
              "not sampling uncertainty.", "", "## Evidence limits", ""]
    lines += [f"- {limit}" for limit in summary["evidence_limits"]]
    lines += ["", "The report uses accepted saved outputs only. It neither selects new hyperparameters "
              "nor starts, retries, or extends any experiment.", ""]
    return "\n".join(lines)


def _plots(root: Path, summary: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    output = root / "figures"
    output.mkdir(exist_ok=True)
    levels = summary["grid_levels"]
    lookup = {(cell["task"], cell["C"], cell["rho"], cell["lr"]): cell for cell in summary["grid_cells"]}
    for metric, stem, title, percent in (
        ("recall_at_2", "grid_recovery", "Feature recovery: Recall@2", True),
        ("test_auc", "grid_native_auc", "Native prediction: held-out test AUC", False),
    ):
        fig, axes = plt.subplots(2, 3, figsize=(13.4, 8.3), constrained_layout=False)
        fig.subplots_adjust(left=0.075, right=0.88, bottom=0.22, top=0.83, wspace=0.24, hspace=0.39)
        cmap = plt.get_cmap("viridis").copy()
        cmap.set_bad("#e5e7eb")
        plotted = None
        for row_index, task in enumerate(("ring", "xor")):
            for column_index, lr in enumerate(levels["lr"]):
                ax = axes[row_index, column_index]
                matrix = np.full((3, 3), np.nan)
                for c_index, C in enumerate(levels["C"]):
                    for r_index, rho in enumerate(levels["rho"]):
                        cell = lookup[(task, C, rho, lr)]
                        value = cell["metrics"][metric]["mean"]
                        if value is not None:
                            matrix[c_index, r_index] = value
                        if cell["status"] == "unrun":
                            label = "unrun\n0/2"
                        elif cell["status"] == "provisional":
                            observed = cell["per_instance"][0].get(metric)
                            label = "provisional\n1/2\n" + _format(observed, percent=percent)
                        elif value is None:
                            label = "unavailable\n2/2"
                        else:
                            low, high = (cell["metrics"][metric][key] for key in ("instance_min", "instance_max"))
                            label = (f"{100*value:.1f}%\n[{100*low:.0f}, {100*high:.0f}]" if percent
                                     else f"{value:.3f}\n[{low:.3f}, {high:.3f}]")
                        ax.text(r_index, c_index, label, ha="center", va="center", fontsize=9,
                                color="white" if value is not None and value < 0.55 else "#111827")
                plotted = ax.imshow(matrix, origin="lower", interpolation="none", cmap=cmap, vmin=0, vmax=1)
                ax.set_xticks(range(3), [f"{value:g}" for value in levels["rho"]])
                ax.set_yticks(range(3), [f"{value:g}" for value in levels["C"]])
                ax.set_xlabel("rho", fontsize=11)
                ax.set_ylabel("C", fontsize=11)
                task_label = "XOR" if task == "xor" else "Ring"
                ax.set_title(f"{task_label}  |  learning rate {lr:g}", fontsize=12, pad=9)
                ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
                ax.set_yticks(np.arange(-0.5, 3, 1), minor=True)
                ax.grid(which="minor", color="white", linewidth=1.5)
                ax.tick_params(which="minor", bottom=False, left=False)
        colorbar_axes = fig.add_axes((0.905, 0.23, 0.017, 0.53))
        fig.colorbar(plotted, cax=colorbar_axes, label="Recall@2" if percent else "Test AUC")
        fig.suptitle(title, fontsize=18, x=0.48, y=0.945, weight="bold")
        fig.text(0.48, 0.892,
                 f"Full 27-point grid at p128  |  {summary['accepted_counts']['grid']}/108 accepted grid jobs  |  {summary['status']}",
                 ha="center", fontsize=11)
        fig.text(0.075, 0.085,
                 "Each complete cell: mean of 2 independent datasets; brackets: dataset range (not a confidence interval).\n"
                 "One split per dataset. Gray cells are unrun or provisional; no interpolation. Axes show discrete tested levels.",
                 fontsize=10, linespacing=1.65, color="#374151")
        for extension in ("png", "pdf"):
            path = output / f"{stem}.{extension}"
            temporary = output / f"{stem}.tmp.{extension}"
            fig.savefig(temporary, dpi=170, facecolor="white")
            temporary.replace(path)
        plt.close(fig)


def write_report(root: Path, protocol: dict, rows: list, state: str) -> None:
    """Write derived reports from accepted rows, without running experiments."""
    root = Path(root)
    summary = _summarize(protocol, list(rows), state)
    root.mkdir(parents=True, exist_ok=True)
    terminal = state == "complete" or state.startswith("stopped_")
    if terminal:
        _plots(root, summary)
    _atomic_text(root / "summary.json", json.dumps(summary, indent=2, allow_nan=False) + "\n")
    _atomic_text(root / "SUMMARY.md", _markdown(summary, figures=terminal))
