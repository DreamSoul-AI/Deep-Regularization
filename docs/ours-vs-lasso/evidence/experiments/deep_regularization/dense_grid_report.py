"""Read-only scalar reporting for the dense October 29 parameter refinement.

No checkpoints, training imports, adaptive settings, or interpolated surfaces.
Only the controller's accepted rows are included. Reused parent evaluations are
explicitly different from new fits and from independent confirmation data.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean


LEVELS = {"C": [.001, math.sqrt(.001 * .01), .01, math.sqrt(.01 * .1), .1],
          "rho": [.1, math.sqrt(.1 * 1), 1., math.sqrt(1 * 10), 10.],
          "lr": [.0001, math.sqrt(.0001 * .001), .001, math.sqrt(.001 * .01), .01]}
EXTENSION = {"C": [math.sqrt(.1)], "rho": [.1, math.sqrt(.1), 1.],
             "lr": [.001, math.sqrt(.001 * .01), .01]}
INSTANCES = (1, 2)
TASKS = ("ring", "xor")
METRICS = ("recall_at_2", "recall_lower", "recall_upper", "test_auc", "test_accuracy",
           "train_auc", "elapsed_seconds", "optimizer_steps", "train_bce", "test_bce",
           "ratio_norm", "full_train_objective", "support_vs_noise_margin",
           "normalized_support_margin", "worst_support_rank", "mean_support_rank")
PATTERN_METRICS = ("recall_at_2", "test_auc", "normalized_support_margin")


def _atomic_text(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def _identity(row):
    return tuple(row[key] for key in ("region", "task", "instance", "C", "rho", "lr"))


def _expected_identities():
    return {(region, task, instance, C, rho, lr)
            for region, levels in (("main", LEVELS), ("upper_C", EXTENSION))
            for task, instance, C, rho, lr in product(TASKS, INSTANCES,
                 levels["C"], levels["rho"], levels["lr"])}


def _validate(protocol, rows, state):
    if protocol.get("grid_levels", LEVELS) != LEVELS:
        raise ValueError("report requires the frozen five-level grid")
    expected = _expected_identities()
    seen_ids, seen_cells = set(), set()
    declared = {job["job_id"]: job for job in protocol.get("all_jobs", [])}
    if len(declared) != len(protocol.get("all_jobs", [])):
        raise ValueError("duplicate declared job")
    for row in rows:
        job_id, identity = row["job_id"], _identity(row)
        if job_id in seen_ids or identity in seen_cells:
            raise ValueError("duplicate accepted job or scientific identity")
        seen_ids.add(job_id)
        seen_cells.add(identity)
        if identity not in expected or row["p"] != 128 or row["method"] != "current":
            raise ValueError(f"unexpected scientific identity: {job_id}")
        if row["source"] not in ("new", "reused"):
            raise ValueError(f"unknown provenance: {job_id}")
        coarse = (row["region"] == "main" and row["C"] in (.001, .01, .1)
                  and row["rho"] in (.1, 1., 10.) and row["lr"] in (.0001, .001, .01))
        if (row["source"] == "reused") != coarse:
            raise ValueError(f"new/reused identity differs from the nested design: {job_id}")
        if declared:
            if job_id not in declared:
                raise ValueError(f"undeclared accepted job: {job_id}")
            job = declared[job_id]
            for key in ("region", "source", "task", "p", "instance", "method"):
                if job.get(key) != row[key]:
                    raise ValueError(f"declared {key} differs: {job_id}")
            config = job.get("config", {})
            for key in LEVELS:
                if key in config and config[key] != row[key]:
                    raise ValueError(f"declared {key} differs: {job_id}")
        for key in METRICS:
            value = row.get(key)
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
                raise ValueError(f"nonfinite/nonnumeric {key}: {job_id}")
        for key in ("recall_at_2", "recall_lower", "recall_upper", "test_auc", "test_accuracy", "train_auc"):
            value = row.get(key)
            if value is not None and not 0 <= value <= 1:
                raise ValueError(f"out-of-range {key}: {job_id}")
        margin = row.get("normalized_support_margin")
        if margin is not None and not -1 <= margin <= 1:
            raise ValueError(f"out-of-range normalized_support_margin: {job_id}")
        for key in ("worst_support_rank", "mean_support_rank"):
            rank = row.get(key)
            if rank is not None and not 1 <= rank <= row["p"]:
                raise ValueError(f"out-of-range {key}: {job_id}")
        if not row["recall_lower"] <= row["recall_at_2"] <= row["recall_upper"]:
            raise ValueError(f"invalid recovery tie bounds: {job_id}")
    if state == "complete":
        if seen_cells != expected or len(rows) != 536:
            raise ValueError("complete report requires all 536 evaluations")
        if declared and seen_ids != set(declared):
            raise ValueError("complete report requires every declared identity")
        if Counter(row["source"] for row in rows) != {"new": 428, "reused": 108}:
            raise ValueError("complete report requires 428 new and 108 reused evaluations")


def _cell(rows, **identity):
    rows = sorted(rows, key=lambda row: row["instance"])
    complete = {row["instance"] for row in rows} == set(INSTANCES)
    statistics = {}
    for metric in METRICS:
        values = [row[metric] for row in rows if row.get(metric) is not None]
        usable = complete and len(values) == 2
        statistics[metric] = {"mean": mean(values) if usable else None,
                              "instance_min": min(values) if usable else None,
                              "instance_max": max(values) if usable else None}
    return {**identity, "status": "complete" if complete else "provisional" if rows else "unrun",
            "accepted_instances": len(rows), "required_instances": 2,
            "sources": dict(Counter(row["source"] for row in rows)),
            "per_instance": rows, "metrics": statistics}


def _direction(deltas):
    if all(d > 0 for d in deltas):
        return "both_increase"
    if all(d < 0 for d in deltas):
        return "both_decrease"
    if all(d == 0 for d in deltas):
        return "both_unchanged"
    if min(deltas) < 0 < max(deltas):
        return "opposite_directions"
    return "one_unchanged_other_increases" if max(deltas) > 0 else "one_unchanged_other_decreases"


def _adjacent_effects(rows):
    lookup = {(row["task"], row["instance"], row["C"], row["rho"], row["lr"]): row
              for row in rows if row["region"] == "main"}
    effects = []
    for task, parameter in product(TASKS, LEVELS):
        other = [key for key in LEVELS if key != parameter]
        for fixed_values in product(*(LEVELS[key] for key in other)):
            fixed = dict(zip(other, fixed_values))
            for low, high in zip(LEVELS[parameter][:-1], LEVELS[parameter][1:]):
                endpoints = [{**fixed, parameter: value} for value in (low, high)]
                paired = []
                for instance in INSTANCES:
                    observations = [lookup.get((task, instance, e["C"], e["rho"], e["lr"])) for e in endpoints]
                    if all(observations):
                        paired.append(observations)
                if len(paired) != 2:
                    continue
                for metric in PATTERN_METRICS:
                    if any(row.get(metric) is None for pair in paired for row in pair):
                        continue
                    deltas = [pair[1][metric] - pair[0][metric] for pair in paired]
                    effects.append({"task": task, "parameter": parameter, "low": low, "high": high,
                                    "fixed": fixed, "metric": metric, "delta_high_minus_low": deltas,
                                    "mean_delta": mean(deltas), "direction": _direction(deltas),
                                    "job_pairs": [[row["job_id"] for row in pair] for pair in paired]})
    directions = []
    examples = []
    for task, parameter, metric in product(TASKS, LEVELS, PATTERN_METRICS):
        selected = [e for e in effects if (e["task"], e["parameter"], e["metric"]) == (task, parameter, metric)]
        directions.append({"task": task, "parameter": parameter, "metric": metric,
                           "complete_adjacent_edges": len(selected),
                           "direction_counts": dict(Counter(e["direction"] for e in selected))})
        # Largest increase/decrease are descriptive examples, never recommended settings.
        for sign in (1, -1):
            candidates = [e for e in selected if sign * e["mean_delta"] > 0]
            if candidates:
                examples.append(max(candidates, key=lambda e: sign * e["mean_delta"]))
    return effects, directions, examples


def _summarize(protocol, rows, state):
    _validate(protocol, rows, state)
    cells = []
    lookup = {}
    for row in rows:
        lookup.setdefault((row["region"], row["task"], row["C"], row["rho"], row["lr"]), []).append(row)
    for region, levels in (("main", LEVELS), ("upper_C", EXTENSION)):
        for task, C, rho, lr in product(TASKS, levels["C"], levels["rho"], levels["lr"]):
            cells.append(_cell(lookup.get((region, task, C, rho, lr), []),
                               region=region, task=task, p=128, C=C, rho=rho, lr=lr))
    effects, directions, examples = _adjacent_effects(rows)
    counts = {key: sum(row["source"] == key for row in rows) for key in ("new", "reused")}
    counts.update({key: sum(row["region"] == key for row in rows) for key in ("main", "upper_C")})
    return {"schema": 1, "study_id": protocol.get("study_id", "dense_grid_20261029_v1"),
            "status": state, "updated_utc": datetime.now(timezone.utc).isoformat(),
            "completed_jobs": counts["new"], "total_jobs": 428,
            "accepted_evaluations": len(rows), "total_evaluations": 536,
            "accepted_counts": counts, "expected_counts": {"new": 428, "reused": 108, "main": 500, "upper_C": 36},
            "grid_levels": LEVELS, "extension_levels": EXTENSION, "rows": rows, "cells": cells,
            "adjacent_effects": effects, "direction_summary": directions, "conditional_examples": examples,
            "accepted_new_worker_seconds": sum(row["elapsed_seconds"] for row in rows if row["source"] == "new"),
            "evidence_limits": [
                "Two independent datasets per task, with the same observed splits and initialization seeds as the parent grid; this is exploratory refinement, not independent confirmation.",
                "108 existing accepted fits are reused by identity; only 428 new fits are budgeted. Historical elapsed times are not new compute cost.",
                "Means require both instances. Dataset ranges and connecting lines are descriptive, not confidence intervals or fitted response surfaces.",
                "Feature recovery and native neural prediction are separate evaluations. No selected-feature RF refits or default promotion.",
                "Normalized support margin and support ranks use known truth only as passive diagnostics, never to select an epoch or change training. A positive margin separates every true feature from every noise feature; zero may mean a tie or all-zero scores.",
                "Margin signs describe one dataset at a time. A positive two-dataset mean can hide a negative margin in one dataset; inspect both individual values and lines.",
                "Adjacent effects are paired high-minus-low changes at fixed other parameters. Edges share datasets and endpoints and are not independent replicates.",
                "The nine upper-C conditions probe a boundary; they do not form a full sixth grid plane.",
                "Parameter patterns need not be smooth or monotone; no interpolation, smoothing, statistical significance, or universal scaling law is asserted.",
            ]}


def _number(value, percent=False, signed=False):
    if value is None:
        return "—"
    if percent:
        return f"{100 * value:+.1f} pp" if signed else f"{100 * value:.1f}%"
    return f"{value:+.4f}" if signed else f"{value:.4f}"


def _setting(value):
    return f"{value:.4g}"


def _figure_links():
    lines = []
    for task in TASKS:
        for metric, label in (("recovery", "feature recovery"), ("auc", "native test AUC"),
                              ("margin", "normalized support margin")):
            stem = f"{task}_{metric}"
            lines += [f"### {task.title()} — {label}", "",
                      f"![{task} {label}, C by rho at each learning rate](figures/{stem}_by_lr.png)", "",
                      f"[PDF](figures/{stem}_by_lr.pdf) · [Learning rate by rho at each C](figures/{stem}_by_C.png) "
                      f"· [Paired learning-rate profiles](figures/{stem}_lr_profiles.png)", ""]
    lines += ["### Upper-C boundary checks", "", "![Nine upper-C conditions](figures/upper_C_checks.png)", "",
              "[Boundary-check PDF](figures/upper_C_checks.pdf)", ""]
    return lines


def _markdown(summary, figures):
    counts = summary["accepted_counts"]
    lines = ["# Dense parameter grid: conditional effects", "",
             f"Status: **{summary['status']}**. New fits: **{counts['new']}/428**; reused parent fits: "
             f"**{counts['reused']}/108**. Accepted evaluations: **{summary['accepted_evaluations']}/536**.", "",
             "The primary search is a complete 5×5×5 grid (125 triples, Ring/XOR, two datasets each). "
             "Nine extra triples check C just above the old ceiling. Reused and new points share the same "
             "observed datasets, splits and initialization seeds; these results refine an exploratory map.", "",
             "Recovery is Recall@2; prediction is native held-out neural AUC. No RF refitting. "
             "Every colored mean cell has both independent instances. Missing cells remain gray. "
             "Heatmap labels show means only; all individual values and tie bounds appear below.", "",
             "Normalized support margin is `(minimum true-feature score − maximum noise-feature score) / "
             "maximum feature score`, defined as zero when all scores are zero. For an individual dataset, "
             "a positive value means every true feature outranks every noise feature. A positive mean can "
             "hide opposite signs across datasets. This signed diagnostic reveals ranking separation "
             "that the discrete Recall@2 score can hide; it is not used for training or model selection.", "",
             "## How to read the patterns", "",
             "Compare adjacent cells while holding the other two parameters fixed. Compare learning-rate "
             "slices to find interactions. The profile plots connect measured points as a visual guide, "
             "not as predictions between them. Thin lines show each dataset; thick lines show their mean.", ""]
    if figures:
        lines += _figure_links()
    else:
        lines += ["Figures will be rendered at completion or a stopped state.", ""]
    lines += ["## Conditional adjacent-level changes", "",
              "Each edge compares neighboring tested values of one parameter on both paired datasets. "
              "Counts describe overlapping comparisons, not sample size or statistical significance. "
              "Opposite directions means one dataset improved while the other worsened.", "",
              "| Task | Parameter | Metric | Complete edges | Both increase | Both decrease | Both unchanged | Opposite directions | One unchanged |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for item in summary["direction_summary"]:
        d = item["direction_counts"]
        one = d.get("one_unchanged_other_increases", 0) + d.get("one_unchanged_other_decreases", 0)
        lines.append(f"| {item['task']} | {item['parameter']} | {item['metric']} | {item['complete_adjacent_edges']} | "
                     f"{d.get('both_increase', 0)} | {d.get('both_decrease', 0)} | {d.get('both_unchanged', 0)} | "
                     f"{d.get('opposite_directions', 0)} | {one} |")
    lines += ["", "Largest observed increases and decreases below are descriptive examples, not selected recipes. "
              "Their size depends on this grid and these two already observed datasets.", "",
              "| Task | Metric | Parameter change | Fixed parameters | Instance 1 delta | Instance 2 delta | Mean delta |",
              "|---|---|---|---|---:|---:|---:|"]
    for item in summary["conditional_examples"]:
        percent = item["metric"] == "recall_at_2"
        fixed = ", ".join(f"{k}={_setting(v)}" for k, v in item["fixed"].items())
        d = item["delta_high_minus_low"]
        lines.append(f"| {item['task']} | {item['metric']} | {item['parameter']}: {_setting(item['low'])} → "
                     f"{_setting(item['high'])} | {fixed} | {_number(d[0], percent, True)} | "
                     f"{_number(d[1], percent, True)} | {_number(item['mean_delta'], percent, True)} |")
    lines += ["", "## All conditions", "",
              "Both instance values are shown explicitly; they are dataset observations, not confidence limits. "
              "A mean remains unavailable until both instances are accepted.", "",
              "| Region | Task | C | rho | Learning rate | Accepted | Sources | Mean recovery | Recovery i1 / i2 | Mean test AUC | Test AUC i1 / i2 | Mean margin | Margin i1 / i2 |",
              "|---|---|---:|---:|---:|---:|---|---:|---|---:|---|---:|---|"]
    for cell in summary["cells"]:
        rows = {row["instance"]: row for row in cell["per_instance"]}
        recovery = " / ".join(_number(rows.get(i, {}).get("recall_at_2"), True) for i in INSTANCES)
        auc = " / ".join(_number(rows.get(i, {}).get("test_auc")) for i in INSTANCES)
        margin = " / ".join(_number(rows.get(i, {}).get("normalized_support_margin")) for i in INSTANCES)
        sources = ", ".join(f"{k}:{v}" for k, v in cell["sources"].items()) or "unrun"
        lines.append(f"| {cell['region']} | {cell['task']} | {_setting(cell['C'])} | {_setting(cell['rho'])} | "
                     f"{_setting(cell['lr'])} | {cell['accepted_instances']}/2 | {sources} | "
                     f"{_number(cell['metrics']['recall_at_2']['mean'], True)} | {recovery} | "
                     f"{_number(cell['metrics']['test_auc']['mean'])} | {auc} | "
                     f"{_number(cell['metrics']['normalized_support_margin']['mean'])} | {margin} |")
    lines += ["", "## Individual evaluations", "",
              "The JSON retains full parameter precision, identities, diagnostics and every adjacent contrast. "
              "Rounded display labels below are not the execution settings. Reused elapsed times describe historical work.", "",
              "| Region | Task | Instance | Source | C | rho | Learning rate | Recall@2 | Tie bounds | Test AUC | Test accuracy | Train AUC | Normalized margin | Worst true rank | Mean true rank |",
              "|---|---|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for row in sorted(summary["rows"], key=lambda row: _identity(row)):
        lines.append(f"| {row['region']} | {row['task']} | {row['instance']} | {row['source']} | "
                     f"{_setting(row['C'])} | {_setting(row['rho'])} | {_setting(row['lr'])} | "
                     f"{_number(row['recall_at_2'], True)} | {_number(row['recall_lower'], True)}–"
                     f"{_number(row['recall_upper'], True)} | {_number(row.get('test_auc'))} | "
                     f"{_number(row.get('test_accuracy'), True)} | {_number(row.get('train_auc'))} | "
                     f"{_number(row.get('normalized_support_margin'))} | {_number(row.get('worst_support_rank'))} | "
                     f"{_number(row.get('mean_support_rank'))} |")
    lines += ["", "## Evidence limits", ""] + [f"- {item}" for item in summary["evidence_limits"]]
    lines += ["", "[Machine-readable results and contrasts](summary.json). This report starts no runs, "
              "changes no settings, and promotes no default.", ""]
    return "\n".join(lines)


def _save_figure(fig, output, stem):
    for extension in ("png", "pdf"):
        temporary = output / f"{stem}.tmp.{extension}"
        fig.savefig(temporary, dpi=150, facecolor="white")
        temporary.replace(output / f"{stem}.{extension}")


def _plots(root, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    output = root / "figures"
    output.mkdir(exist_ok=True)
    lookup = {(cell["region"], cell["task"], cell["C"], cell["rho"], cell["lr"]): cell for cell in summary["cells"]}
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#e5e7eb")
    margin_cmap = plt.get_cmap("coolwarm").copy()
    margin_cmap.set_bad("#e5e7eb")
    labels = {"recall_at_2": "Recall@2", "test_auc": "Test AUC",
              "normalized_support_margin": "Normalized support margin"}

    def cell_at(task, values, region="main"):
        return lookup[(region, task, values["C"], values["rho"], values["lr"])]

    def heatmap(ax, task, metric, fixed, horizontal, vertical, levels, region="main"):
        xvalues, yvalues = levels[horizontal], levels[vertical]
        signed = metric == "normalized_support_margin"
        matrix = np.full((len(yvalues), len(xvalues)), np.nan)
        for yi, y in enumerate(yvalues):
            for xi, x in enumerate(xvalues):
                cell = cell_at(task, {**fixed, horizontal: x, vertical: y}, region)
                value = cell["metrics"][metric]["mean"]
                if value is not None:
                    matrix[yi, xi] = value
                    label = (f"{100*value:.0f}%" if metric == "recall_at_2"
                             else f"{value:+.3f}" if signed else f"{value:.3f}")
                else:
                    label = "1/2" if cell["accepted_instances"] else "—"
                white = value is not None and (abs(value) > .6 if signed else value < .6)
                ax.text(xi, yi, label, ha="center", va="center", fontsize=10,
                        color="white" if white else "#111827")
        handle = ax.imshow(matrix, origin="lower", interpolation="none",
                           cmap=margin_cmap if signed else cmap, vmin=-1 if signed else 0, vmax=1)
        ax.set_xticks(range(len(xvalues)), [_setting(v) for v in xvalues], fontsize=9)
        ax.set_yticks(range(len(yvalues)), [_setting(v) for v in yvalues], fontsize=9)
        ax.set_xlabel("learning rate" if horizontal == "lr" else horizontal, fontsize=11)
        ax.set_ylabel("learning rate" if vertical == "lr" else vertical, fontsize=11)
        ax.set_xticks(np.arange(-.5, len(xvalues), 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(yvalues), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.2)
        ax.tick_params(which="minor", left=False, bottom=False)
        return handle

    for task in TASKS:
        task_title = "XOR" if task == "xor" else "Ring"
        for metric, short, title in (("recall_at_2", "recovery", "Feature recovery: Recall@2"),
                                     ("test_auc", "auc", "Native prediction: test AUC"),
                                     ("normalized_support_margin", "margin", "Ranking separation: normalized support margin")):
            for fixed_parameter, horizontal, vertical in (("lr", "rho", "C"), ("C", "rho", "lr")):
                fig, axes = plt.subplots(2, 3, figsize=(15, 10), layout="constrained")
                fig.set_constrained_layout_pads(w_pad=.15, h_pad=.18, wspace=.05, hspace=.08)
                for index, fixed_value in enumerate(LEVELS[fixed_parameter]):
                    ax = axes.flat[index]
                    handle = heatmap(ax, task, metric, {fixed_parameter: fixed_value}, horizontal, vertical, LEVELS)
                    label = "learning rate" if fixed_parameter == "lr" else fixed_parameter
                    ax.set_title(f"{label} = {_setting(fixed_value)}", fontsize=13, pad=10)
                note = axes.flat[5]
                note.axis("off")
                note.text(.05, .83, "Reading this grid", fontsize=15, weight="bold", transform=note.transAxes)
                margin_note = ("Positive per dataset: true above noise\nPositive mean can hide opposite signs\n"
                               if short == "margin" else "")
                note.text(.05, .70, "Labels: mean of 2 independent datasets\nGray: unavailable or not fully accepted\n"
                          "No interpolation or fitted surface\n" + margin_note + "\nFull individual values: SUMMARY.md\n"
                          "Same observed parent datasets",
                          fontsize=12, linespacing=1.4, va="top", transform=note.transAxes)
                bar = note.inset_axes([.08, .09, .82, .06])
                fig.colorbar(handle, cax=bar, orientation="horizontal", label=labels[metric])
                fig.suptitle(f"{task_title} — {title}\n5×5×5 primary grid at p128 · {summary['status']}", fontsize=18)
                _save_figure(fig, output, f"{task}_{short}_by_{fixed_parameter}")
                plt.close(fig)

            # Five rho colors; thin paired datasets and thick means, without fitting.
            fig, axes = plt.subplots(2, 3, figsize=(15, 9), layout="constrained")
            colors = plt.get_cmap("plasma")(np.linspace(.05, .85, 5))
            for ci, C in enumerate(LEVELS["C"]):
                ax = axes.flat[ci]
                for color, rho in zip(colors, LEVELS["rho"]):
                    cells = [cell_at(task, {"C": C, "rho": rho, "lr": lr}) for lr in LEVELS["lr"]]
                    for instance in INSTANCES:
                        values = [next((row.get(metric) for row in cell["per_instance"] if row["instance"] == instance), np.nan)
                                  for cell in cells]
                        values = [np.nan if value is None else value for value in values]
                        ax.plot(LEVELS["lr"], values, color=color, linewidth=.8, alpha=.32,
                                linestyle="--" if instance == 2 else ":", marker=".", markersize=3)
                    means = [cell["metrics"][metric]["mean"] for cell in cells]
                    ax.plot(LEVELS["lr"], [np.nan if value is None else value for value in means],
                            color=color, linewidth=2, marker="o", markersize=4, label=f"rho={_setting(rho)}")
                ax.set_xscale("log")
                ax.set_xticks(LEVELS["lr"], [_setting(v) for v in LEVELS["lr"]], rotation=25, fontsize=9)
                ax.set_ylim(-1.04 if short == "margin" else -.04, 1.04)
                if short == "margin":
                    ax.axhline(0, color="#374151", linewidth=.8, linestyle="--", alpha=.5)
                ax.set_xlabel("learning rate")
                ax.set_ylabel(labels[metric])
                ax.set_title(f"C = {_setting(C)}", fontsize=13)
                ax.grid(alpha=.15)
            note = axes.flat[5]
            note.axis("off")
            handles, legend_labels = axes.flat[0].get_legend_handles_labels()
            note.legend(handles, legend_labels, loc="upper left", frameon=False, fontsize=12)
            note.text(.05, .42, "Thin lines: individual datasets\nThick lines: two-dataset mean\n"
                      "Markers: measured values\n\nConnections are visual guides,\nnot predictions between points.\n"
                      "No confidence intervals.", fontsize=12, linespacing=1.6, va="top", transform=note.transAxes)
            fig.suptitle(f"{task_title} — {title}\nLearning-rate profiles at fixed C and rho", fontsize=18)
            _save_figure(fig, output, f"{task}_{short}_lr_profiles")
            plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(16, 10), layout="constrained")
    for ti, task in enumerate(TASKS):
        for mi, metric in enumerate(PATTERN_METRICS):
            ax = axes[ti, mi]
            handle = heatmap(ax, task, metric, {"C": EXTENSION["C"][0]}, "rho", "lr", EXTENSION, "upper_C")
            short_label = "support margin" if metric == "normalized_support_margin" else labels[metric]
            ax.set_title(f"{task.upper() if task == 'xor' else 'Ring'} — {short_label}", fontsize=14)
            fig.colorbar(handle, ax=ax, shrink=.8)
    fig.suptitle("Upper-C boundary check: C = 0.3162\nNine tested triples only; not a complete sixth grid plane", fontsize=17)
    _save_figure(fig, output, "upper_C_checks")
    plt.close(fig)


def write_report(root: Path, protocol: dict, rows: list, state: str) -> None:
    """Create a derived report without launching or selecting any experiment."""
    root = Path(root)
    summary = _summarize(protocol, list(rows), state)
    root.mkdir(parents=True, exist_ok=True)
    terminal = state == "complete" or state.startswith("stopped_")
    if terminal:
        _plots(root, summary)
    _atomic_text(root / "summary.json", json.dumps(summary, indent=2, allow_nan=False) + "\n")
    _atomic_text(root / "SUMMARY.md", _markdown(summary, terminal))
