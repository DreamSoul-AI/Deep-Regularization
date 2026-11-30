"""Accepted-only Top-K reporting for the paired 2x2x3 relationship study.

Predictions and model nominations are read from frozen artifacts. This reporter
does not fit models or change training, data, readouts, or accepted results.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from experiments.deep_regularization import study as common
from experiments.deep_regularization.predictive_report import _load_predictions, _number, _atomic_text

TASKS = ("ring", "xor")
COHORTS = {"old": (1, 2), "fresh": (3, 4)}
COHORT_LABELS = {"old": "Previously observed", "fresh": "Fresh"}
MODEL_IDS = ("product", "product_lr", "full3d", "quadratic_additive", "quadratic_full", "constant", "zero")
LEVELS = {"C": (.02, .08), "rho": (1., 4.), "lr": (.0002, .001, .005)}
TERMINAL = ("complete", "stopped_failure", "stopped_budget", "stopped_interrupted")


def _validate(protocol, models, prediction_rows):
    configs = protocol.get("configurations", protocol.get("configs", []))
    by_id = {c["config_id"]: c for c in configs}
    expected_triples = {(c, r, lr) for c in LEVELS["C"] for r in LEVELS["rho"] for lr in LEVELS["lr"]}
    triples = [tuple(c[k] for k in ("C", "rho", "lr")) for c in configs]
    if len(configs) != 12 or len(by_id) != 12 or set(triples) != expected_triples:
        raise ValueError("Relationship report requires the exact 12-point factorial")
    expected_jobs = {(t, cid, i) for t in TASKS for cid in by_id for i in (1, 2, 3, 4)}
    found, job_ids = set(), set()
    for job in protocol["jobs"]:
        identity = (job["task"], job["config_id"], job["instance"])
        if identity not in expected_jobs or identity in found or job["job_id"] in job_ids:
            raise ValueError("Duplicate or undeclared relationship job")
        if (job.get("cohort") not in COHORTS or job["instance"] not in COHORTS[job["cohort"]]
                or job.get("method") != "current" or job.get("p") != 128
                or any(job["config"][k] != by_id[job["config_id"]][k] for k in LEVELS)):
            raise ValueError("Relationship job cohort or worker configuration differs")
        found.add(identity)
        job_ids.add(job["job_id"])
    if found != expected_jobs or protocol.get("total_jobs") != 96:
        raise ValueError("Relationship report requires the complete 96-job declaration")
    nominations = {t: models["tasks"][t]["all_development"]["nominated_model"] for t in TASKS}
    if any(m not in MODEL_IDS[:5] for m in nominations.values()):
        raise ValueError("Invalid frozen model nomination")
    expected_predictions = {(t, cid, m) for t in TASKS for cid in by_id for m in MODEL_IDS}
    predictions = {}
    for row in prediction_rows:
        key = (row["task"], row["config_id"], row["model_id"])
        if key not in expected_predictions or key in predictions:
            raise ValueError("Duplicate or undeclared frozen prediction")
        if any(row[k] != by_id[row["config_id"]][k] for k in LEVELS):
            raise ValueError("Frozen prediction parameters differ")
        predictions[key] = _number(row["predicted_recall_at_2"], "frozen Recall@2 prediction")
    if set(predictions) != expected_predictions:
        raise ValueError("All 168 frozen predictions are required")
    if any(v != 0 for (t, cid, m), v in predictions.items() if m == "zero"):
        raise ValueError("Zero baseline must predict zero")
    lookup = {tuple(c[k] for k in LEVELS): c["config_id"] for c in configs}
    for task in TASKS:
        for lr in LEVELS["lr"]:
            a, b = lookup[.08, 1., lr], lookup[.02, 4., lr]
            if abs(predictions[task, a, "product"] - predictions[task, b, "product"]) > 1e-10:
                raise ValueError("Frozen product predictions violate their fixed-product identity")
    return configs, predictions, nominations


def _validated_sources(root, protocol, expected, result_sources):
    """Resolve an explicitly declared continuation without relabelling receipts."""
    if result_sources is None:
        return None
    if not isinstance(result_sources, dict) or set(result_sources) != {j["job_id"] for j in protocol["jobs"]}:
        raise ValueError("Result source mapping must cover every declared job exactly once")
    validated, checked = {}, {}
    for job_id, source in result_sources.items():
        if not isinstance(source, dict) or source.get("source") not in ("reused_parent", "new_continuation"):
            raise ValueError("Invalid continuation result source")
        location, digest = source.get("root"), source.get("freeze_sha256")
        if not isinstance(location, (str, Path)) or not Path(location).is_absolute():
            raise ValueError("Continuation result roots must be absolute")
        location = Path(location).resolve()
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Invalid continuation source freeze identity")
        if location not in checked:
            checked[location] = common.sha(location / "freeze.json")
        if checked[location] != digest:
            raise ValueError("Continuation source root or freeze identity differs")
        if source["source"] == "new_continuation":
            if location != root.resolve() or digest != expected:
                raise ValueError("New continuation results must belong to this frozen root")
        elif location == root.resolve():
            raise ValueError("Reused parent results must retain their separate source root")
        validated[job_id] = {"root": location, "freeze_sha256": digest, "source": source["source"]}
    return validated


def _accepted(root, protocol, state, expected, *, result_sources=None):
    result_sources = _validated_sources(root, protocol, expected, result_sources)
    rows, missing = [], {}
    for job in protocol["jobs"]:
        source = result_sources[job["job_id"]] if result_sources is not None else None
        source_root = source["root"] if source else root
        source_freeze = source["freeze_sha256"] if source else expected
        output = source_root / "jobs" / job["job_id"]
        if not (output / "accepted_job.json").exists():
            path = output / "run_status.json"
            status = common.read_json(path) if path.exists() else {}
            missing[job["job_id"]] = {"status": status.get("status", "unrun"), "error": status.get("error")}
            continue
        result, identity = common.verified_job_result(source_root, job, verify_payloads=state == "complete", expected=source_freeze)
        ev = result.get("evaluation", {})
        value = _number(ev.get("recall_at_k"), "accepted Recall@2")
        low = _number(ev.get("recall_at_k_lower", value), "Recall@2 lower bound")
        high = _number(ev.get("recall_at_k_upper", value), "Recall@2 upper bound")
        if value not in (0., .5, 1.) or not low <= value <= high:
            raise ValueError("Inconsistent accepted Recall@2 or tie bounds")
        row = {k: job[k] for k in ("job_id", "config_id", "task", "cohort", "instance", "p")}
        row.update({k: job["config"][k] for k in LEVELS})
        row.update(recall_at_2=value, recall_lower=low, recall_upper=high,
                   boundary_tie=bool(ev.get("boundary_crossed_by_tie", False)),
                   elapsed_seconds=result.get("elapsed_seconds"), result_identity=identity)
        if source:
            row.update(result_source=source["source"], result_root=str(source_root),
                       result_freeze_sha256=source_freeze)
        rows.append(row)
    if state == "complete" and len(rows) != 96:
        raise ValueError("Complete relationship study requires all 96 accepted results")
    return rows, missing


def _cells(protocol, configs, predictions, nominations, rows, missing):
    accepted = {r["job_id"]: r for r in rows}
    jobs = {(j["task"], j["config_id"], j["instance"]): j for j in protocol["jobs"]}
    cells = []
    for cohort, instances in COHORTS.items():
        for task in TASKS:
            for config in configs:
                cid = config["config_id"]
                forecasts = {m: predictions[task, cid, m] for m in MODEL_IDS}
                individual = []
                for instance in instances:
                    jid = jobs[task, cid, instance]["job_id"]
                    value = accepted.get(jid)
                    entry = {"instance": instance, "job_id": jid,
                             "status": "accepted" if value else missing[jid]["status"],
                             "error": None if value else missing[jid]["error"]}
                    entry.update({k: value[k] if value else None for k in ("recall_at_2", "recall_lower", "recall_upper")})
                    entry["absolute_deviation_from_predicted_pair_mean"] = {
                        m: abs(value["recall_at_2"] - forecasts[m]) if value else None for m in MODEL_IDS}
                    individual.append(entry)
                count = sum(v["recall_at_2"] is not None for v in individual)
                target = sum(v["recall_at_2"] for v in individual) / 2 if count == 2 else None
                cell = {**config, "task": task, "cohort": cohort, "per_instance": individual,
                        "accepted_instances": count, "expected_instances": 2,
                        "status": "complete" if count == 2 else ("provisional" if count else "unrun"),
                        "observed_mean_recall_at_2": target,
                        "observed_mean_lower": sum(v["recall_lower"] for v in individual) / 2 if count == 2 else None,
                        "observed_mean_upper": sum(v["recall_upper"] for v in individual) / 2 if count == 2 else None,
                        "predictions": forecasts, "nominated_model": nominations[task],
                        "absolute_errors": {m: abs(target - forecasts[m]) if target is not None else None for m in MODEL_IDS}}
                cells.append(cell)
    return cells


def _scores(cells, nominations):
    scores, nominated = [], []
    for cohort in COHORTS:
        for task in TASKS:
            completed = [c for c in cells if c["cohort"] == cohort and c["task"] == task and c["status"] == "complete"]
            for model in MODEL_IDS:
                errors = [c["absolute_errors"][model] for c in completed]
                scores.append({"cohort": cohort, "task": task, "model_id": model, "complete_pairs": len(completed),
                               "expected_pairs": 12, "mae": sum(errors) / len(errors) if errors else None,
                               "worst_absolute_error": max(errors) if errors else None,
                               "tie_ambiguous_pairs": sum(c["observed_mean_lower"] != c["observed_mean_upper"] for c in completed)})
            chosen = next(s for s in scores if s["cohort"] == cohort and s["task"] == task and s["model_id"] == nominations[task])
            nominated.append(dict(chosen))
        for model in (*MODEL_IDS, "nominated"):
            source = nominated if model == "nominated" else scores
            pair = [s for s in source if s["cohort"] == cohort and s["task"] in TASKS and (model == "nominated" or s["model_id"] == model)]
            maes = [s["mae"] for s in pair]
            worst = [s["worst_absolute_error"] for s in pair if s["worst_absolute_error"] is not None]
            macro = {"cohort": cohort, "task": "macro", "model_id": model, "complete_pairs": sum(s["complete_pairs"] for s in pair),
                     "expected_pairs": 24, "mae": sum(maes) / 2 if all(m is not None for m in maes) else None,
                     "worst_absolute_error": max(worst) if worst else None,
                     "tie_ambiguous_pairs": sum(s["tie_ambiguous_pairs"] for s in pair)}
            (nominated if model == "nominated" else scores).append(macro)
    return scores, nominated


def _definitions(configs):
    ids = {tuple(c[k] for k in LEVELS): c["config_id"] for c in configs}
    definitions = []
    def add(kind, label, triples):
        definitions.append({"contrast_id": f"contrast_{len(definitions):02d}", "kind": kind, "label": label,
                            "terms": [{"config_id": ids[t], "weight": weight} for t, weight in triples]})
    for lr in LEVELS["lr"]:
        add("fixed_product", f"Product fixed; lr={lr:g}", [((.08, 1., lr), 1), ((.02, 4., lr), -1)])
        add("fixed_ratio", f"Ratio fixed; lr={lr:g}", [((.08, 4., lr), 1), ((.02, 1., lr), -1)])
        for rho in LEVELS["rho"]:
            add("C_effect", f"C high-low; rho={rho:g}, lr={lr:g}", [((.08, rho, lr), 1), ((.02, rho, lr), -1)])
        for c in LEVELS["C"]:
            add("rho_effect", f"rho high-low; C={c:g}, lr={lr:g}", [((c, 4., lr), 1), ((c, 1., lr), -1)])
        add("C_rho_interaction", f"C x rho difference of differences; lr={lr:g}",
            [((.08, 4., lr), 1), ((.02, 4., lr), -1), ((.08, 1., lr), -1), ((.02, 1., lr), 1)])
    for c in LEVELS["C"]:
        for rho in LEVELS["rho"]:
            add("lr_high_low", f"LR high-low; C={c:g}, rho={rho:g}", [((c, rho, .005), 1), ((c, rho, .0002), -1)])
            add("lr_middle_ends", f"LR middle minus endpoints' mean; C={c:g}, rho={rho:g}",
                [((c, rho, .001), 1), ((c, rho, .0002), -.5), ((c, rho, .005), -.5)])
    return definitions


def _contrasts(cells, configs):
    lookup = {(c["cohort"], c["task"], c["config_id"]): c for c in cells}
    result = []
    for cohort, instances in COHORTS.items():
        for task in TASKS:
            for definition in _definitions(configs):
                terms = [(lookup[cohort, task, term["config_id"]], term["weight"]) for term in definition["terms"]]
                forecasts = {m: sum(w * c["predictions"][m] for c, w in terms) for m in MODEL_IDS}
                individual = []
                for index, instance in enumerate(instances):
                    outcomes = [(c["per_instance"][index], w) for c, w in terms]
                    complete = all(o["recall_at_2"] is not None for o, w in outcomes)
                    individual.append({"instance": instance, "job_ids": [o["job_id"] for o, w in outcomes],
                                       "value": sum(w * o["recall_at_2"] for o, w in outcomes) if complete else None,
                                       "lower": sum(w * o["recall_lower" if w > 0 else "recall_upper"] for o, w in outcomes) if complete else None,
                                       "upper": sum(w * o["recall_upper" if w > 0 else "recall_lower"] for o, w in outcomes) if complete else None})
                complete = all(i["value"] is not None for i in individual)
                low = sum(i["lower"] for i in individual) / 2 if complete else None
                high = sum(i["upper"] for i in individual) / 2 if complete else None
                result.append({**definition, "cohort": cohort, "task": task, "per_instance": individual,
                               "status": "complete" if complete else "incomplete",
                               "mean": sum(i["value"] for i in individual) / 2 if complete else None,
                               "lower": low, "upper": high, "tie_ambiguous": low != high if complete else None,
                               "predictions": forecasts})
    return result


def _fmt(value):
    return "—" if value is None else f"{value:.3f}"


def _markdown(s):
    lines = ["# C, rho and learning rate: paired relationship study", "",
             f"Status: **{s['status']}**. Accepted fits: **{s['completed_jobs']}/96**; complete pairs: **{s['complete_pairs']}/48**.", "",
             "The outcome is Top-K feature recovery (Recall@2), not classification accuracy. The 12 configurations form a full 2 x 2 x 3 factorial: C={0.02,0.08}, rho={1,4}, learning rate={0.0002,0.001,0.005}. Training remains fixed at 120 epochs.", "",
             "Previously observed instances 1/2 and fresh instances 3/4 are reported separately. Each task/cohort has only two independent instances. The same frozen response forecasts are assessed against each cohort; individual outcomes are never pooled into a four-instance confirmation.", "",
             "## Frozen model nominations", "", "| Task | Preselected model |", "|---|---|"]
    if "continuation" in s:
        lines[4:4] = [
            f"This separately authorized continuation reuses **{s['planned_reused_jobs']}** accepted parent fits and plans **{s['planned_new_jobs']}** fits, including one restart of the job stopped by a status-file access error. Accepted so far: **{s['reused_jobs']} reused + {s['new_completed_jobs']} newly completed**. The original failure record is preserved. Reuse supplies no new independent confirmation; models, forecasts and scientific settings remain fixed.", ""]
    lines += [f"| {t} | {m} |" for t, m in s["nominated_model"].items()]
    lines += ["", "Nominations remain fixed from development data. No response model is refitted or selected using these outcomes.", "",
              "## Forecast errors", "", "MAE compares a frozen forecast with a complete two-instance mean. Macro rows weight Ring and XOR equally within each cohort. Missing or failed outcomes have undefined errors, and incomplete pairs never enter MAE. Smaller error concerns the response estimate; it does not establish better feature recovery.", "",
              "| Cohort | Task | Model | Complete pairs | MAE | Worst absolute error | Ambiguous pairs |", "|---|---|---|---:|---:|---:|---:|"]
    for r in s["scores"]:
        lines.append(f"| {COHORT_LABELS[r['cohort']]} | {r['task']} | {r['model_id']} | {r['complete_pairs']}/{r['expected_pairs']} | {_fmt(r['mae'])} | {_fmt(r['worst_absolute_error'])} | {r['tie_ambiguous_pairs']} |")
    lines += ["", "## Parameter relationships", "",
              "Contrasts are computed within each instance before averaging its cohort. A nonzero contrast challenges an exact invariance on these tested settings; it does not establish a population law. Zero observed change is not proof of invariance. Bounds retain the frozen Top-K tie convention; ambiguous contrasts remain descriptive.", "",
              "- Fixed product: `(C=.08,rho=1) - (C=.02,rho=4)`, so C*rho=0.08 in both conditions. The original product-only response predicts zero change.",
              "- Fixed ratio: `(C=.08,rho=4) - (C=.02,rho=1)`, so C/rho=0.02 in both conditions.",
              "- C and rho effects each change only that parameter, conditional on the other two. Their difference of differences measures the C-by-rho interaction at each learning rate.",
              "- Learning-rate contrasts compare high versus low and middle versus the mean of the two endpoints, separately at all four C/rho combinations. The second contrast is discrete curvature on this equally spaced log grid, not proof of a continuous optimum.", "",
              "| Cohort | Task | Contrast | Instance changes | Mean | Tie bounds | Product-only forecast | Nominated forecast |", "|---|---|---|---|---:|---|---:|---:|"]
    for r in s["contrasts"]:
        if r["kind"] not in ("fixed_product", "fixed_ratio"):
            continue
        individual = ", ".join(f"I{i['instance']}: {_fmt(i['value'])}" for i in r["per_instance"])
        lines.append(f"| {COHORT_LABELS[r['cohort']]} | {r['task']} | {r['label']} | {individual} | {_fmt(r['mean'])} | [{_fmt(r['lower'])}, {_fmt(r['upper'])}] | {_fmt(r['predictions']['product'])} | {_fmt(r['predictions'][s['nominated_model'][r['task']]])} |")
    lines += ["", "All 116 cohort/task contrast records, their exact weighted terms, per-instance changes, bounds and seven frozen forecasts are in `summary.json`.", "",
              "## Every outcome and its frozen estimate", "", "| Cohort | Task | C | rho | Learning rate | Instance outcomes | Mean Recall@2 | Mean bounds | Nominated forecast |", "|---|---|---:|---:|---:|---|---:|---|---:|"]
    for c in s["cells"]:
        individual = ", ".join(f"I{i['instance']}: {_fmt(i['recall_at_2'])}" for i in c["per_instance"])
        lines.append(f"| {COHORT_LABELS[c['cohort']]} | {c['task']} | {c['C']:g} | {c['rho']:g} | {c['lr']:g} | {individual} | {_fmt(c['observed_mean_recall_at_2'])} | [{_fmt(c['observed_mean_lower'])}, {_fmt(c['observed_mean_upper'])}] | {_fmt(c['predictions'][c['nominated_model']])} |")
    if s["status"] in TERMINAL:
        lines += ["", "## Figures", "",
                  "![Previously observed instances](figures/recovery_old.png)", "",
                  "![Fresh instances](figures/recovery_fresh.png)", "",
                  "![Forecast errors](figures/prediction_errors.png)", "",
                  "![C and rho contrasts](figures/contrasts_C_rho.png)", "",
                  "![Learning-rate contrasts](figures/contrasts_lr.png)", "",
                  "Contrast ranges show the two individual values, not confidence intervals. Lines join tested settings only. The original studies and their plots are unchanged."]
    if s.get("stoppage"):
        lines += ["", f"Recorded stoppage: `{s['stoppage'].get('current_job')}`; {s['stoppage'].get('error')}. Remaining errors and outcomes are undefined."]
    lines += ["", "## Interpretation limits", "",
              "- Two fresh instances per task permit a small prospective check of predeclared relationships, not broad population inference. Previously observed instances remain a separate comparison cohort.",
              "- Each fixed-product or fixed-ratio contrast changes both C and rho; the full factorial supplies separate effects and interactions for interpretation.",
              "- Finite Adam training and the changing ADMM state do not imply invariance of recovery under a single product or ratio. No convergence or universal recovery law is claimed.",
              "- Model errors, contrasts and bounds preserve the frozen final-epoch Recall@2 definition. Native prediction, sparsity and margins are not success criteria or tie-breakers.",
              "- No automatic retry, extension, post-outcome refitting or promotion of defaults is part of this report.", ""]
    return "\n".join(lines)


def _plots(root, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    folder = root / "figures"
    folder.mkdir(exist_ok=True)
    def save(fig, name):
        for ext in ("png", "pdf"):
            fig.savefig(folder / f"{name}.{ext}", dpi=160, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    for cohort in COHORTS:
        fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.1), sharex=True, sharey=True)
        for i, task in enumerate(TASKS):
            for j, rho in enumerate(LEVELS["rho"]):
                ax = axes[i, j]
                for c, color in ((.02, "#0072b2"), (.08, "#d55e00")):
                    cells = sorted((x for x in summary["cells"] if x["cohort"] == cohort and x["task"] == task and x["rho"] == rho and x["C"] == c), key=lambda x: x["lr"])
                    x = [p["lr"] for p in cells]
                    y = [p["observed_mean_recall_at_2"] if p["observed_mean_recall_at_2"] is not None else float("nan") for p in cells]
                    ax.plot(x, y, "o-", color=color, lw=2, label=f"C={c:g}")
                    for offset, marker in ((0, "x"), (1, "+")):
                        values = [p["per_instance"][offset]["recall_at_2"] for p in cells]
                        ax.scatter(x, [v if v is not None else float("nan") for v in values], color=color, marker=marker, alpha=.55, s=45)
                ax.set_xscale("log")
                ax.set_xticks(LEVELS["lr"], ["0.0002", "0.001", "0.005"])
                ax.minorticks_off()
                ax.set(ylim=(-.05, 1.05), title=f"{task.upper() if task == 'xor' else 'Ring'}; rho={rho:g}")
                ax.grid(alpha=.2)
                if i == 1: ax.set_xlabel("Learning rate (log scale)")
                if j == 0: ax.set_ylabel("Top-K Recall@2")
        axes[0, 0].legend()
        fig.suptitle(f"{COHORT_LABELS[cohort]} cohort: paired factorial outcomes ({summary['status']})")
        fig.text(.5, .01, "Lines: two-instance means. Crosses: individual outcomes. Missing pairs have no mean; no interpolation is established.", ha="center", fontsize=9)
        fig.tight_layout(rect=(0, .04, 1, .95))
        save(fig, f"recovery_{cohort}")
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.5), sharey=True)
    short = ["Product", "+LR", "Full 3D", "Quad add.", "Quad full", "Mean", "Zero"]
    for i, cohort in enumerate(COHORTS):
        for j, task in enumerate(TASKS):
            ax = axes[i, j]
            rows = [next(s for s in summary["scores"] if s["cohort"] == cohort and s["task"] == task and s["model_id"] == m) for m in MODEL_IDS]
            values = [r["mae"] if r["mae"] is not None else float("nan") for r in rows]
            colors = ["#d55e00" if m == summary["nominated_model"][task] else "#7fa7c8" for m in MODEL_IDS]
            ax.bar(range(7), values, color=colors)
            ax.set_xticks(range(7), short, rotation=20)
            ax.set(ylim=(0, 1), title=f"{COHORT_LABELS[cohort]} / {task}: {rows[0]['complete_pairs']}/12 pairs")
            ax.grid(axis="y", alpha=.2)
            ax.set_axisbelow(True)
            if j == 0: ax.set_ylabel("MAE of mean Recall@2")
    fig.suptitle("Frozen forecast errors; orange marks the preselected model")
    fig.tight_layout(rect=(0, 0, 1, .95))
    save(fig, "prediction_errors")
    for name, lr_only in (("contrasts_C_rho", False), ("contrasts_lr", True)):
        definitions = [d for d in _definitions(summary["configurations"]) if d["kind"].startswith("lr_") == lr_only]
        fig, axes = plt.subplots(1, 4, figsize=(19.5, 6.4 if lr_only else 11.5), sharey=True)
        for ax, (cohort, task) in zip(axes, ((c, t) for c in COHORTS for t in TASKS)):
            for index, definition in enumerate(definitions):
                r = next(r for r in summary["contrasts"] if r["cohort"] == cohort and r["task"] == task and r["contrast_id"] == definition["contrast_id"])
                values = [p["value"] for p in r["per_instance"] if p["value"] is not None]
                if values:
                    ax.plot([min(values), max(values)], [index, index], color="#999999", lw=1.5)
                    ax.scatter(values, [index] * len(values), color="#999999", marker="x", s=24)
                if r["mean"] is not None: ax.scatter([r["mean"]], [index], color="black", marker="D", s=26, zorder=5)
                ax.scatter([r["predictions"]["product"]], [index + .15], facecolors="none", edgecolors="#0072b2", marker="^", s=28)
                ax.scatter([r["predictions"][summary["nominated_model"][task]]], [index - .15], color="#d55e00", marker="s", s=20)
            ax.axvline(0, color="black", alpha=.4, lw=1)
            ax.set_title(f"{COHORT_LABELS[cohort]}\n{task.upper() if task == 'xor' else 'Ring'}")
            ax.set_xlabel("Change in Recall@2")
            ax.set_xlim(-2.05 if not lr_only else -1.05, 2.05 if not lr_only else 1.05)
            ax.grid(axis="x", alpha=.2)
        axes[0].set_yticks(range(len(definitions)), [d["label"] for d in definitions], fontsize=8)
        axes[0].invert_yaxis()
        handles = [Line2D([], [], color="black", marker="D", linestyle="none", label="Observed pair mean"),
                   Line2D([], [], color="#999999", marker="x", label="Two-instance range (not CI)"),
                   Line2D([], [], color="#0072b2", marker="^", markerfacecolor="none", linestyle="none", label="Frozen product forecast"),
                   Line2D([], [], color="#d55e00", marker="s", linestyle="none", label="Frozen nominated forecast")]
        fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9)
        fig.suptitle("Learning-rate contrasts" if lr_only else "Product, ratio, simple effects and C-by-rho interactions")
        fig.tight_layout(rect=(0, .055, 1, .96))
        save(fig, name)


def summarize(root, protocol, state, *, result_sources=None):
    """Verify accepted results and frozen forecasts, then return the saved summary."""
    if state not in ("prepared", "running", *TERMINAL):
        raise ValueError("Unsupported relationship report state")
    root = Path(root)
    expected, models, prediction_rows = _load_predictions(root, protocol)
    configs, predictions, nominations = _validate(protocol, models, prediction_rows)
    rows, missing = _accepted(root, protocol, state, expected, result_sources=result_sources)
    cells = _cells(protocol, configs, predictions, nominations, rows, missing)
    scores, nominated = _scores(cells, nominations)
    summary = {"schema": 1, "study_id": protocol["study_id"], "status": state, "freeze_sha256": expected,
               "prediction_artifacts": protocol["prediction_artifacts"], "metric": "Recall@2",
               "completed_jobs": len(rows), "total_jobs": 96, "complete_pairs": sum(c["status"] == "complete" for c in cells),
               "expected_pairs": 48, "configurations": configs, "rows": rows, "cells": cells,
               "nominated_model": nominations, "scores": scores, "nominated_scores": nominated,
               "contrasts": _contrasts(cells, configs), "provisional": state != "complete"}
    if result_sources is not None:
        summary.update(continuation=protocol.get("continuation", {}),
                       planned_reused_jobs=sum(s["source"] == "reused_parent" for s in result_sources.values()),
                       planned_new_jobs=sum(s["source"] == "new_continuation" for s in result_sources.values()),
                       reused_jobs=sum(r["result_source"] == "reused_parent" for r in rows),
                       new_completed_jobs=sum(r["result_source"] == "new_continuation" for r in rows))
    failure = root / "controller_failure.json"
    if state.startswith("stopped") and failure.exists():
        saved = common.read_json(failure)
        summary["stoppage"] = {k: saved.get(k) for k in ("status", "current_job", "error", "stopped_utc")}
    if state in TERMINAL:
        _plots(root, summary)
    _atomic_text(root / "summary.json", json.dumps(summary, indent=2, allow_nan=False) + "\n")
    _atomic_text(root / "SUMMARY.md", _markdown(summary))
    return summary
