"""Plot saved Top-K recovery only; never train or alter a frozen study."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

FREEZE = "930881d7d07d308d51969bf69613cb3472137045c1e6479892f7d0cc51ce59dd"
ANCHOR = {"C": .1, "rho": .1, "lr": .001}
LABEL = {"C": "C", "rho": "rho", "lr": "Learning rate"}
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#6B4C9A"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_verified(root):
    assert sha(root / "freeze.json") == FREEZE, "Unexpected study freeze"
    completion = read(root / "completion.json")
    assert completion["status"] == "complete"
    assert sha(root / "summary.json") == completion["summary_sha256"]
    summary, protocol = read(root / "summary.json"), read(root / "study.json")
    assert sha(root / "study.json") == read(root / "freeze.json")["files"]["study.json"]
    declared = {j["job_id"]: j for j in protocol["all_jobs"]}
    rows = summary["rows"]
    assert len(rows) == len(declared) == 536
    assert {r["job_id"] for r in rows} == set(declared)
    result_hashes = {}
    for row in rows:
        job = declared[row["job_id"]]
        folder = "jobs" if row["source"] == "new" else "reused_jobs"
        relative = f"{folder}/{row['job_id']}/result.json"
        result = read(root / relative)
        accepted = read(root / folder / row["job_id"] / "accepted_job.json")
        digest = sha(root / relative)
        assert digest == accepted["result_sha256"]
        assert result["status"] == "complete_audited"
        assert result["input_sha256"] == job["input_sha256"]
        for key in ("task", "instance", "source", "region", "p"):
            assert row[key] == job[key]
        for key in ("C", "rho", "lr"):
            assert row[key] == job["config"][key]
        evaluation = result["evaluation"]
        assert row["recall_at_2"] == evaluation["recall_at_k"]
        assert row["recall_lower"] == row["recall_upper"] == row["recall_at_2"], "Unexpected ambiguous ranking tie"
        assert row["recall_at_2"] in (0, .5, 1)
        result_hashes[relative] = digest
    assert Counter(r["source"] for r in rows) == {"new": 428, "reused": 108}
    assert Counter(r["region"] for r in rows) == {"main": 500, "upper_C": 36}
    return rows, result_hashes


def fmt(value):
    return f"{value:.4g}"


def levels(rows, parameter):
    return sorted({r[parameter] for r in rows if r["region"] == "main"})


def curve(rows, task, varying, fixed, include_upper=False):
    subset = [r for r in rows if r["task"] == task
              and (include_upper or r["region"] == "main")
              and all(r[k] == v for k, v in fixed.items())]
    xs = sorted({r[varying] for r in subset})
    series = []
    for instance in (1, 2):
        points = {r[varying]: r["recall_at_2"] * 100 for r in subset if r["instance"] == instance}
        assert set(points) == set(xs)
        assert len([r for r in subset if r["instance"] == instance]) == len(xs)
        series.append([points[x] for x in xs])
    means = [(a + b) / 2 for a, b in zip(*series)]
    return xs, series, means


def decorate(ax, xs, varying, detailed=False):
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(xs))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{math.log10(x):g}" for x in xs])
    ax.set_ylim(-6, 108)
    ticks = [0, 50, 100] if detailed else [0, 25, 50, 75, 100]
    ax.set_yticks(ticks, [f"{v}%" for v in ticks])
    ax.set_xlabel("log\u2081\u2080(" + LABEL[varying] + ")")
    ax.grid(axis="both", color="#DCE2E8", lw=.7, alpha=.8)
    ax.set_axisbelow(True)
    for edge in ("top", "right"):
        ax.spines[edge].set_visible(False)
    for edge in ("bottom", "left"):
        ax.spines[edge].set_color("#ABB4BD")


def save(fig, output, name, files):
    for ext in ("png", "pdf"):
        path = output / f"{name}.{ext}"
        fig.savefig(path, dpi=180, facecolor="white")
        files[path.name] = sha(path)
    plt.close(fig)


def overview(rows, output, files):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    fig.subplots_adjust(left=.075, right=.98, bottom=.20, top=.83, wspace=.23, hspace=.57)
    fig.suptitle("Top-K accuracy: how C, rho and learning rate change recovery", fontsize=19, y=.97, fontweight="bold")
    fig.text(.5, .915, "Illustrative slices through C = 0.1, rho = 0.1, learning rate = 0.001 | p = 128", ha="center", fontsize=12)
    values = []
    for ti, task in enumerate(("ring", "xor")):
        for pi, varying in enumerate(("C", "rho", "lr")):
            ax = axes[ti, pi]
            fixed = {k: v for k, v in ANCHOR.items() if k != varying}
            xs, pair, means = curve(rows, task, varying, fixed, include_upper=varying == "C")
            for instance, ys, color, style, marker in zip((1, 2), pair, COLORS[:2], ("--", ":"), ("o", "s")):
                ax.plot(xs, ys, color=color, linestyle=style, marker=marker,
                        markersize=5.5, linewidth=1.5, alpha=.8)
            ax.plot(xs, means, color="#18212B", lw=2.2, marker="D", markersize=4.5, zorder=5)
            for x, y in zip(xs, means):
                ax.annotate(f"{y:.0f}%", (x, y), xytext=(0, -17 if y >= 75 else 9),
                            textcoords="offset points", ha="center", fontsize=10,
                            color="#18212B", bbox={"facecolor":"white", "edgecolor":"none", "alpha":.85, "pad":.6})
            if varying == "C":
                ax.axvspan(.100001, xs[-1] * 1.12, color="#64748B", alpha=.08)
                ax.text(xs[-1], 104, "upper-C", ha="center", fontsize=9, color="#526172")
            decorate(ax, xs, varying)
            ax.set_title(task.title() + " | " + ", ".join(f"{LABEL[k]} = {fmt(v)}" for k, v in fixed.items()), fontsize=11, loc="left", pad=11)
            if pi == 0:
                ax.set_ylabel("Top-K accuracy (Recall@2)")
            values.append({"task":task, "varying":varying, "fixed":fixed, "x":xs,
                           "instance_1_percent":pair[0], "instance_2_percent":pair[1], "mean_percent":means})
    legend = [Line2D([], [], color=COLORS[0], ls="--", marker="o", label="Dataset 1"),
              Line2D([], [], color=COLORS[1], ls=":", marker="s", label="Dataset 2"),
              Line2D([], [], color="#18212B", lw=2.2, marker="D", label="Mean of 2 datasets")]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.5, .075), ncol=3, frameon=False, fontsize=11)
    fig.text(.5, .047, "Points are measured values; connecting lines only guide the eye. No smoothing or uncertainty intervals.", ha="center", fontsize=10)
    fig.text(.5, .023, "Same previously observed datasets; these illustrative slices are not a universal pattern. Full conditional curves accompany this overview.", ha="center", fontsize=9.5, color="#475569")
    save(fig, output, "01_topk_log_overview", files)
    return values


def all_profiles(rows, output, varying, panel, color_by, name, files):
    fig, axes = plt.subplots(2, 5, figsize=(19, 8))
    fig.subplots_adjust(left=.055, right=.985, bottom=.19, top=.81, wspace=.20, hspace=.59)
    fig.suptitle(f"Top-K accuracy versus {LABEL[varying]} | all conditional slices", fontsize=20, fontweight="bold", y=.975)
    fig.text(.5, .925, f"Panels fix {LABEL[panel]}; each colored curve also fixes {LABEL[color_by]}. p = 128, Ring above / XOR below.", ha="center", fontsize=12)
    colored = levels(rows, color_by)
    legend = [Line2D([], [], color=color, marker="o", lw=2, label=f"{LABEL[color_by]} = {fmt(value)}")
              for value, color in zip(colored, COLORS)]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5, .897), ncol=5, frameon=False, fontsize=11)
    for ti, task in enumerate(("ring", "xor")):
        for index, panel_value in enumerate(levels(rows, panel)):
            ax = axes[ti, index]
            all_x = set()
            for color, value in zip(COLORS, colored):
                xs, pair, means = curve(rows, task, varying, {panel:panel_value, color_by:value}, include_upper=varying == "C")
                all_x.update(xs)
                for ys, style in zip(pair, ("--", ":")):
                    ax.plot(xs, ys, color=color, ls=style, lw=.85, alpha=.30)
                ax.plot(xs, means, color=color, marker="o", markersize=3, lw=1.7, alpha=.95)
            decorate(ax, sorted(all_x), varying, detailed=True)
            ax.set_title(f"{task.title()} | {LABEL[panel]} = {fmt(panel_value)}", fontsize=11, loc="left", pad=10)
            if index == 0:
                ax.set_ylabel("Top-K accuracy (Recall@2)")
            if varying == "C" and max(all_x) > .1:
                ax.axvspan(.100001, max(all_x)*1.12, color="#64748B", alpha=.08)
    fig.text(.5, .075, "Solid marked lines: two-dataset means. Thin dashed / dotted lines: datasets 1 / 2. All x-axes are logarithmic; y-axes are linear.", ha="center", fontsize=11)
    foot = ("Shaded upper-C points occur only at the nine observed combinations; other lines end at C = 0.1. " if varying == "C" else "")
    fig.text(.5, .041, foot + "Connections are visual guides, not interpolated results.", ha="center", fontsize=10)
    fig.text(.5, .014, "Two previously observed datasets per task, one split each. Main grid: 392 new + 108 reused fits. No new training for these figures.", ha="center", fontsize=9.5, color="#475569")
    save(fig, output, name, files)


def interactions(rows, output, files):
    """Three conditional planes through the same reference point, recovery only."""
    specs = [("rho", "C", "lr", .001, "C × rho"),
             ("lr", "C", "rho", .1, "C × learning rate"),
             ("lr", "rho", "C", .1, "rho × learning rate")]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.subplots_adjust(left=.065, right=.98, bottom=.16, top=.775, wspace=.23, hspace=.50)
    fig.suptitle("Interactions in Top-K recovery", fontsize=21, fontweight="bold", y=.98)
    fig.text(.5, .94, "Compare colored lines: does changing the x-axis parameter help at every value of the other parameter?", ha="center", fontsize=12)
    values = []
    markers = ("o", "s", "^", "D", "v")
    for col, (varying, color_by, fixed_key, fixed_value, pair_label) in enumerate(specs):
        colored = levels(rows, color_by)
        handles = [Line2D([], [], color=color, lw=2, marker=marker, markersize=5,
                          markerfacecolor="white", label=fmt(value))
                   for value, color, marker in zip(colored, COLORS, markers)]
        center = (axes[0, col].get_position().x0 + axes[0, col].get_position().x1) / 2
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(center, .915),
                   ncol=3, frameon=False, fontsize=10, title="Line color: " + LABEL[color_by], title_fontsize=10)
        for row_index, task in enumerate(("ring", "xor")):
            ax = axes[row_index, col]
            for color, marker, value in zip(COLORS, markers, colored):
                xs, pair, means = curve(rows, task, varying, {fixed_key:fixed_value, color_by:value})
                for ys, style in zip(pair, ("--", ":")):
                    ax.plot(xs, ys, color=color, ls=style, lw=.8, alpha=.20)
                ax.plot(xs, means, color=color, lw=2.3, marker=marker, markersize=5,
                        markerfacecolor="white", markeredgewidth=1.4, zorder=4)
                values.append({"task":task, "interaction":pair_label, "varying":varying,
                               "fixed":{fixed_key:fixed_value}, "line":{color_by:value},
                               "x":xs, "instance_1_percent":pair[0], "instance_2_percent":pair[1],
                               "mean_percent":means})
            decorate(ax, xs, varying)
            task_name = "XOR" if task == "xor" else "Ring"
            ax.set_title(f"{task_name}: {pair_label}\nHold {LABEL[fixed_key]} = {fmt(fixed_value)}", fontsize=11, loc="left", pad=10)
            if col == 0:
                ax.set_ylabel("Top-K accuracy (Recall@2)")
    fig.text(.5, .09, "Crossing or nonparallel mean curves show conditional interactions on the Top-K scale. Coincident curves overlap.", ha="center", fontsize=11)
    fig.text(.5, .055, "Solid marked lines: means of 2 datasets. Thin dashed / dotted lines: datasets 1 / 2. Log10 x labels; linear recovery percentages.", ha="center", fontsize=10)
    fig.text(.5, .022, "Illustrative planes through one reference setting; consult all-slice plots for the other fixed values. Previously observed data; no significance claim or smoothing.", ha="center", fontsize=9.5, color="#475569")
    save(fig, output, "05_topk_parameter_interactions", files)
    return values


def success_regions(rows, output, files):
    """Count tested C values with perfect recovery on every observed dataset."""
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle
    cs, rhos, lrs = (levels(rows, p) for p in ("C", "rho", "lr"))
    groups = [("All five C values", cs), ("Lower three C values", cs[:3]), ("Upper two C values", cs[3:])]
    records = []
    for title, selected_cs in groups:
        counts = []
        for rho in rhos:
            line = []
            for lr in lrs:
                successful = 0
                for C in selected_cs:
                    cell = [r for r in rows if r["region"] == "main" and r["C"] == C and r["rho"] == rho and r["lr"] == lr]
                    assert {(r["task"], r["instance"]) for r in cell} == {("ring", 1), ("ring", 2), ("xor", 1), ("xor", 2)}
                    assert len(cell) == 4
                    successful += all(r["recall_at_2"] == 1 for r in cell)
                line.append(successful)
            counts.append(line)
        records.append({"group":title, "C_values":selected_cs, "rho_rows":rhos, "lr_columns":lrs,
                        "full_recovery_counts":counts, "denominator":len(selected_cs)})
    fig, axes = plt.subplots(1, 3, figsize=(14, 7))
    fig.subplots_adjust(left=.07, right=.98, bottom=.27, top=.76, wspace=.20)
    fig.suptitle("Where does Top-K recovery reach 100% on all four datasets?", fontsize=19, fontweight="bold", y=.97)
    fig.text(.5, .905, "Each cell counts successful C settings. Example: 3/5 means three of the five tested C values pass at that rho and learning rate.", ha="center", fontsize=10.5)
    cmap = LinearSegmentedColormap.from_list("coverage", ["#F1F3F5", "#A4D6C9", "#00634E"])
    for index, (ax, record) in enumerate(zip(axes, records)):
        fractions = np.array(record["full_recovery_counts"]) / record["denominator"]
        im = ax.imshow(fractions, vmin=0, vmax=1, cmap=cmap, origin="lower", aspect="equal")
        for y in range(5):
            for x in range(5):
                n = record["full_recovery_counts"][y][x]
                ax.text(x, y, f"{n}/{record['denominator']}", ha="center", va="center",
                        fontsize=16, fontweight="bold", color="white" if fractions[y, x] >= .67 else "#23323D")
        ax.set_xticks(range(5), [f"{math.log10(v):g}" for v in lrs])
        ax.set_yticks(range(5), [f"{math.log10(v):g}" for v in rhos])
        ax.set_xticks([v-.5 for v in range(6)], minor=True)
        ax.set_yticks([v-.5 for v in range(6)], minor=True)
        ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="both", length=0, pad=7)
        ax.set_xlabel("log\u2081\u2080(Learning rate)", fontsize=12)
        ax.set_ylabel("log\u2081\u2080(rho)", fontsize=12)
        values = ", ".join(fmt(c) for c in record["C_values"])
        ax.set_title(record["group"] + "\nC = " + values, fontsize=10.5, pad=16)
        for spine in ax.spines.values():
            spine.set_visible(False)
        if index == 1:
            ax.add_patch(Rectangle((.5, -.5), 3, 3, fill=False, edgecolor="#F1A208", lw=3))
    cax = fig.add_axes((.35, .17, .30, .022))
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, .5, 1])
    cb.ax.set_xticklabels(["None", "Half", "All"])
    cb.set_label("Share of tested C settings passing the four-dataset criterion", fontsize=9.5)
    fig.text(.5, .075, "Outlined window: 26 of 27 lower-C triples pass. Counts describe tested configurations, not probabilities or independent repetitions.", ha="center", fontsize=10)
    fig.text(.5, .035, "Exploratory C grouping; no claimed breakpoint. Two previously observed datasets per task, p128. Main grid only; upper-C extension excluded.", ha="center", fontsize=9.5, color="#475569")
    save(fig, output, "06_topk_success_regions", files)
    return records


def focused_crossovers(rows, output, files):
    """Show only the four observed endpoints of three illustrative contrasts."""
    cs = levels(rows, "C")
    specs = [("ring", "rho", "C", cs[-2:], {"lr":.001}, [.1, 1.], "C changes the effect of rho"),
             ("ring", "lr", "C", cs[-2:], {"rho":.1}, [.001, .01], "C changes the effect of learning rate"),
             ("xor", "lr", "rho", [.1, 1.], {"C":.1}, [levels(rows, "lr")[1], .01], "rho changes the effect of learning rate")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.8))
    fig.subplots_adjust(left=.07, right=.98, bottom=.25, top=.62, wspace=.28)
    fig.suptitle("Interaction = the same parameter change has different effects", fontsize=18, fontweight="bold", y=.97)
    fig.text(.5, .90, "Three illustrative four-point comparisons. Only two mean lines per panel; intermediate measured settings are intentionally omitted here.", ha="center", fontsize=10)
    records = []
    for ax, (task, varying, color_by, selected, fixed, endpoints, title) in zip(axes, specs):
        handles = []
        for color, value in zip(COLORS[:2], selected):
            xs, pair, means = curve(rows, task, varying, {**fixed, color_by:value})
            ids = [xs.index(v) for v in endpoints]
            ys = [means[i] for i in ids]
            line, = ax.plot(endpoints, ys, color=color, lw=2.8, marker="o", markersize=8)
            for x, y in zip(endpoints, ys):
                ax.annotate(f"{y:.0f}%", (x, y), xytext=(0, -18 if y >= 75 else 10),
                            textcoords="offset points", ha="center", fontsize=13, fontweight="bold", color=color)
            handles.append(Line2D([], [], color=color, lw=2.5, marker="o", label=f"{color_by}={fmt(value)}: {ys[1]-ys[0]:+.0f} pp"))
            records.append({"task":task, "varying":varying, "line":{color_by:value}, "fixed":fixed,
                            "x":endpoints, "mean_percent":ys,
                            "instance_changes_pp":[series[ids[1]]-series[ids[0]] for series in pair]})
        decorate(ax, endpoints, varying)
        ax.set_xlim(endpoints[0]/1.35, endpoints[1]*1.35)
        ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.02), frameon=False, fontsize=10)
        task_name = "XOR" if task == "xor" else "Ring"
        ax.set_title(task_name + " | " + ", ".join(f"{LABEL[k]}={fmt(v)}" for k,v in fixed.items()), fontsize=11, loc="left", y=1.25)
        ax.set_ylabel("Top-K accuracy (Recall@2)")
    fig.text(.5, .125, "Opposite slopes make the reversal visible. 'pp' means percentage points. Each mean uses two datasets.", ha="center", fontsize=11)
    fig.text(.5, .065, "These selected examples demonstrate local interactions, not a global tuning law. Use the success-region map and complete curves for context.", ha="center", fontsize=10, color="#475569")
    save(fig, output, "07_topk_two_line_crossovers", files)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    assert not output.is_relative_to(root), "Derived figures must stay outside the frozen study"
    assert not output.exists(), "Use a new figure directory; never overwrite reviewed figures"
    rows, hashes = load_verified(root)
    output.mkdir(parents=True)
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "pdf.fonttype":42})
    files = {}
    slices = overview(rows, output, files)
    for varying, panel, color_by, name in [
        ("C", "rho", "lr", "02_topk_vs_C_all_slices"),
        ("rho", "C", "lr", "03_topk_vs_rho_all_slices"),
        ("lr", "C", "rho", "04_topk_vs_learning_rate_all_slices")]:
        all_profiles(rows, output, varying, panel, color_by, name, files)
    interaction_values = interactions(rows, output, files)
    coverage = success_regions(rows, output, files)
    crossovers = focused_crossovers(rows, output, files)
    record = {"kind":"saved-result visualization only", "study_root":str(root),
              "freeze_sha256":FREEZE, "completion_sha256":sha(root/'completion.json'),
              "summary_sha256":sha(root/'summary.json'), "script_sha256":sha(Path(__file__)),
              "metric":"Recall@2 only; percent of two true features recovered", "x_scale":"log", "x_tick_labels":"log10(parameter)", "y_scale":"linear",
              "instances_per_task":2, "independent_confirmation":False,
              "rows_checked":len(rows), "new_trainings_for_this_visualization":0,
              "overview_anchor":ANCHOR, "overview_selection":"Previously discussed anchor, illustrative rather than a selected optimum",
              "overview_values":slices, "interaction_overview_values":interaction_values,
              "success_regions":coverage, "focused_crossovers":crossovers,
              "source_result_hashes":hashes, "figure_sha256":files}
    (output/'provenance.json').write_text(json.dumps(record, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({"status":"complete", "rows_verified":len(rows), "figures":len(files), "output":str(output)}))


if __name__ == "__main__":
    main()
