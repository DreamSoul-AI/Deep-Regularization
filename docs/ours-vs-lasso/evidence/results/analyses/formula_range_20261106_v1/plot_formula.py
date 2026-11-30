"""Reproduce the saved-run check of the previously reported seven-term formula."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


OUT = Path(__file__).resolve().parent
STUDIES = OUT.parent.parent / "studies"
DENSE = STUDIES / "dense_grid_20261029_v1"
SCALE = STUDIES / "predictive_scaling_20261030_v1"
REL = STUDIES / "relationship_20261101_continuation_v1"
# Coefficients as printed, in percentage points. Order: 1, x, y, z, xy, xz, yz.
COEFFICIENTS = {
    "Ring": [65.10, -11.27, -3.04, 1.22, 1.05, 3.19, -4.57],
    "XOR": [56.50, -10.73, -10.13, 2.60, 2.50, 1.84, -12.20],
}
LEVEL_LABELS = ["Main grid", "Upper C", "Larger scale"]
BOX = ((.02, .08), (1., 4.), (.0002, .005))


def verified_json(path, sha):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"Source hash mismatch for {path}")
    return json.loads(data)


def full3d(model, params):
    # Use the November relationship model, which supplied the 12 original forecasts.
    fit = model["models"]["full3d"]["fitted"]
    assert np.array_equal(fit["projection"], np.eye(3))
    diff = (np.asarray(model["training_log10_parameters"]) - np.log10(params)) / fit["bandwidths"]
    raw = fit["target_mean"] + np.exp(-.5 * (diff * diff).sum(axis=1)) @ fit["dual_weights"]
    return 100 * np.clip(raw, 0, 1)


def evaluate():
    models = verified_json(REL / "models.json", "4fb4aaf54e8c42d8c26467e00c42c344484003c412a15ecd08e66584c6c18100")["tasks"]
    forecasts = verified_json(REL / "predictions.json", "3b5a1ae3def25bfb7350897250827a91148b5b78742ebd56264d05408a65e00c")
    for row in forecasts["rows"]:
        if row["model_id"] == "full3d":
            params = [row[key] for key in ("C", "rho", "lr")]
            pred = full3d(models[row["task"]]["all_development"], params)
            assert abs(pred - 100 * row["predicted_recall_at_2"]) < 1e-8

    result = []
    for root, digest in (
        (DENSE, "ff46d6fb914cf7593c92e3bde5586a4fd17faa323ad0c6f22bbc371327828f2d"),
        (SCALE, "0a4c9f0690fd9270bc329f47664fbfa082a64870af4ee1289ffe5ebc728ff90f"),
    ):
        summary = verified_json(root / "summary.json", digest)
        completion = json.loads((root / "completion.json").read_bytes())
        assert completion["summary_sha256"] == digest and summary["status"] == completion["status"] == "complete"
        for cell in summary["cells"]:
            task = "Ring" if cell["task"] == "ring" else "XOR"
            assert cell["task"] in models and cell["status"] == "complete"
            C, rho, lr = params = [cell[key] for key in ("C", "rho", "lr")]
            x, y, z = np.log2(C/.04), np.log2(rho/2), np.log(lr/.001)/np.log(5)
            raw = np.dot(COEFFICIENTS[task], [1, x, y, z, x*y, x*z, y*z])
            pred = np.clip(raw, 0, 100)
            pair = sorted(cell["per_instance"], key=lambda v: v["instance"])
            assert [v["instance"] for v in pair] == [1, 2]
            assert all(v["recall_lower"] == v["recall_at_2"] == v["recall_upper"] for v in pair)
            first, second = [100 * v["recall_at_2"] for v in pair]
            actual = (first + second) / 2
            saved = cell["metrics"]["recall_at_2"]["mean"] if root == DENSE else cell["observed_mean_recall_at_2"]
            assert actual == 100 * saved
            outside = [name for name, val, (lo, hi) in zip(("C", "rho", "lr"), params, BOX)
                       if val < lo or val > hi]
            group = {"main": "Main grid", "upper_C": "Upper C", "scaling": "Larger scale"}[cell.get("region", "scaling")]
            result.append(dict(task=task, group=group, C=C, rho=rho, lr=lr,
                               outside_axes=",".join(outside), in_box=not outside,
                               raw_pred_pct=raw, pred_pct=pred, actual_pct=actual,
                               error_pp=pred-actual, raw_error_pp=raw-actual,
                               I1_pct=first, I2_pct=second, I1_job=pair[0]["job_id"], I2_job=pair[1]["job_id"],
                               full3d_pct=full3d(models[cell["task"]]["all_development"], params)))
    for task in COEFFICIENTS:
        cases = [v for v in result if v["task"] == task]
        assert Counter(v["group"] for v in cases) == dict(zip(LEVEL_LABELS, (125, 9, 16)))
        assert len({(v["C"], v["rho"], v["lr"]) for v in cases}) == 150
        assert sum(v["in_box"] for v in cases) == 6
        teacher_data = models[task.lower()]["all_development"]
        indexed = {tuple(np.round(np.log10([v["C"], v["rho"], v["lr"]]), 12)): v["actual_pct"] / 100 for v in cases}
        assert all(indexed[tuple(np.round(point, 12))] == target for point, target in
                   zip(teacher_data["training_log10_parameters"], teacher_data["training_mean_recall_at_2"]))
    return result


TEAL, BLUE, ORANGE = "#00796b", "#416b96", "#bd5426"


def scatter_panel(ax, rows, title):
    # Count exact overlaps at identical bounded forecasts and observed means.
    groups = Counter()
    for v in rows:
        raw = v["raw_pred_pct"]
        kind = "low" if raw < 0 else "high" if raw > 100 else "inside" if v["in_box"] else "outside"
        groups[(kind, float(v["pred_pct"]), v["actual_pct"])] += 1
    styles = {"outside": ("o", BLUE), "inside": ("D", TEAL), "low": ("<", ORANGE), "high": (">", ORANGE)}
    for kind, (marker, color) in styles.items():
        for (group, pred, actual), count in groups.items():
            if group == kind:
                ax.scatter(pred, actual, s=32 + 68*np.log2(count), marker=marker, color=color,
                           edgecolors="white", linewidths=.5, alpha=.88, zorder=3)
                if count >= 3:
                    ax.text(pred, actual, str(count), ha="center", va="center", fontsize=7,
                            color="white", weight="bold", zorder=4)
    ax.plot([0, 100], [0, 100], color="#69757b", ls="--", lw=1, zorder=1)
    ax.set(xlim=(-9, 109), ylim=(-9, 109), xticks=range(0,101,25), yticks=range(0,101,25), aspect="equal")
    ax.grid(color="#e4e8ea", lw=.6)
    mae = np.mean([abs(v["error_pp"]) for v in rows])
    ax.set_title(f"{title}  ·  {len(rows)} settings\nMean absolute error {mae:.1f} pp", fontsize=11, loc="left")
    ax.set_xlabel("Predicted Recall@2 (%)")


def draw(task, rows):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#adb8bd", "text.color": "#203342",
                         "axes.labelcolor": "#203342", "xtick.color": "#3a4e5c", "ytick.color": "#3a4e5c"})
    fig = plt.figure(figsize=(12.0, 7.6))
    fig.text(.075, .952, f"{task}   /   Predicted and observed Recall@2", fontsize=21, weight="bold")
    fig.text(.075, .911, "Each point is one setting, averaged over the same two datasets. The dashed line marks an exact prediction.", fontsize=10)
    top = fig.add_gridspec(1, 3, left=.085, right=.975, top=.81, bottom=.49, wspace=.27)
    for idx, label in enumerate(LEVEL_LABELS):
        ax = fig.add_subplot(top[0, idx])
        scatter_panel(ax, [v for v in rows if v["group"] == label], label)
        if idx == 0:
            ax.set_ylabel("Observed Recall@2 (%)")
    handles = [Line2D([], [], marker=m, color=c, linestyle="none", markersize=7, label=l)
               for m, c, l in (("D", TEAL, "Inside original range"), ("o", BLUE, "Outside range"),
                               (">", ORANGE, "Clipped to 0 or 100%"))]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.075,.41), frameon=False,
               ncol=3, columnspacing=1.7, handletextpad=.35, borderaxespad=0)
    fig.text(.69,.403,"Larger markers show coincident settings.", fontsize=9)
    fig.text(.075,.338,"Where the dense grid misses", fontsize=15, weight="bold")
    fig.text(.075,.309,"Signed error in percentage points. Blue indicates underprediction, red overprediction. Boxes mark settings inside the original range.", fontsize=9.5)
    grid = [v for v in rows if v["group"] == "Main grid"]
    cvals, rvals, lrvals = [sorted({v[k] for v in grid}) for k in ("C", "rho", "lr")]
    bottom = fig.add_gridspec(1, 5, left=.09, right=.97, bottom=.092, top=.245, wspace=.22)
    for idx, lr in enumerate(lrvals):
        ax = fig.add_subplot(bottom[0, idx])
        errors = np.full((5,5), np.nan)
        for v in grid:
            if v["lr"] == lr:
                i, j = cvals.index(v["C"]), rvals.index(v["rho"])
                errors[i, j] = v["error_pp"]
                if v["in_box"]:
                    ax.add_patch(Rectangle((j-.47, i-.47), .94,.94, lw=1.6, ec="#1b2730", fill=False))
        assert np.isfinite(errors).all()
        image = ax.imshow(errors, origin="lower", cmap="RdBu_r", vmin=-100, vmax=100, interpolation="nearest", aspect="auto")
        ax.set_title(f"lr = {lr:.2g}", fontsize=9, pad=5)
        ax.set_xticks(range(5), ["0.1", ".316", "1", "3.16", "10"])
        ax.set_yticks(range(5), [".001", ".00316", ".01", ".0316", ".1"] if idx==0 else [])
        ax.tick_params(labelsize=8, length=0)
        if idx==0:
            ax.set_ylabel("C")
    fig.text(.515, .049, "ρ", ha="center", fontsize=11)
    bar = fig.colorbar(image, cax=fig.add_axes([.76,.044,.19,.012]), orientation="horizontal", ticks=[-100,0,100])
    bar.ax.tick_params(labelsize=8, length=2)
    fig.savefig(OUT / f"{task.lower()}_predicted_vs_actual.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    rows = evaluate()
    with (OUT / "paired_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for task in COEFFICIENTS:
        draw(task, [v for v in rows if v["task"] == task])
