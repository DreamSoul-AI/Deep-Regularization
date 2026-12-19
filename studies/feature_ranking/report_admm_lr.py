"""Plot ADMM support decisions for the learning-rate replay or confirmation."""

import argparse
import json
from pathlib import Path

import torch  # Load the Windows training runtime before the plotting backend.
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch


def plot(source, output):
    raw = json.loads(source.read_text(encoding="utf-8"))
    fig = plot_confirmation(raw["runs"]) if raw.get("confirm_constant") else plot_replay(raw["runs"])
    for suffix in (".svg", ".png"):
        fig.savefig(output.with_suffix(suffix), dpi=160)
    svg = output.with_suffix(".svg")
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines()) + "\n",
                   encoding="utf-8")
    plt.close(fig)


def plot_replay(runs):
    run, = (row for row in runs if (row["task"],row["seed"])==("xor",4))
    labels = {
        "original_cosine":"Cosine to 0.00003",
        "higher_floor":"Cosine with floor 0.0003",
        "constant_admm":"Constant during ADMM",
        "constant_all":"Constant 0.001 throughout Y training",
    }
    rows = []
    names = []
    for name, label in labels.items():
        tail = run["arms"][name]["history"][-32:]
        for j in (0,1):
            rows.append([item["truth_in_z"][j] for item in tail])
            names.append(f"{label} · feature {j+1}")
    fig, ax = plt.subplots(figsize=(9.5,4.7),layout="constrained")
    colors = ["#e5e8ed","#478b80"]
    ax.imshow(rows,cmap=ListedColormap(colors),vmin=0,vmax=1,aspect="auto")
    ax.set_yticks(range(len(names)),names,fontsize=9)
    ax.set_xticks([0,7,15,23,31],[tail[i]["step"] for i in (0,7,15,23,31)])
    ax.set_xlabel("Y-training step")
    ax.set_title("XOR · 512 features · seed 4, fold 0 · last 32 updates of Z")
    for i in (1.5,3.5,5.5):
        ax.axhline(i,color="white",lw=2)
    ax.spines[:].set_visible(False)
    ax.legend(handles=[Patch(color=c,label=label) for c,label in zip(colors,("Zero in Z","Retained in Z"),strict=True)],
              loc="upper center",bbox_to_anchor=(.5,-.18),ncol=2,frameon=False)
    return fig


def plot_confirmation(runs):
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 5.5), sharex=True, layout="constrained")
    fig.suptitle("512 features · second half of ADMM · mean across paired folds", fontweight="semibold")
    for i, task in enumerate(("xor", "ring")):
        task_runs = [row for row in runs if row["task"] == task]
        for key, label, color, zorder in (("original_cosine", "Cosine to 0.00003", "#54799d", 2),
                                          ("constant_all", "Constant 0.001", "#b6623a", 3)):
            traces = [row["arms"][key]["history"][-94:] for row in task_runs]
            steps = [row["step"] for row in traces[0]]
            both = [[int(all(row["truth_in_z"])) for row in trace] for trace in traces]
            flips = [[row["support_flips"] for row in trace] for trace in traces]
            axes[i, 0].step(steps, np.mean(both, axis=0), where="post", color=color, label=label,
                            lw=1.5 if zorder == 3 else 3., zorder=zorder)
            axes[i, 1].plot(steps, np.mean(flips, axis=0), color=color, label=label, lw=1.5)
        axes[i, 0].set_title(f"{task.upper()} · both true features retained", loc="left", fontsize=10)
        axes[i, 0].set_ylim(-.05, 1.06)
        axes[i, 0].set_yticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
        axes[i, 1].set_title(f"{task.upper()} · columns that change support", loc="left", fontsize=10)
        for panel in axes[i]:
            panel.spines[["top", "right"]].set_visible(False)
            panel.grid(axis="y", alpha=.2)
    axes[0, 0].legend(loc="lower right", frameon=False, fontsize=8)
    for panel in axes[1]:
        panel.set_xlabel("Y-training step")
    return fig


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    plot(args.source,args.out)
