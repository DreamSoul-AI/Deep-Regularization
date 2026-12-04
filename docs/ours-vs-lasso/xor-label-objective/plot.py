"""Plot direct versus denoising results for each of the nine XOR datasets."""
import csv
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


OUT = Path(__file__).resolve().parents[2] / "results/studies/xor_label_objective_20261204_v1"


def main(study_dir):
    with (study_dir/"summary.csv").open(newline="", encoding="utf8") as file:
        rows = [r for r in csv.DictReader(file) if r["seed"] != "all"]
    assert len(rows) == 9 and all(int(r["n"]) == 6 for r in rows)
    ranks = [j + j//3*.65 for j in range(len(rows))]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.9), sharey=True)
    fig.subplots_adjust(left=.21, right=.97, top=.73, bottom=.12, wspace=.19)
    fig.suptitle("Does label denoising improve XOR feature recovery?", x=.055, y=.965,
                 ha="left", fontsize=18, fontweight="bold", color="#1c303b")
    fig.text(.056, .868, "One row per dataset. Both arms use the same six folds and pretrained weights.",
             fontsize=10.5, color="#4f616a")
    colors = ["#a64d23", "#086960"]
    labels = ["Direct prediction", "Label denoising"]
    for ax, key, title in zip(axes, ["recall_pct","both"], ["Mean Recall@2", "Folds recovering both features"]):
        for y, r in zip(ranks, rows):
            a, b = (float(r[m+"_"+key]) for m in ("direct","denoise"))
            ax.plot([a,b],[y,y],color="#909ea3",lw=1.7)
            ax.plot(a,y,"s",color=colors[0],ms=5.3,zorder=3)
            ax.plot(b,y,"o",color=colors[1],mfc="none",mew=1.9,ms=9.7,zorder=4)
        ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", pad=8)
        if key == "recall_pct":
            ax.set(xlim=(-5,105),xticks=[0,25,50,75,100])
            ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
        else:
            ax.set(xlim=(-.25,6.25),xticks=range(7))
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#e3e8e9",linewidth=.8)
        for y in [(ranks[2]+ranks[3])/2,(ranks[5]+ranks[6])/2]:
            ax.axhline(y,color="#cbd3d7",lw=.8)
        ax.spines[["left","right","top"]].set_visible(False)
        ax.spines["bottom"].set_color("#bcc8c9")
        ax.tick_params(length=0,labelcolor="#314650",pad=6)
    axes[0].set_yticks(ranks,labels=[f"{r['dim']}D   /   {r['seed']}" for r in rows])
    axes[0].set_ylim(ranks[-1]+.65,-.65)
    axes[0].set_ylabel("Input dimension   /   data seed",fontsize=9)
    handles=[Line2D([],[],ls="",marker="s",color=colors[0],label=labels[0]),
             Line2D([],[],ls="",marker="o",ms=9,mew=1.8,mfc="none",color=colors[1],label=labels[1])]
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.045,.851),ncol=2,frameon=False)
    fig.savefig(study_dir/"paired_xor.png",dpi=175)
    fig.savefig(study_dir/"paired_xor.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=OUT)
    main(parser.parse_args().study_dir)
