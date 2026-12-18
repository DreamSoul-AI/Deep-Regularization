"""Draw mean recovery paths and the original hit counts for each paired instance."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
import numpy as np


OUT = Path("results/studies/fm_label_path_20261212")
COLORS = {"Direct": "#243858", "FM-0": "#788895", "FM-low": "#008476",
          "FM-high": "#C46216", "FM-full": "#8343A9"}
INK = "#182F42"
MUTED = "#536978"
SCALE = LinearSegmentedColormap.from_list("hits", ["#EFF3F5", "#B0DED9", "#00605A"])


def draw_path(ax, rows, task):
    ax.axvline(3000, color="#8194A3", lw=1, ls=(0, (4, 3)))
    ax.text(3000, 109, "开始稀疏训练", ha="center", va="bottom", color=MUTED, fontsize=9)
    curves = {}
    for arm, color in COLORS.items():
        path = [r for r in rows if r["task"] == task and r["arm"] == arm]
        steps = [int(r["step"]) for r in path]
        assert steps == list(range(500, 9001, 500))
        values = [float(r["recall_pct"]) for r in path]
        curves[arm] = values
        ax.plot(steps, values, color=color, lw=2 if arm in ("Direct", "FM-full") else 1.6,
                marker="o" if arm != "FM-full" else "D", markersize=5.3 if arm == "Direct" else 3.2,
                ls="--" if arm in ("FM-0", "FM-high") else "-", clip_on=False)
    if curves["FM-full"] == curves["Direct"]:
        ax.text(6240, 66, "Direct 和 FM-full 在 18 次读出中均重合",
                bbox=dict(boxstyle="round,pad=.35", facecolor="#F3F0F8", edgecolor="none"),
                ha="center", va="center", color=INK, fontsize=9.5)
    ax.set(xlim=(450, 9100), ylim=(-3, 104), yticks=np.arange(0, 101, 25),
           xticks=[500, 1500, 3000, 4500, 6000, 7500, 9000])
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#D9E1E5", lw=.75)
    ax.tick_params(length=0, labelcolor=MUTED, pad=6, labelsize=9)


def draw_hits(ax, rows, task, seeds, k):
    table = {(r["arm"], int(r["seed"])): int(r["hits"]) for r in rows
             if r["task"] == task and int(r["step"]) == 9000}
    assert len(table) == 30
    ax.set(xlim=(-2.1, 8.7), ylim=(5, 0))
    ax.axis("off")
    for j, (arm, color) in enumerate(COLORS.items()):
        hits = [table[arm, seed] for seed in seeds]
        ax.text(-.16, j+.5, arm, va="center", ha="right", color=color, weight="bold", fontsize=10)
        for i, count in enumerate(hits):
            ax.add_patch(plt.Rectangle((i+.02, j+.03), .96, .94, color=SCALE(count/k), lw=0))
            ax.text(i+.5, j+.5, str(count), ha="center", va="center", fontsize=12,
                    weight="bold", color="white" if count/k >= .75 else INK)
        ax.text(6.81, j+.5, f"{100*np.mean(hits)/k:.1f}%", ha="center", va="center",
                color=INK, weight="bold", fontsize=10)
        ax.text(8.13, j+.5, f"{hits.count(k)}/6", ha="center", va="center", color=INK, fontsize=10)
    for i, seed in enumerate(seeds):
        ax.text(i+.5, -.2, str(seed), fontsize=8.1, ha="center", va="bottom", color=MUTED)
    for x, label in [(6.81, "平均召回"), (8.13, "全部找齐")]:
        ax.text(x, -.19, label, ha="center", va="bottom", color=MUTED, fontsize=9)


def main():
    with (OUT / "trajectory.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with (OUT / "means.csv").open(encoding="utf-8") as f:
        means = list(csv.DictReader(f))
    plt.rcParams.update({"font.family": ["DejaVu Sans", "Microsoft YaHei", "SimHei"], "pdf.fonttype": 42})
    fig = plt.figure(figsize=(14, 8.5), facecolor="white")
    fig.text(.048, .942, "Flow Matching 能提高真特征恢复率吗？", color=INK,
             fontsize=21, weight="bold")
    fig.text(.049, .891, "左图为 6 个独立数据实例的平均召回率。右表每列对应一个数据种子，格内为第 9,000 步命中的真特征数。",
             color=MUTED, fontsize=11)
    items = [Line2D([], [], color=color, label=name, lw=2.4,
                    marker="D" if name == "FM-full" else "o", markersize=5 if name == "Direct" else 3.5,
                    ls="--" if name in ("FM-0", "FM-high") else "-") for name, color in COLORS.items()]
    fig.legend(handles=items, loc="upper left", bbox_to_anchor=(.04, .867), ncol=5,
               frameon=False, fontsize=11, labelcolor=INK)
    for y, task, label, k in [(.532, "xor", "XOR  ·  1,024 维  ·  Recall@2", 2),
                              (.133, "ring+xor", "Ring + XOR  ·  512 维  ·  Recall@4", 4)]:
        seeds = sorted({int(r["seed"]) for r in rows if r["task"] == task})
        fig.text(.048, y+.246, label, fontsize=14, color=INK, weight="bold")
        draw_path(fig.add_axes([.086, y, .376, .198]), means, task)
        draw_hits(fig.add_axes([.49, y, .485, .2]), rows, task, seeds, k)
    fig.text(.048, .042, "横轴为监督更新步数。各组共享输入预训练权重、监督批次和门控配置。曲线每 500 步记录一次，重合处仅显示上层线条。",
             color=MUTED, fontsize=10)
    fig.savefig(OUT / "recovery.png", dpi=165)
    fig.savefig(OUT / "recovery.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
