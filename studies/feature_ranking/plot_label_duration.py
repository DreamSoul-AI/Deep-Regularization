"""Draw the equal-weight Covertype comparison from report_label_duration.py output."""
import argparse
import csv
from pathlib import Path
from statistics import mean

import torch  # Initialize the native runtime before numpy on the study's Windows host.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


def plot(source, output):
    with source.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    font = next((name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei")
                 if name in {f.name for f in font_manager.fontManager.ttflist}), "sans-serif")
    plt.rcParams.update({"font.family": font, "axes.unicode_minus": False,
                         "svg.fonttype": "none", "font.size": 11})
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.5), sharey=True)
    fig.subplots_adjust(left=.095, right=.964, top=.799, bottom=.145, wspace=.16, hspace=.48)
    ink = "#172942"
    styles = [("ce", "CE", "#697686", "s"), ("continuous", "连续 Flow", "#1667BD", "^"),
              ("discrete", "离散 Flow", "#CC5211", "o")]
    for i, warm in enumerate(("3000", "12000")):
        for j, (case, title) in enumerate([("random_feats", "随机噪声"), ("secondorder_feats", "二阶扩列")]):
            ax = axes[i, j]
            for key, label, color, marker in styles:
                ys = []
                for step in ("0", "6000", "24000"):
                    group = [float(r[key]) for r in rows if case in r["case"] and
                             r["warm"] == warm and r["post"] == step]
                    if len(group) != 2:
                        raise ValueError("Expected both expansion levels")
                    ys.append(mean(group))
                ax.plot(range(3), ys, marker=marker, color=color, lw=2.2, ms=7, label=label,
                        markeredgecolor="white", markeredgewidth=.8)
            ax.set_title(f"{title}    ·    Y 预热 {int(warm):,} 步", color=ink, loc="left", fontsize=13, pad=8)
            ax.set_xticks(range(3), ["预热末", "正式 6,000 步", "正式 24,000 步"])
            ax.set_xlim(-.11, 2.11)
            ax.set_ylim(92.20, 93.01)
            ax.set_yticks([92.2, 92.4, 92.6, 92.8, 93.0])
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#DFE6ED", lw=.85)
            ax.tick_params(length=0, colors="#485A72", pad=6)
            for spine in ax.spines.values():
                spine.set_visible(False)
    fig.text(.032, .936, "Covertype 选列后重训 MLP 的测试准确率（%）",
             color=ink, fontsize=18, weight="bold")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper left",
               bbox_to_anchor=(.024, .919), ncol=3, frameon=False)
    fig.text(.035, .038, "每点平均 50% 和 75% 两种扩列条件，各含 3 个下游初值。共用一个数据划分。横轴按训练阶段排列，纵轴局部放大。",
             fontsize=10, color="#455A73")
    fig.savefig(output, dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("means", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    plot(args.means, args.output)
