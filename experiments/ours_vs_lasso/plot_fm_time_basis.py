"""Show matched time-basis contrasts and per-instance endpoint variability."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, StrMethodFormatter


OUT = Path("results/studies/fm_time_basis_20261212")
INK = "#183548"
GREY = "#516A7B"
LINE = "#D9E2E8"
ARMS = {"A": ("A  直接回归 · 固定", "#7392AC", "--", "o"),
        "B": ("B  直接回归 · 动态", "#13426F", "-", "o"),
        "C": ("C  FM · 固定", "#DD915B", "--", "D"),
        "D": ("D  FM · 动态", "#A73714", "-", "D")}


def load(name):
    with (OUT / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_curves(ax, rows):
    ax.set(xlim=(420, 9120), ylim=(-3, 104), yticks=range(0, 101, 25),
           xticks=[500, 1500, 3000, 4500, 6000, 7500, 9000])
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=LINE, lw=.75)
    ax.tick_params(length=0, labelcolor=GREY, pad=6, labelsize=9)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.axvline(3000, color="#7890A1", lw=1, ls=(0, (4, 3)))
    ax.text(3000, 108, "开始稀疏训练", ha="center", va="bottom", color=GREY, fontsize=9)
    for a, (_, color, style, marker) in ARMS.items():
        series = [r for r in rows if r["arm"] == a]
        x = [int(r["step"]) for r in series]
        y = [float(r["recall_pct"]) for r in series]
        assert x == list(range(500, 9001, 500))
        ax.plot(x, y, color=color, ls=style, marker=marker, linewidth=1.8 if a in "AB" else 1.45,
                markersize=5.5 if a in "AB" else 3, markeredgewidth=.3, clip_on=False)


def draw_table(ax, rows):
    ax.axis("off")
    ax.set(xlim=(0, 1), ylim=(7.7, -.95))
    pos = [.09, .30, .49, .70, .89]
    for x, label in zip(pos, ["数据种子", "A → B", "变化", "C → D", "变化"]):
        ax.text(x, -.55, label, color=GREY, fontsize=9.5, ha="center", va="center")
    ax.axhline(-.06, color=LINE, lw=1)
    assert len(rows) == 6
    for i, row in enumerate(rows):
        ax.text(pos[0], i+.43, row["seed"], color=GREY, fontsize=9.5, ha="center", va="center")
        for j, (left, right) in enumerate([("A", "B"), ("C", "D")]):
            x1, x2 = pos[1+2*j:3+2*j]
            val = float(row[f"{right}-{left}_pp"])
            color, bg = ("#006D5F", "#DCF3EC") if val > 0 else ("#A13B18", "#FCE7DA")
            if val == 0:
                color, bg = GREY, "#F0F4F7"
            ax.add_patch(plt.Rectangle((x2-.084, i+.035), .168, .82, lw=0, color=bg))
            ax.text(x1, i+.43, f"{row[left]}  →  {row[right]}", ha="center", va="center",
                    color=INK, fontsize=10)
            ax.text(x2, i+.43, f"{val:+.0f}" if val else "0", ha="center", va="center",
                    color=color, weight="bold", fontsize=10)
    ax.axhline(6.07, color=LINE, lw=1)
    ax.text(pos[0], 6.72, "平均", ha="center", va="center", fontsize=10, weight="bold", color=INK)
    for j, (left, right) in enumerate([("A", "B"), ("C", "D")]):
        x1, x2 = pos[1+2*j:3+2*j]
        v = [sum(int(r[a]) for r in rows)/6 for a in (left, right)]
        pp = sum(float(r[f"{right}-{left}_pp"]) for r in rows)/6
        ax.text(x1, 6.72, f"{v[0]:.2f} → {v[1]:.2f}", ha="center", va="center",
                color=INK, fontsize=9, weight="bold")
        ax.text(x2, 6.72, f"{pp:+.2f}" if pp else "0.00", ha="center", va="center",
                color=INK, fontsize=10, weight="bold")


def main():
    means = load("means.csv")
    pairs = load("paired.csv")
    plt.rcParams.update({"font.family": ["DejaVu Sans", "Microsoft YaHei", "SimHei"], "pdf.fonttype": 42})
    fig = plt.figure(figsize=(14.4, 9.3), facecolor="white")
    fig.text(.045, .935, "逐列时间基对真特征恢复的影响", fontsize=21, weight="bold", color=INK)
    fig.text(.046, .884, "左图为每 500 步的平均召回率。右表为第 9,000 步从固定基切换到动态基前后的命中列数，变化以召回率百分点表示。",
             color=GREY, fontsize=11)
    items = [Line2D([], [], label=name, color=color, lw=2, ls=style, marker=marker, markersize=4)
             for name, color, style, marker in ARMS.values()]
    fig.legend(handles=items, loc="upper left", bbox_to_anchor=(.038, .855), ncol=4,
               frameon=False, fontsize=10.5, labelcolor=INK, columnspacing=2.1)
    for y, task, label in [(.519, "xor", "XOR  ·  1,024 维  ·  Recall@2"),
                           (.121, "ring+xor", "Ring + XOR  ·  512 维  ·  Recall@4")]:
        fig.text(.045, y+.265, label, fontsize=14, color=INK, weight="bold")
        plot_curves(fig.add_axes([.08, y, .401, .215]), [r for r in means if r["task"] == task])
        draw_table(fig.add_axes([.529, y-.037, .438, .295]),
                   [r for r in pairs if r["task"] == task and int(r["step"]) == 9000])
    fig.text(.046, .028, "每项任务共 6 个数据实例。四组共享输入预训练、全局时间嵌入、门控和训练预算。曲线重合时，圆点与菱形标记叠加。",
             color=GREY, fontsize=10)
    fig.savefig(OUT/"recovery.png", dpi=150)
    fig.savefig(OUT/"recovery.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
