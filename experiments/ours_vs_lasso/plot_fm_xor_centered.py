"""Plot the final, verified Top-2 readouts without loading any model or selecting epochs."""
import argparse
import csv
from pathlib import Path

from .report_fm_xor_centered import ARMS, DOC, SEEDS, verify


def render(folder):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager, pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    with (folder/"paired.csv").open(encoding="utf8", newline="") as f:
        rows = {(int(r["seed"]), r["arm"]): r for r in csv.DictReader(f)}
    available = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC",
                                 "PingFang SC", "SimHei") if f in available), None)
    zh = family is not None
    names = (["P2  余弦遮列", "P2-C  保留均值", "限制放大倍数", "末段减弱扰动",
              "降低 gate 学习率", "ADMM 正则渐增"] if zh else
             ["P2 cosine", "P2-C centered", "RMS scaling", "Late taper", "Slower gate", "ADMM ramp"])
    plt.rcParams.update({"font.family":family or "DejaVu Sans", "pdf.fonttype":42})
    fg, dim, rule = "#132f43", "#4b6170", "#d4dfe4"
    fig = plt.figure(figsize=(12.8, 7.2), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 12.8), ylim=(0, 7.2))
    ax.axis("off")

    def label(x, y, value, size=11, color=fg, bold=False, ha="left"):
        ax.text(x, y, value, fontsize=size, color=color, weight="bold" if bold else "normal",
                ha=ha, va="center")

    label(.42, 6.79, "1,024 维 XOR 的最终选列结果" if zh else "Final Top-2 recovery on 1,024-feature XOR",
          20, bold=True)
    label(.42, 6.31, "每列对应一份新数据。所有方案共用原 MLP 和相同的 X 预训练权重。" if zh else
          "Each column uses one new data seed. All arms share the same MLP and X initialization per seed.",
          11, dim)
    label(.42, 5.78, "训练方案" if zh else "Training variant", 11, dim, True)
    start, dx = 3.03, 1.15
    for i, seed in enumerate(SEEDS):
        label(start+i*dx, 5.78, str(seed), 11, dim, True, "center")
    label(10.28, 5.78, "Recall@2", 11, dim, True, "center")
    label(11.81, 5.78, "两列全中" if zh else "Both found", 11, dim, True, "center")
    for j, (arm, title) in enumerate(zip(ARMS, names)):
        y = 5.2-.745*j-(.15 if j >= 2 else 0)
        label(.42, y, title, 11.5, fg, True)
        total = complete = 0
        for i, seed in enumerate(SEEDS):
            x = start+i*dx
            row = rows[seed, arm]
            h = int(row["hits"])
            total += h
            complete += int(h == 2)
            bg = ("#f1f5f7", "#ffdb9c", "#00766c")[h]
            ax.add_patch(FancyBboxPatch((x-.53, y-.33), 1.06, .66, linewidth=0,
                                       boxstyle="round,pad=0.002,rounding_size=0.045", facecolor=bg))
            a, b = sorted((int(row["rank0"]), int(row["rank1"])))
            label(x, y+.111, str(h), 14, "white" if h == 2 else fg, True, "center")
            label(x, y-.15, f"{a} / {b}", 9, "#edfffc" if h == 2 else dim, False, "center")
        label(10.28, y, f"{total/12:.1%}", 13, fg, True, "center")
        label(11.81, y, f"{complete} / 6", 12, dim, False, "center")
    for y in (4.01, .79):
        ax.plot([.42, 12.39], [y, y], color=rule, lw=1)
    label(.42, .43, "大数字为前两名中的真列数，小数字为两个真实特征的最终名次。下方四组均以 P2-C 为对照。" if zh else
          "Large numbers show hits and small numbers show both ranks. The last four rows are compared with P2-C.",
          10.5, dim)
    for ext in ("png", "pdf"):
        fig.savefig(folder/("recovery."+ext), dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=DOC)
    folder = parser.parse_args().dir
    verify(folder)
    render(folder)
