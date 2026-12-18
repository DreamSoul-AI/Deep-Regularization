"""Terminal recovery by data seed, with each row's actual proximal penalty trace."""
import argparse
import csv
from pathlib import Path

from .report_fm_xor_schedules import ARMS, DOC, SEEDS, verify


def render(folder):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager, pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    with (folder/"paired.csv").open(encoding="utf8", newline="") as f:
        rows = {(int(r["seed"]), r["arm"]):r for r in csv.DictReader(f)}
    with (folder/"coefficients.csv").open(encoding="utf8", newline="") as f:
        grid = [r for r in csv.DictReader(f) if int(r["step"]) <= 1600]
    available = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC",
                                 "PingFang SC", "SimHei") if f in available), None)
    zh = family is not None
    names = (["固定", "线性渐增", "延迟收缩", "余弦渐增"] if zh else
             ["Fixed", "Linear", "Delayed", "Cosine"])
    plt.rcParams.update({"font.family":family or "DejaVu Sans", "pdf.fonttype":42})
    fg, dim = "#122d42", "#445c70"
    fig = plt.figure(figsize=(13.1, 8.6), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 13.1), ylim=(0, 8.6))
    ax.axis("off")

    def label(x, y, value, size=11, color=fg, bold=False, ha="left"):
        ax.text(x, y, value, fontsize=size, color=color, weight="bold" if bold else "normal",
                ha=ha, va="center")

    label(.36, 8.16, "1,024 维 XOR 的特征恢复" if zh else "Top-2 recovery on 1,024-feature XOR",
          19.5, bold=True)
    label(.37, 7.73, "同一份数据上，每种预热的四组对照共享模型权重和 AdamW 状态。" if zh else
          "Within each seed and warm-up, all four schedules start from identical weights and AdamW state.",
          10.8, dim)
    label(.36, 7.24, "预热" if zh else "Start", 10, dim, True)
    label(1.4, 7.24, "正则强度" if zh else "Penalty", 10, dim, True)
    start, dx = 4.02, 1.085
    for i, seed in enumerate(SEEDS):
        label(start+i*dx, 7.24, str(seed), 10, dim, True, "center")
    label(10.87, 7.24, "Recall@2", 10, dim, True, "center")
    label(12.25, 7.24, "两列全中" if zh else "Both", 10, dim, True, "center")
    for j, arm in enumerate(ARMS):
        y = 6.75-.717*j-(.175 if j >= 4 else 0)
        schedule = arm.split("_")[1]
        ink = "#28569a" if j < 4 else "#00685e"
        if j in (0,4):
            label(.36, y, "P2" if j == 0 else "P2-C", 12, ink, True)
        label(2.24, y, names[j%4], 10.8, fg)
        xs = [1.4+.68*int(r["step"])/1600 for r in grid]
        ys = [y-.175+.35*float(r[schedule])/float(r["fixed"]) for r in grid]
        ax.plot([1.4, 1.4, 2.08], [y+.18, y-.175, y-.175], color="#ced9df", lw=.8)
        ax.step(xs, ys, where="post", color=ink, lw=1.7)
        total = complete = 0
        for i, seed in enumerate(SEEDS):
            x = start+i*dx
            item = rows[seed, arm]
            hits = int(item["hits"])
            total += hits
            complete += int(hits == 2)
            bg = ("#f0f4f7", "#fedb95", "#027669")[hits]
            ax.add_patch(FancyBboxPatch((x-.506, y-.317), 1.012, .634, linewidth=0,
                                       boxstyle="round,pad=0.001,rounding_size=0.045", facecolor=bg))
            a, b = sorted((int(item["rank0"]), int(item["rank1"])))
            label(x, y+.11, str(hits), 13.3, "white" if hits == 2 else fg, True, "center")
            label(x, y-.15, f"{a} / {b}", 8.6, "#e8fff9" if hits == 2 else dim, False, "center")
        label(10.87, y, f"{total/12:.1%}", 12, fg, True, "center")
        label(12.25, y, f"{complete} / 6", 11, dim, False, "center")
    for y in (4.153, 1.04):
        ax.plot([.36, 12.76], [y, y], color="#d4dfe5", lw=1)
    label(.36, .71, "大数字是最终前两名中真实特征的数量，小数字是两个真实特征的最终名次。" if zh else
          "Large numbers show hits in the final Top 2. Small numbers show both true feature ranks.",
          10.2, dim)
    label(.36, .36, "左侧折线为 ADMM 前 1,600 步实际使用的正则强度，之后各组都保持完整强度。" if zh else
          "Mini charts show the actual first 1,600 ADMM steps. All arms then use the full penalty.",
          10.2, dim)
    for ext in ("png", "pdf"):
        fig.savefig(folder/("recovery."+ext), dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=DOC)
    folder = parser.parse_args().dir
    verify(folder)
    render(folder)
