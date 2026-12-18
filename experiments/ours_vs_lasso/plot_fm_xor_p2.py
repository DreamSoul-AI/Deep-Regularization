"""Render verified terminal hits and ranks. Requires matplotlib."""
import argparse
import csv
from pathlib import Path

from .report_fm_xor_p2 import ARMS, DOC, SEEDS, verify


def render(folder):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    with (folder/"paired.csv").open(encoding="utf8", newline="") as f:
        data = {(int(r["seed"]), r["arm"]): r for r in csv.DictReader(f)}
    names = ("Fixed 50%", "P2 cosine", "8 groups", "Reversed", "Centered")
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fg, dim = "#142E45", "#486176"
    fig = plt.figure(figsize=(12, 6.2), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 12), ylim=(0, 6.2))
    ax.axis("off")

    def label(x, y, value, size=11, color=fg, bold=False, align="left"):
        ax.text(x, y, value, fontsize=size, color=color, weight="bold" if bold else "normal",
                ha=align, va="center")

    label(.39, 5.78, "XOR recovery at 1,024 features", 21, bold=True)
    label(.39, 5.36, "Same MLP across five warm-up schedules. Each column uses one independent data seed.",
          11, dim)
    label(.4, 4.85, "Y warm-up", 11, dim, True)
    start, stride = 2.62, 1.12
    for i, seed in enumerate(SEEDS):
        label(start+i*stride, 4.85, str(seed), 11, dim, True, "center")
    for x, head in [(9.73, "Recall@2"), (11.07, "Both found")]:
        label(x, 4.85, head, 11, dim, True, "center")
    for j, (arm, title) in enumerate(zip(ARMS, names)):
        yc = 4.29-.79*j
        label(.4, yc, title, 12, fg, True)
        total = complete = 0
        for i, seed in enumerate(SEEDS):
            xc = start+i*stride
            item = data[seed, arm]
            hits = int(item["hits"])
            total += hits
            complete += int(hits == 2)
            bg = ("#F0F4F7", "#F9D89C", "#087568")[hits]
            ax.add_patch(FancyBboxPatch((xc-.52, yc-.35), 1.04, .7, linewidth=0,
                                         boxstyle="round,pad=0.002,rounding_size=0.05", facecolor=bg))
            r0, r1 = sorted((int(item["rank0"]), int(item["rank1"])))
            label(xc, yc+.10, str(hits), 15, "white" if hits == 2 else fg, True, "center")
            label(xc, yc-.16, f"{r0} / {r1}", 9, "#E4FFF8" if hits == 2 else dim, False, "center")
        label(9.73, yc, f"{total/12:.1%}", 13, fg, True, "center")
        label(11.07, yc, f"{complete} / 6", 12, dim, False, "center")
    ax.plot([.4, 11.6], [.63, .63], color="#DBE3EA", lw=1)
    label(.4, .33, "Large numbers show true features in the final Top 2.   Small numbers show their ranks, best first.",
          10, dim)
    for ext in ["png", "pdf"]:
        fig.savefig(folder/("recovery."+ext), dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=DOC)
    folder = parser.parse_args().dir
    verify(folder)
    render(folder)
