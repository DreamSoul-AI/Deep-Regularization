"""Render the two paired top-K hit matrices after verifying the portable tables."""
import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

from . import report_fm_mlp50_steps as report


def plot(folder, font):
    data = report.verify(folder)
    rows = data["paired.csv"]
    by_case = {(r["task"], r["seed"], r["init"], r["arm"]): r["hits"] for r in rows}
    order = list(report.ARMS)
    labels = ["基准", "缩短 X", "延长 X", "缩短 Y", "延长 Y", "缩短 ADMM", "延长 ADMM",
              "X 转给 ADMM", "ADMM 转给 X", "Y 转给 ADMM", "ADMM 转给 Y"]
    ink, dim, muted = "#122E42", "#435B6B", "#687F8D"
    navy, teal = "#145575", "#007363"
    colors = [["#EDF2F6", "#A5D0E2", navy], ["#EDF2F6", "#DCEDEB", "#ABDAD1", "#469888", teal]]
    family = FontProperties(fname=str(font)) if font else FontProperties(family="sans-serif")
    fig, ax = plt.subplots(figsize=(15, 8.9))
    fig.subplots_adjust(left=0, top=1, bottom=0, right=1)
    ax.set(xlim=(0, 1500), ylim=(890, 0))
    ax.axis("off")

    def text(x, y, s, size=12, c=ink, align="left", numeric=False, bold=False):
        kw = (dict(family="DejaVu Sans", weight="bold" if bold else "normal")
              if numeric else dict(fontproperties=family))
        ax.text(x, y, s, color=c, fontsize=size, ha=align, va="center", **kw)

    def rect(x, y, w, h, color):
        ax.add_patch(Rectangle((x, y), w, h, color=color, linewidth=0))

    rect(38, 34, 6, 64, teal)
    text(62, 48, "固定 mlp_50 后，调整训练步数能多找回几列？", 22)
    text(62, 88, "每格显示一次训练命中的真特征数。相同任务下，同一列使用相同数据和模型初始化。", 12, dim)
    for left, title, color, first, possible in [
        (399, "XOR   /   1,024 维   ·   Top-2", navy, 1, 24),
        (938, "Ring + XOR   /   512 维   ·   Top-4", teal, 11, 48)]:
        text(left, 144, title, 15, color)
        rect(left, 164, 515, 2, color)
        for j in range(2):
            x0 = left+j*224
            text(x0+107, 190, f"初始化 {j}", 11, dim, "center")
            for i in range(6):
                text(x0+17+i*36, 217, f"{i+first:02d}", 10, muted, "center", True)
        text(left+480, 196, "命中", 11, dim, "center")
        text(left+480, 217, f"/ {possible}", 10, muted, "center", True)
    text(43, 208, "配置", 12, dim)
    text(254, 208, "X  /  Y  /  ADMM 步数", 12, dim, "center")
    for row, arm in enumerate(order):
        y = 256 + row*44 + (12 if row else 0) + (46 if row >= 7 else 0)
        if row == 0:
            rect(32, y-21, 1436, 42, "#F1F5F8")
        if row == 7:
            rect(40, y-58, 1417, 1, "#CCD9E1")
            text(43, y-39, "总步数固定为 10,500，重新分配两个阶段的步数", 11, dim)
        text(43, y, labels[row], 11, ink)
        text(255, y, " / ".join(map(str, report.ARMS[arm])), 11, dim, "center", True)
        for t, (task, ids) in enumerate(report.TASKS.items()):
            left = [399, 938][t]
            total = 0
            for j in range(2):
                for i, seed in enumerate(ids):
                    hits = by_case[task, seed, j, arm]
                    total += hits
                    x = left+j*224+i*36
                    rect(x, y-18, 33, 36, colors[t][hits])
                    text(x+16.5, y, hits, 11, "white" if hits >= 2+t else (ink if hits else muted),
                         "center", True, hits == 2+t*2)
            text(left+480, y, total, 13, [navy, teal][t], "center", True, True)
    rect(40, 795, 1417, 1, "#CCD9E1")
    text(43, 824, "数据种子按末两位标注。左侧为 121701–121706，右侧为 121711–121716。每个任务有 6 份独立数据。", 11, dim)
    text(43, 854, "深蓝代表两列找齐，深绿代表四列找齐。每份数据重复两种初始化，合计 12 次选列。", 11, dim)
    mpl.rcParams["pdf.fonttype"] = 42
    fig.savefig(folder/"recovery.png", dpi=160)
    fig.savefig(folder/"recovery.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, help="Path to a font with Chinese glyphs")
    args = parser.parse_args()
    plot(report.DOC, args.font)
