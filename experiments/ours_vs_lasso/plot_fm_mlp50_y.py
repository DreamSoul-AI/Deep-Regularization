"""Plot all warm-up outcomes, keeping the development and check sets separate."""
import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

from . import report_fm_mlp50_y as report

NAMES = {"base": "基准", "half": "先半数，再全部", "split": "两半轮换，再全部",
         "low_t": "首段时间 t 减半", "lr_low": "学习率 0.0005", "lr_high": "学习率 0.002",
         "b128": "批量 128", "b512": "批量 512", "p35": "列遮挡 35%", "p65": "列遮挡 65%"}


def plot(folder, font):
    data = report.verify(folder)
    selected = report.decide(data["paired.csv"])["selected"]
    counts = {(v["arm"], v["seed"], v["init"]): v["hits"] for v in data["paired.csv"]}
    ink, dim, rule = "#102F41", "#465F6C", "#CDDBE1"
    blues, greens = ["#EEF3F5", "#99C8E2", "#16567F"], ["#EEF3F5", "#DBF1EC", "#AADAD1", "#37877A", "#005E55"]
    font = FontProperties(fname=str(font)) if font else FontProperties(family="sans-serif")
    height = 996 if len(selected) == 3 else 910
    fig, ax = plt.subplots(figsize=(14, height/100))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 1400), ylim=(height, 0))
    ax.axis("off")

    def label(x, y, text, size=11, color=ink, center=False, number=False):
        kw = dict(family="DejaVu Sans", weight="bold") if number else dict(fontproperties=font)
        ax.text(x, y, text, color=color, fontsize=size, ha="center" if center else "left", va="center", **kw)

    def rect(x, y, w, h, color):
        ax.add_patch(Rectangle((x, y), w, h, color=color, lw=0))

    def cells(x, y, gap, values, palette):
        for i, count in enumerate(values):
            rect(x+i*gap, y-16, gap-4, 32, palette[count])
            c = "white" if count >= len(palette)-2 and count > 1 else ink
            label(x+i*gap+(gap-4)/2, y, str(count), 11, c, True, True)

    rect(38, 30, 6, 64, greens[-1])
    label(60, 45, "mlp_50 的 Y 预热实验", 23)
    label(60, 84, "X 预训练 1,500 步，Y 预热 3,000 步，ADMM 6,000 步。每格显示一次选列命中的真特征数。", 12, dim)
    label(40, 136, "开发集    /    1,024 维 XOR，初始化 0", 15, blues[-1])
    rect(40, 156, 1320, 1, rule)
    label(45, 178, "预热配置", 11, dim)
    for i in range(6):
        label(325+102*i, 178, str(121801+i), 10, dim, True)
    label(976, 178, "命中", 11, dim, True)
    label(1120, 178, "找齐次数", 11, dim, True)
    label(1285, 178, "独立复核", 11, dim, True)
    for j, arm in enumerate(report.ARMS):
        y = 215+j*37
        values = [counts[arm, s, 0] for s in range(121801, 121807)]
        label(45, y, NAMES[arm], 12)
        cells(276, y, 102, values, blues)
        label(976, y, f"{sum(values)} / 12", 11, blues[-1], True, True)
        label(1120, y, f"{values.count(2)} / 6", 11, ink, True)
        if arm in selected:
            label(1285, y, "保留对照" if arm == "base" else ("预先指定" if arm == "half" else "开发入选"),
                  11, greens[-1], True)
    label(40, 611, "独立复核    /    新数据，两种初始化", 15, greens[-1])
    rect(40, 632, 1320, 1, rule)
    label(45, 665, "预热配置", 11, dim)
    label(252, 665, "初始化", 11, dim, True)
    for left, name, first, palette in [(326, "XOR   ·   Top-2", 11, blues), (860, "Ring + XOR   ·   Top-4", 21, greens)]:
        label(left+190, 652, name, 12, palette[-1], True)
        for i in range(6):
            label(left+29+62*i, 679, str(first+i), 10, dim, True)
        label(left+437, 679, "命中", 11, dim, True)
        for j, arm in enumerate(selected):
            for init in (0, 1):
                y = 711+86*j+37*init
                if first == 11:
                    label(45, y, NAMES[arm], 11)
                    label(252, y, str(init), 11, dim, True)
                values = [counts[arm, s, init] for s in range(121800+first, 121806+first)]
                cells(left, y, 62, values, palette)
                label(left+437, y, f"{sum(values)} / {6*(len(palette)-1)}", 11, palette[-1], True, True)
    rect(40, height-38, 1320, 1, rule)
    label(43, height-18, "复核数据种子按末两位标注。左侧 121811–121816，右侧 121821–121826。每个任务只有 6 份独立数据。", 10, dim)
    mpl.rcParams["pdf.fonttype"] = 42
    fig.savefig(folder/"recovery.png", dpi=142)
    fig.savefig(folder/"recovery.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, help="Path to a Chinese font")
    args = parser.parse_args()
    plot(report.DOC, args.font)
