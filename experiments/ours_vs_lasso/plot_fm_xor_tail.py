"""Plot the frozen dropout curves, paired co-visibility and terminal hits."""
import csv
from pathlib import Path

import numpy as np

from .report_fm_xor_tail import ARMS, DOC, SEEDS, verify


def render(folder):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager, pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    from matplotlib.ticker import PercentFormatter

    def read(name):
        with (folder/name).open(encoding="utf8", newline="") as f:
            return list(csv.DictReader(f))
    summary = read("summary.csv")
    rows = read("paired.csv")
    both = np.array([int(r["both"]) for r in read("visibility.csv")]).reshape(6,2)
    with np.load(folder/"visibility.npz", allow_pickle=False) as f:
        p = f["p"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Microsoft YaHei","Noto Sans CJK SC","Noto Sans SC",
                               "PingFang SC","SimHei") if f in available),None)
    def tr(zh,en):
        return zh if family else en
    fg,muted = "#112d42","#49647b"
    colors = ["#325ba8","#007568"]
    plt.rcParams.update({"font.family":family or "DejaVu Sans","pdf.fonttype":42,
                         "axes.edgecolor":"#d9e1e6","xtick.color":muted,"ytick.color":muted})
    fig = plt.figure(figsize=(12,6.65),facecolor="white")
    def label(x,y,s,size=11,c=fg,b=False,align="left"):
        fig.text(x,y,s,fontsize=size,color=c,weight="bold" if b else "normal",ha=align,va="center")
    label(.039,.933,tr("1,024 维 XOR   /   P2 预热最后 500 步","1,024-feature XOR   /   Final 500 steps of P2 warm-up"),20,b=True)
    label(.04,.86,tr("共享前 1,000 步，比较整列遮挡概率降至 25% 和 0% 的效果。两组均使用原 MLP 和线性渐增的 ADMM 正则。",
                      "Both arms share the first 1,000 steps, original MLP and linear ADMM ramp."),11,muted)
    label(.04,.768,tr("整列遮挡概率","Column dropout probability"),12,b=True)
    label(.534,.768,tr("两列共同可见的步数（最后 500 步）","Both signals visible in the last 500 steps"),12,b=True)
    left = fig.add_axes([.084,.455,.37,.25])
    right = fig.add_axes([.568,.455,.39,.25])
    for ax in [left,right]:
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(length=0,pad=6,labelsize=9)
        ax.grid(axis="y",color="#e2e9ee",zorder=0)
        ax.set_axisbelow(True)
    for j,c in enumerate(colors):
        left.plot(np.arange(1000,1501),p[j,999:],color=c,linewidth=2.6)
        left.text(1512,p[j,-1],["25%","0%"][j],va="center",color=c,weight="bold",fontsize=10)
        xx = np.arange(6)+.18*(j*2-1)
        right.bar(xx,both[:,j],width=.32,color=c)
        for x,y in zip(xx,both[:,j]):
            right.text(x,y+9,str(y),ha="center",fontsize=8,color=c)
    left.set(xlim=(1000,1500),ylim=(-.01,.405),xticks=np.arange(1000,1501,100),yticks=np.arange(5)/10)
    left.yaxis.set_major_formatter(PercentFormatter(1,0))
    right.set(xticks=np.arange(6),xticklabels=SEEDS,ylim=(0,500),yticks=[0,250,500])
    right.margins(x=.02)
    for i,text in enumerate([tr("预热终值","Final p"),*SEEDS,"Recall@2",tr("全中","Exact")]):
        label([.04,.22,.318,.416,.514,.612,.710,.829,.934][i],.341,str(text),10,muted,True,
              "left" if i==0 else "center")
    for j,arm in enumerate(ARMS):
        y=.259-j*.099
        label(.04,y,"P2   /   "+["25%","0%"][j],11,colors[j],True)
        for i,r in enumerate(rows[j::2]):
            x=.22+i*.098
            h=int(r["hits"])
            fig.add_artist(FancyBboxPatch((x-.045,y-.043),.09,.086,
                           boxstyle="round,pad=0,rounding_size=0.006",linewidth=0,
                           transform=fig.transFigure,facecolor=["#edf2f6","#fff0c4","#007568"][h],zorder=-1))
            label(x,y+.015,str(h),12,"white" if h==2 else fg,True,"center")
            a,b=sorted([int(r["rank0"]),int(r["rank1"])])
            label(x,y-.021,f"{a} / {b}",8,"white" if h==2 else muted,False,"center")
        label(.829,y,f"{float(summary[j]['recall']):.2%}",12,fg,True,"center")
        label(.934,y,f"{summary[j]['exact']} / 6",11,fg,True,"center")
    label(.04,.056,tr("大数字为前二命中列数，小数字为两个真实特征在 ADMM 第 6,000 步的名次。",
                     "Each cell shows hits in the top two and both signal ranks at ADMM step 6,000."),10,muted)
    for ext in ("png","pdf"):
        fig.savefig(folder/("recovery."+ext),dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    verify(DOC)
    render(Path(DOC))
