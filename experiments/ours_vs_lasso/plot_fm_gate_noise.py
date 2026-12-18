"""Matched warm-up perturbations. Every cell refers to true-column recovery."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, StrMethodFormatter


OUT = Path("results/studies/fm_gate_noise_20261212")
INK = "#122D48"
MUTED = "#526777"
LINE = "#D7E1E6"
GREEN = "#08665F"
RUST = "#9E411A"
ITEMS = {
    "drop": ("原版 dropout", INK, "-"),
    "end": ("提前关闭", "#D27822", "--"),
    "none": ("无扰动", "#8C4B87", "--"),
    "mult": ("乘性高斯", "#008577", "-"),
    "add": ("加性高斯", "#C03952", "-."),
    "pos": ("正值乘数", "#3474B9", ":"),
    "forest": ("随机森林", MUTED, "--"),
}


def table(ax, rows, seeds):
    ax.set_xlim(0, 15.5)
    ax.set_ylim(len(rows)+.3, -1)
    ax.axis("off")
    info = [("平均召回",9.18), ("差值",10.65), ("Ring",12), ("XOR",13.3), ("Sum",14.6)]
    for name, x in [("方法",.15)]+[(s,2.95+i) for i,s in enumerate(seeds)]+info:
        ax.text(x,-.39,name,color=MUTED,fontsize=10,ha="left" if x<.2 else "center",va="center")
    ax.axhline(0,color=LINE,lw=.8)
    base = rows[0]
    assert base["arm"] == "drop"
    old = list(map(int,base["by_seed"].split()))
    for j, row in enumerate(rows):
        arm=row["arm"]
        title,color,_ = ITEMS[arm]
        y=j+.5
        ax.text(.15,y,title,ha="left",va="center",fontsize=11,color=color,weight="bold")
        if arm == "forest":
            ax.axhline(j,color=LINE,lw=.85)
        for i,n in enumerate(map(int,row["by_seed"].split())):
            diff=n-old[i]
            bg,fg=("#EAF0F4",INK)
            if diff!=0:
                bg,fg=("#D9F1EB",GREEN) if diff>0 else ("#FCE8D9",RUST)
            if arm=="forest":
                bg,fg=("#F1F4F6",MUTED)
            ax.add_patch(plt.Rectangle((2.48+i,j+.07),.94,.86,lw=0,color=bg))
            ax.text(2.95+i,y,str(n),ha="center",va="center",weight="bold",fontsize=11,color=fg)
        mean=float(row["recall_pct"])
        delta=mean-float(base["recall_pct"])
        ax.text(9.18,y,f"{mean:.2f}%",fontsize=11,color=INK,weight="bold",va="center",ha="center")
        dcolor = INK if delta==0 else (GREEN if delta>0 else RUST)
        ax.text(10.65,y,"—" if j==0 else f"{delta:+.2f}",color=dcolor,fontsize=10.5,
                va="center",ha="center",weight="bold")
        for x,key in zip((12,13.3,14.6),("ring","xor","sum_pair")):
            ax.text(x,y,f"{row[key]}/12",ha="center",va="center",fontsize=10.5,color=INK)
    ax.axhline(len(rows),color=LINE,lw=.8)


def curve(ax, rows):
    ax.spines[:].set_visible(False)
    ax.set(xlim=(450,9100),ylim=(0,100),yticks=[0,25,50,75,100],
           xticks=[500,1500,3000,4500,6000,7500,9000])
    ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.tick_params(length=0,labelsize=9,colors=MUTED,pad=5)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color=LINE,lw=.7)
    ax.axvline(3000,color="#8A9BAA",lw=1,ls="--")
    ax.axvspan(2000,3000,color="#FEF3D9",alpha=.58,lw=0)
    for arm,(name,color,style) in ITEMS.items():
        if arm=="forest":
            continue
        s=[r for r in rows if r["arm"]==arm]
        assert len(s)==18
        ax.plot([int(x["step"]) for x in s],[float(x["recall_pct"]) for x in s],
                ls=style,lw=2.1 if arm=="drop" else 1.6,color=color,
                marker="o" if arm in ("drop","mult") else None,markersize=3.6,clip_on=False)


def main():
    with (OUT/"means.csv").open(encoding="utf-8") as f:
        data=list(csv.DictReader(f))
    dev=[r for r in data if r["stage"]=="dev"]
    valid=[r for r in data if r["stage"]=="confirm"]
    plt.rcParams.update({"font.family":["DejaVu Sans","Microsoft YaHei","SimHei"],"pdf.fonttype":42})
    height=11 if valid else 8.6
    fig=plt.figure(figsize=(14.4,height),facecolor="white")

    def label(x,down,title,size=11,color=INK,bold=False):
        fig.text(x,1-down/height,title,fontsize=size,color=color,weight="bold" if bold else "normal")

    def area(x,y,w,h):
        return fig.add_axes([x,1-(y+h)/height,w,h/height])

    label(.043,.52,"监督预热时，怎样扰动门控更有利于找回真特征？",20,INK,True)
    label(.044,.90,"Ring + XOR + Sum   /   512 维选 6 列   /   第 9,000 步   /   每个种子独立生成数据，所有方法共享拟合行。",11,MUTED)
    label(.044,1.35,"探索组  ·  每个实例命中的真特征数",13,INK,True)
    label(.43,1.35,"绿色高于原版，橙色低于原版。差值单位为百分点，右侧三列按生成规则拆分。",9.5,MUTED)
    table(area(.036,1.43,.93,3.15),[r for r in dev if int(r["step"])==9000],range(121281,121287))
    label(.044,5.0,"探索组  ·  每 500 次监督更新的平均 Recall@6",13,INK,True)
    curve(area(.084,5.33,.62,2.40),dev)
    legend=[Line2D([],[],label=title,color=color,lw=2.5,ls=style)
            for a,(title,color,style) in ITEMS.items() if a!="forest"]
    fig.legend(handles=legend,loc="center left",bbox_to_anchor=(.749,1-6.47/height),frameon=False,
               fontsize=11,labelspacing=.78,labelcolor=INK)
    label(.044,8.30,"浅黄色区间为提前关闭组恢复全列输入的 1,000 步。第 3,000 步后，所有神经网络组均关闭门控扰动并启用 ADMM。",10,MUTED)
    if valid:
        label(.044,8.88,"独立确认  ·  只比较事先选定的一个候选与原版，随机森林作为参照",13,INK,True)
        table(area(.036,8.97,.93,1.72),[r for r in valid if int(r["step"])==9000],range(121291,121297))
    fig.savefig(OUT/"recovery.png",dpi=145)
    fig.savefig(OUT/"recovery.pdf")
    plt.close(fig)


if __name__=="__main__":
    main()
