"""Per-signal additions and removals, only for independent comparisons."""
from pathlib import Path
import csv
import hashlib
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = Path("results/studies/fm_pair_update_20261213")
INK, DARK, MID = "#102D48","#293E51","#50687C"
GREEN, ORANGE = "#006957","#A43D15"
RULE = "#DBE5EA"
COLORS = {(True,True):("#DDE9F5","#305775","保留"),
          (False,True):("#BCECDD",GREEN,"新增"),
          (True,False):("#FFE0CD",ORANGE,"挤出"),
          (False,False):("#F2F4F6",MID,"未选")}


def load(name):
    p=OUT/name
    assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads((OUT/"verification.json").read_bytes())["files"][name]
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def label(ax,x,y,s,fg=INK,bold=False,size=10.4):
    ax.text(x,y,s,color=fg,weight="bold" if bold else "normal",ha="center",va="center",fontsize=size)


def panel(ax,rows,k):
    n=len(rows)
    ax.axis("off")
    ax.set_xlim(0,16)
    ax.set_ylim(n+.59,-.75)
    for x,name in zip([.88,2.72,4.36,5.92],["数据种子","原版命中","补选后命中","净变化"]):
        label(ax,x,0,name,MID)
    width=9.22/k
    for j in range(k):
        name = ["Ring","XOR","Sum"][j//2]+" "+str(1+j%2)
        label(ax,6.76+(j+.5)*width,0,name,MID)
    for j in range(2,k,2):
        ax.axvline(6.76+j*width,color=RULE,lw=.8)
    ax.axhline(.5,color=RULE,lw=.85)
    for i,(b,c) in enumerate(rows,1):
        orig,refined=[set(map(int,r["columns"].split())) for r in (b,c)]
        diff=int(c["gain"])
        label(ax,.88,i,b["seed"],DARK)
        label(ax,2.72,i,f"{b['hits']} / {k}",DARK)
        label(ax,4.36,i,f"{c['hits']} / {k}",INK,True)
        label(ax,5.92,i,f"{diff:+}" if diff else "0",GREEN if diff>0 else ORANGE if diff<0 else MID,True)
        for j in range(k):
            bg,fg,s=COLORS[(j in orig,j in refined)]
            ax.add_patch(Rectangle((6.76+j*width+.055,i-.425),width-.11,.85,color=bg,lw=0))
            label(ax,6.76+(j+.5)*width,i,s,fg,s in ("新增","挤出"),9.8)
    ax.axhline(n+.5,color=RULE,lw=.85)


def main():
    plt.rcParams.update({"font.family":["DejaVu Sans","Microsoft YaHei","SimHei"],"pdf.fonttype":42})
    summary={(r["group"],r["method"]):r for r in load("summary.csv")}
    rows={(r["seed"],r["method"]):r for r in load("paired.csv")}
    winner=json.loads((OUT/"selection.json").read_bytes())["candidate"]
    fig=plt.figure(figsize=(13.5,9.3),facecolor="white")
    def caption(x,y,s,fg=INK,bold=False,size=11):
        fig.text(x,1-y/9.3,s,color=fg,weight="bold" if bold else "normal",fontsize=size)
    caption(.04,.51,"残差成对补选能多找回哪些真特征？",INK,True,20)
    caption(.041,.87,"每行对应一份新生成的数据。两种方案从同一次 FM 训练出发，最终选择的列数相同。",MID)
    for g,title,y,ht in [("primary","主任务   Ring + XOR + Sum    /    512 维选 6 列",1.39,3.92),
                        ("transfer","迁移检查   Ring + XOR    /    2,048 维选 4 列",6.05,2.24)]:
        old,ref = summary[g,"fm"],summary[g,winner]
        delta=float(ref["gain_pp"])
        caption(.041,y,title,INK,True,13.3)
        caption(.571,y,f"Recall@{old['k']}    {float(old['pct']):.2f}%  →  {float(ref['pct']):.2f}%",INK,True,12.6)
        caption(.827,y,f"{delta:+.2f} 个百分点",GREEN if delta>0 else ORANGE if delta<0 else INK,True,11.7)
        pairs=[(rows[s,"fm"],rows[s,winner]) for s,m in rows if m=="fm" and rows[s,m]["group"]==g]
        panel(fig.add_axes([.035,1-(y+.16+ht)/9.3,.93,ht/9.3]),pairs,int(ref["k"]))
    caption(.041,8.84,"“新增”和“挤出”表示真特征在补选时进入或离开前 K 列。“未选”表示两种方案都漏掉该列。",MID,False,10.5)
    caption(.041,9.12,"列身份仅用于最终评估。两项任务共享 Ring 和 XOR 结构，结果不代表所有表格数据。",MID,False,10.5)
    fig.savefig(OUT/"recovery.png",dpi=145)
    fig.savefig(OUT/"recovery.pdf")
    plt.close(fig)
