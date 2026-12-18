"""Plot verified top-six retrieval only. Run locally from the repository root."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


OUT = Path("results/studies/fm_warmup_20261212")
BASE = "1500_3000_Y"
DARK, TEXT, MID = "#112D49","#1F3A50","#4B6374"
LIGHT, RULE, TEAL, RUST = "#F1F5F8","#D3DEE5","#016B61","#9D4117"


def read():
    verification = json.loads((OUT/"verification.json").read_bytes())
    for name in ("means.csv","selection.json"):
        assert hashlib.sha256((OUT/name).read_bytes()).hexdigest()==verification["hashes"][name]
    with (OUT/"means.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    candidate = json.loads((OUT/"selection.json").read_bytes())["candidate"]
    return ({r["arm"]:r for r in rows if r["stage"]=="dev"},
            {r["arm"]:r for r in rows if r["stage"]=="fresh"},candidate)


def stage_names(row):
    d = row["dropout"]
    return "全关" if d=="off" else " + ".join(d)


def num(x):
    return f"{int(x):,}"


def values(r):
    return [int(x) for x in r["by_seed"].split()]


def colors(diff):
    return ("#D8F0E9",TEAL) if diff>0 else (("#FCE6D9",RUST) if diff<0 else (LIGHT,TEXT))


def add_label(ax,x,y,s,size=10,color=TEXT,bold=False,align="center"):
    ax.text(x,y,s,va="center",ha=align,fontsize=size,color=color,
            fontweight="bold" if bold else "normal")


def heat(ax,x,y,n,delta,width=.72):
    bg,fg = colors(delta)
    ax.add_patch(Rectangle((x-width/2,y-.396),width,.792,lw=0,facecolor=bg))
    add_label(ax,x,y,str(n),11,fg,True)


def table(ax,dev,order,mode,candidate):
    ax.axis("off")
    ax.set(xlim=(0,10),ylim=(11.75,-.65))
    seeds=[4.93,5.78,6.63]
    if mode=="budget":
        cols=[.51,1.64,3.35]
        head=["X 步数","Y 步数","dropout"]
    else:
        cols=[.69,2.03,3.38]
        head=["X 阶段","Y 阶段","S 阶段"]
    for x,s in zip(cols+seeds+[7.98,9.37],head+["①","②","③","召回率","差值"]):
        add_label(ax,x,0,s,10,MID)
    ax.axhline(.54,color=RULE,lw=.9)
    for i,a in enumerate(order,1):
        r = dev[a]
        original = a==BASE
        chosen = a==candidate and not original
        if original or chosen:
            ax.add_patch(Rectangle((.02,i-.438),9.96,.876,color="#E7F0FB" if original else "#E3F4F0",lw=0))
            ax.add_patch(Rectangle((.02,i-.438),.05,.876,color=DARK if original else TEAL,lw=0))
        if mode=="budget":
            labels = [num(r["X"]),num(r["Y"]),stage_names(r)]
        else:
            labels = ["开" if k in r["dropout"] else "关" for k in "XYS"]
        for x,s in zip(cols,labels):
            fg = MID if s=="关" else (TEAL if chosen else TEXT)
            add_label(ax,x,i,s,10.3,fg,original or chosen or s=="开")
        for x,t,b in zip(seeds,values(r),values(dev[BASE])):
            heat(ax,x,i,t,t-b)
        delta = float(r["delta_pp"])
        add_label(ax,7.98,i,f"{float(r['pct']):.2f}%",10.5,DARK,True)
        add_label(ax,9.37,i,"—" if original else f"{delta:+.2f}",9.8,colors(delta)[1],True)
        if (mode=="budget" and i in (2,4,7,10,11)) or (mode=="drop" and i in (4,8)):
            ax.axhline(i+.5,color=RULE,lw=.75)


def confirmation(ax,results,candidate):
    ax.axis("off")
    ax.set(xlim=(0,20),ylim=(2.66,-.64))
    xs=[.21,3.0,4.67,6.61,8.98,10.58,12.18,13.78,16.11,18.73]
    heads=["方案","X 步数","Y 步数","dropout","121311","121312","121313","121314","合计命中","召回率"]
    for j,(x,item) in enumerate(zip(xs,heads)):
        add_label(ax,x,0,item,10,MID,align="left" if j==0 else "center")
    ax.axhline(.5,color=RULE,lw=.9)
    for y,a in enumerate((BASE,candidate),1):
        r = results[a]
        fg = DARK if a==BASE else TEAL
        add_label(ax,xs[0],y,"原版" if a==BASE else "开发组入选",11,fg,True,"left")
        for x,item in zip(xs[1:4],[num(r["X"]),num(r["Y"]),stage_names(r)]):
            add_label(ax,x,y,item,11,fg,True)
        for x,t,b in zip(xs[4:8],values(r),values(results[BASE])):
            heat(ax,x,y,t,t-b,1.46)
        add_label(ax,xs[8],y,r["hits"]+" / "+r["max_hits"],11,fg,True)
        add_label(ax,xs[9],y,f"{float(r['pct']):.2f}%",12,fg,True)
    ax.axhline(2.52,color=RULE,lw=.8)

def main():
    dev,fresh,candidate = read()
    plt.rcParams.update({"font.family":["DejaVu Sans","Microsoft YaHei","SimHei"],"pdf.fonttype":42})
    budget = ["0_0_off","1500_0_off","0_3000_Y","1500_1500_Y",
              "0_4500_Y",BASE,"3000_1500_Y","0_4500_off","1500_3000_off",
              "3000_1500_off","1500_4500_Y"]
    placements = ["1500_3000_"+d for d in ("off","X","Y","XY","S","XS","YS","XYS")]
    assert set(budget+placements)==set(dev)
    height = 10.35 if fresh else 8.04
    fig = plt.figure(figsize=(14.6,height),facecolor="white")

    def text(x,top,s,size=11,color=TEXT,bold=False):
        fig.text(x,1-top/height,s,fontsize=size,color=color,fontweight="bold" if bold else "normal")

    def area(x,top,width,h):
        return fig.add_axes([x,1-(top+h)/height,width,h/height])

    text(.042,.55,"Warm-up 步数与 dropout 放置对特征恢复的影响",20,DARK,True)
    text(.043,.94,"Ring + XOR + Sum    /    从 512 列中选 6 列    /    所有方案在稀疏训练 6,000 步后读出",11,MID)
    top=1.37
    if fresh:
        text(.043,top,"独立验证    只比较原版和开发阶段选出的一个方案",13,DARK,True)
        confirmation(area(.039,top+.15,.922,1.64),fresh,candidate)
        top+=2.23
    text(.043,top,"开发组 A    调整 X 和 Y 的步数",13,DARK,True)
    text(.525,top,"开发组 B    固定 X 1,500 步、Y 3,000 步",13,DARK,True)
    table(area(.039,top+.20,.445,5.40),dev,budget,"budget",candidate)
    table(area(.52,top+.20,.445,5.40),dev,placements,"drop",candidate)
    text(.53,top+4.53,"怎样读表",11,DARK,True)
    text(.53,top+4.84,"X 为输入重建，Y 为标签学习，S 为稀疏训练。",10,MID)
    text(.53,top+5.12,"色块内为命中列数。绿色高于原版，橙色低于原版。",10,MID)
    text(.53,top+5.40,"差值为相对原版的召回率变化，单位为百分点。",10,MID)
    text(.043,top+5.92,"① ② ③ 分别为数据种子 121281、121282、121283。两表共享原版与全关两组，共 17 个方案。",10.2,MID)
    note = "蓝底为原版，浅绿底为开发组入选方案。开发组按合计命中数筛选，同分优先缩短预热，再优先减少开启 dropout 的阶段数。"
    if not fresh:
        note = "蓝底为原版。开发组按合计命中数筛选，同分优先缩短预热，再优先减少开启 dropout 的阶段数。原版入选，未触发独立验证。"
    text(.043,top+6.25,note,10.2,MID)
    fig.savefig(OUT/"warmup.png",dpi=136)
    fig.savefig(OUT/"warmup.pdf")
    plt.close(fig)


if __name__=="__main__":
    main()
