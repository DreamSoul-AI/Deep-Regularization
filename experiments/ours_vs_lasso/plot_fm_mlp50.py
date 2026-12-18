"""Compare final Top-K hits only. Render from verified arrays without training."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from . import report_fm_mlp50 as report


def draw(tables,out):
    font=next((f for f in ("Microsoft YaHei","Noto Sans CJK SC","PingFang SC","SimHei")
               if f in font_manager.get_font_names()),None)
    if not font:
        raise RuntimeError("Chinese font required")
    plt.rcParams.update({"font.family":font,"pdf.fonttype":42,"axes.unicode_minus":False})
    navy,teal,steel,light="#153049","#046d65","#49606d","#e9f0f4"
    fig=plt.figure(figsize=(13.6,8.7),facecolor="white")
    ax=fig.add_axes([0,0,1,1],xlim=(0,136),ylim=(87,0))
    ax.axis("off")

    def tag(x,y,s,size=11,fg=navy,b=False,align="left"):
        ax.text(x,y,s,fontsize=size,color=fg,ha=align,va="center",
                fontweight="bold" if b else "normal")

    def rect(x,y,w,h,c):
        ax.add_patch(Rectangle((x,y),w,h,linewidth=0,facecolor=c))

    tag(4,4.6,"同一套普通 MLP，换实现、换列顺序和改训练设置各有什么影响？",18,navy,True)
    parity=tables["parity.csv"]
    n=sum(r["same_model"] for r in parity)
    s=max(r["max_abs_score_diff"] for r in parity)
    tag(4,9.3,f"对照了 6 份 XOR 数据，{n} 份的两套实现终点权重完全相同。6,144 个列分数的最大绝对差为 {s:.3g}。",11.8,teal,True)
    tag(4,14,"方案",11,steel,True)
    tag(51,14,"逐种子找回的真列数",11,steel,True,"center")
    tag(82,14,"合计",11,steel,True,"center")
    tag(101,14,"Recall@K",11,steel,True,"center")
    tag(125,14,"全部找齐",11,steel,True,"center")
    y=16.5
    groups={"raw":"XOR   ·   原列顺序","permuted":"XOR   ·   打乱列","mixed":"Ring + XOR   ·   打乱列"}
    arms={"upstream":"茂哥的训练函数","main":"本地主方法","cpu":"仅 X 临时头改在 CPU 初始化","soft":"仅增加中位数平滑变换"}
    for g in groups:
        k=4 if g=="mixed" else 2
        rect(3,y,130,4,light)
        tag(4,y+2,groups[g],11,navy,True)
        for j,seed in enumerate(report.seeds(g)):
            tag(31+8.15*j,y+2,str(seed),10,steel,False,"center")
        tag(82,y+2,f"K = {k}",10.5,navy,True,"center")
        tag(92,y+2,"512 维 · 另一批数据" if g=="mixed" else "1,024 维 · 同一批数据",10.3,steel)
        y+=4.3
        for row in (r for r in tables["summary.csv"] if r["group"]==g):
            tag(4,y+2.05,arms[row["arm"]],10.4,navy,row["arm"]=="main")
            for j,h in enumerate(map(int,row["by_seed"].split())):
                color={0:"#eff3f5",.25:"#c7e8e5",.5:"#86d0c5",.75:"#31867c",1:"#09635d"}[h/k]
                x=31+8.15*j
                rect(x-3.82,y+.22,7.65,3.65,color)
                tag(x,y+2.05,str(h),11.5,"white" if h/k>.5 else navy,True,"center")
            tag(82,y+2.05,f'{row["hits"]}/{row["available"]}',11,navy,True,"center")
            rect(91.3,y+1.36,13.2,1.38,"#dfe7eb")
            rect(91.3,y+1.36,13.2*row["recall"],1.38,teal)
            tag(114,y+2.05,f'{row["recall"]:.1%}',11,teal,True,"right")
            tag(125,y+2.05,f'{row["exact"]}/6',11,navy,True,"center")
            y+=4.1
        y+=1.6
    assert y<76
    rect(4,76.4,128,.1,"#cfdae2")
    tag(4,79.6,"每格是一次训练终点的命中列数，越深表示找回的比例越高。前两组共用 6 个种子，不能当成 12 份独立数据。",10.4,steel)
    tag(4,83.2,"两项改动均单独与本地主方法比较。各组骨干、FM、门控、ADMM 和选列规则相同。没有使用真值选步。",10.4,steel)
    fig.savefig(out/"recovery.png",dpi=140)
    fig.savefig(out/"recovery.pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,default=report.DOC)
    args=parser.parse_args()
    draw(report.verify(args.directory),args.directory)
