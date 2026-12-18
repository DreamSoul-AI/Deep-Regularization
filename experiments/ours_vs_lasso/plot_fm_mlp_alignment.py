"""Plot the verified terminal recoveries. No training or checkpoint selection."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle

from . import report_fm_mlp_alignment as report


def plot(rows,out):
    font=next((f for f in ("Microsoft YaHei","Noto Sans CJK SC","PingFang SC","SimHei")
               if f in font_manager.get_font_names()),None)
    if font is None:
        raise RuntimeError("Install a CJK font to render the Chinese labels")
    plt.rcParams.update({"font.family":font,"pdf.fonttype":42,"axes.unicode_minus":False})
    ink,teal,grey,line="#122d42","#006e68","#475f70","#d7e2e6"
    fig=plt.figure(figsize=(13,10.4),facecolor="white")
    ax=fig.add_axes([0,0,1,1],xlim=(0,130),ylim=(104,0))
    ax.axis("off")

    def label(x,y,s,size=11,color=ink,weight="normal",align="left"):
        ax.text(x,y,s,fontsize=size,color=color,fontweight=weight,ha=align,va="center")

    def rect(x,y,w,h,c):
        ax.add_patch(Rectangle((x,y),w,h,color=c,lw=0))

    label(4,4,"固定 MLP 后，各组在最终 Top-K 中找回了多少真特征？",19,ink,"bold")
    label(4,8.3,"每格为一次训练找回的真列数。颜色越深，命中比例越高。完整恢复要求该次找齐全部 K 列。",11,grey)
    label(4,13,"训练设置",11,grey,"bold")
    label(50,13,"逐折或逐种子命中数",11,grey,"bold","center")
    label(81.5,13,"合计",11,grey,"bold","center")
    label(98,13,"Recall@K",11,grey,"bold","center")
    label(121,13,"完整恢复",11,grey,"bold","center")
    names={"local":"原训练配方","constant":"改为固定 X 学习率","cpu":"再用 CPU 初始化临时头",
           "reset":"再重置 ADMM 采样","dense":"无稀疏约束","fixed":"固定强度 ADMM",
           "linear":"线性渐增 ADMM","p2":"P2","p0":"P2 + P0（60%）"}
    titles={"match":"1    对齐配方 · XOR 1,024 维","admm":"2    共享预热 · XOR 1,024 维",
            "six":"3a  Ring + XOR + Sum 512 维","four":"3b  Ring + XOR 512 维","two":"3c  XOR 1,024 维"}
    y=15.2
    for group in report.ARMS:
        k=report.K[group]
        rect(3,y,124,3.9,"#eaf1f4")
        label(4,y+1.95,titles[group],10.5,ink,"bold")
        for j,(_,_,seed,f) in enumerate(c for c in report.cases() if c[1]==group):
            name=f"{seed} / 折 {f}" if group=="match" else str(seed)
            label(30.5+j*7.9,y+1.95,name,9.2,grey,"normal","center")
        label(81.5,y+1.95,f"K = {k}",10,grey,"bold","center")
        label(91,y+1.95,"3 个种子 × 2 折" if group=="match" else "6 个新种子，各取第 0 折",10,grey)
        y+=4.15
        for item in [r for r in rows if r["group"]==group]:
            label(4,y+1.85,names[item["arm"]],10.5)
            for j,n in enumerate(map(int,item["by_case"].split())):
                x=30.5+j*7.9
                bg=plt.cm.BuGn(.075+.805*n/k)
                rect(x-3.7,y+.22,7.4,3.24,bg)
                label(x,y+1.85,str(n),11,"white" if n/k>=2/3 else ink,"bold","center")
            label(81.5,y+1.85,f'{item["hits"]}/{item["available"]}',11,ink,"bold","center")
            rect(90,y+1.23,13,1.2,line)
            rect(90,y+1.23,13*item["recall"],1.2,teal)
            label(112,y+1.85,f'{item["recall"]:.1%}',10.5,teal,"bold","right")
            label(121,y+1.85,f'{item["exact"]}/6',11,ink,"bold","center")
            y+=3.72
        y+=1.45
    assert y<94
    rect(3.9,93,122,.1,line)
    label(4,95.7,"第 1 组各行依次叠加改动。第 2 组每份数据共用一份 Y 预热权重及优化器状态。第 3 组在全部阶段替换两个空间基。",10.1,grey)
    label(4,99.2,"只比较同一小组内的设置。第 1、2 组用 512 列再追加 512 列噪声，第 3c 组直接生成 1,024 列。",10.1,grey)
    fig.savefig(out/"recovery.png",dpi=150)
    fig.savefig(out/"recovery.pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--directory",type=Path,default=report.DOC)
    folder=ap.parse_args().directory
    plot(report.verify(folder)["summary.csv"],folder)
