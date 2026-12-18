"""Illustrate per-instance stopping and true-column recovery from verified results."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from experiments.ours_vs_lasso.report_fm_early_stop import OUT, read, table, sha

DARK, MID, LINE = "#142F49","#4B6477","#D6E2EB"
TEAL, RED = "#016E64","#9E4520"
METHODS = ["fixed","early","minimum","sparse_early"]
HEADS = ["固定终点","在线早停","全程选点","稀疏期早停"]


def label(ax,x,y,s,c=DARK,bold=False,align="center",size=10):
    ax.text(x,y,s,va="center",ha=align,color=c,fontsize=size,weight="bold" if bold else "normal")


def main():
    audit = read("verification.json")
    assert audit["all_checks_passed"] and audit["summary_sha"]==sha(OUT/"summary.csv")
    assert sha(OUT/"paired.csv")==read("status.json")["files"]["paired.csv"]
    rows={(int(r["seed"]),r["method"]):r for r in table("paired.csv")}
    summary={r["method"]:r for r in table("summary.csv")}
    plt.rcParams.update({"font.family":["DejaVu Sans","Microsoft YaHei","SimHei"],"pdf.fonttype":42})
    f=plt.figure(figsize=(14.3,8.65),facecolor="white")
    def title(x,y,s,sz=11,col=DARK,bold=False):
        f.text(x,y,s,fontsize=sz,weight="bold" if bold else "normal",color=col)
    title(.046,.94,"验证损失选出的停止点，能找回更多真特征吗？",19,DARK,True)
    title(.047,.897,"Ring + XOR + Sum    /    512 维选 6 列    /    每份数据的四种规则共享同一条训练轨迹",11,MID)
    title(.047,.834,"在线早停的恢复步与停止步",13,DARK,True)
    title(.593,.834,"最终命中数    每份数据最多 6 列",13,DARK,True)
    ax=f.add_axes([.11,.446,.423,.315])
    ax.set_xlim(0,7650)
    ax.set_ylim(7.55,-.55)
    ax.axvspan(0,1500,color="#FFF4D8",lw=0)
    ax.axvline(1500,color="#B98E30",ls="--",lw=1)
    ax.axvline(7500,color=MID,lw=1,ls="--")
    ax.set_xticks([0,1500,3000,4500,6000,7500],["0","1,500","3,000","4,500","6,000","7,500"])
    ax.set_yticks(range(8),read("design.json")["seeds"])
    ax.tick_params(length=0,pad=9,colors=MID,labelsize=10)
    ax.spines[:].set_visible(False)
    h=f.add_axes([.579,.446,.376,.315])
    h.axis("off")
    h.set(xlim=(0,4),ylim=(7.55,-.55))
    for j,s in enumerate(HEADS):
        label(h,j+.5,-1.07,s,MID,size=10.6)
    for i,seed in enumerate(read("design.json")["seeds"]):
        p=rows[seed,"early"]
        restore,stop=int(p["restore"]),int(p["stop"])
        ax.hlines(i,0,7500,color=LINE,lw=1,zorder=1)
        ax.hlines(i,restore,stop,color=TEAL,lw=2.4,zorder=2)
        ax.scatter(restore,i,s=48,color=TEAL,zorder=3)
        ax.scatter(stop,i,marker="|",s=170,color=DARK,lw=2,zorder=4)
        if stop < 6500:
            label(ax,max(1500,stop)+155,i,f"{restore:,} → {stop:,}",MID,align="left",size=9.3)
        else:
            label(ax,restore-130,i,f"{restore:,} → {stop:,}",MID,align="right",size=9.3)
        for j,k in enumerate(METHODS):
            n=int(rows[seed,k]["hits"])
            diff=n-int(rows[seed,"fixed"]["hits"])
            bg,c=("#DCF3EC",TEAL) if diff>0 else (("#FCE7DB",RED) if diff<0 else ("#EEF3F7",DARK))
            h.add_patch(Rectangle((j+.025,i-.435),.95,.87,fc=bg,lw=0))
            label(h,j+.5,i,str(n),c,True,size=11)
    handles=[Line2D([],[],marker="o",color=TEAL,ls="",label="恢复模型"),
             Line2D([],[],marker="|",color=DARK,ls="",markersize=12,label="停止计算"),
             Rectangle((0,0),1,1,fc="#FFF4D8",label="Y 预热")]
    ax.legend(handles=handles,frameon=False,loc="lower left",bbox_to_anchor=(-.01,1.007),ncol=3,
              fontsize=9.7,labelcolor=MID,borderaxespad=0)
    title(.585,.405,"橙色表示比固定终点少找回真列，灰色表示持平。",10,MID)
    b=f.add_axes([.046,.11,.903,.238])
    b.axis("off")
    b.set(xlim=(0,11),ylim=(4.72,-.54))
    xx=[.1,2.67,4.47,6.1,7.7,9.17,10.42]
    for j,name in enumerate(["规则","停止步中位数","恢复步中位数","命中总数","Recall@6","胜 / 平 / 负","测试 MSE"]):
        label(b,xx[j],0,name,MID,align="left" if not j else "center")
    b.axhline(.54,color=LINE,lw=1)
    for i,(k,name) in enumerate(zip(METHODS,HEADS),1):
        r=summary[k]
        if k=="early":
            b.axhspan(i-.455,i+.455,color="#E8F6F3",lw=0)
        counts=" / ".join([r[x] for x in ("wins","ties","losses")]) if k!="fixed" else "—"
        data=[name,f"{float(r['stop_median']):,.0f}",f"{float(r['restore_median']):,.0f}",
              r["hits"]+" / 48",f"{float(r['pct']):.2f}%",counts,f"{float(r['test_mse']):.4f}"]
        for j,s in enumerate(data):
            label(b,xx[j],i,s,TEAL if k=="early" else DARK,k=="early" or j==4,"left" if not j else "center",10.7)
    b.axhline(4.55,color=LINE,lw=1)
    title(.047,.071,"步数从 Y 开始计，另有 1,500 步 X 预训练。每 250 步检查一次，连续 4 次未改善就停止，恢复此前验证损失最低的模型。",10,MID)
    title(.047,.034,"测试 MSE 为全输入的标签端点均方误差，越低越好。胜平负只比较真特征命中数。",10,MID)
    f.savefig(OUT/"stopping.png",dpi=136)
    f.savefig(OUT/"stopping.pdf")
    plt.close(f)
