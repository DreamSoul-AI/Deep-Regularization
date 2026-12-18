"""Post-run audit only. Reconstruct the training inputs and re-count fixed terminal rankings."""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

if __name__=="__main__":
    sys.path.insert(0,str(Path.cwd()))
    from experiments.ours_vs_lasso import fm_warmup_local as offline_guard

import numpy as np

OUT=Path("results/studies/fm_priority_20261213")
KEY="49a61713e58213ae64165a371caa5bfc2fdbe224971c64c4eb391b05c2e97c46"
LABELS={"fm":"原版 · 固定 50%", "late":"P2 · 后半段降至 0", "budget":"P2 · 75% 降至 25%",
        "adaptive":"P1 · 可学习 RBF", "weak":"P0 · 60% 幅度", "soft":"参照 · 100% 幅度"}
ARMS=list(LABELS)


def read(name):
    return json.loads((OUT/name).read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(**values):
    h=hashlib.sha256()
    for key,x in sorted(values.items()):
        h.update(repr((key,x.shape,x.dtype.str)).encode("ascii"))
        h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()


def rebuild(s,expected):
    rng=np.random.RandomState(s)
    x=rng.uniform(0,1,(1000,512))
    ring=np.abs(np.sqrt((x[:,0]-.5)**2+(x[:,1]-.5)**2)-.35)<=.0479
    xor=(x[:,2]-.5)*(.5-x[:,3])>=.0598
    add=x[:,4]+x[:,5]+rng.normal(0,.2,1000)>=1.4074
    rng.uniform(0,1,x.shape)
    p=rng.permutation(512)
    idx=np.random.default_rng(15).permutation(np.arange(167,1000))[128:]
    y=np.where((ring | xor | add)[idx,None],1.,-1.).astype(np.float32)
    xx=(2*x[idx][:,p]-1).astype(np.float32)
    assert expected==dict(train=digest(x=xx,y=y,idx=idx),perm=digest(p=p))
    return p


def compare(values,baseline):
    diff=[a-b for a,b in zip(values,baseline)]
    w=sum(d>0 for d in diff)
    l=sum(d<0 for d in diff)
    n=w+l
    p=min(1,2*sum(math.comb(n,i) for i in range(min(w,l)+1))/2**n)
    return dict(hits=sum(values),gain=sum(diff),wtl=[w,len(values)-n,l],
                qualifies=sum(diff)>=2 and w>l),p


def verify():
    cfg=read("design.json")
    status=read("status.json")
    assert sha(OUT/"design.json")==KEY==status["design"]==(OUT/"run.lock").read_text()
    assert status["done"] and status["count"]==36 and status["seconds"]<cfg["seconds"]
    assert set(status["shared"])==set(map(str,cfg["seeds"]))
    assert all(sha(Path(f))==v for f,v in cfg["files"].items())
    assert all(sha(OUT/f)==v for f,v in status["files"].items())
    assert len(list(OUT.rglob("*.npz")))==36
    assert cfg["seeds"]==list(range(121381,121387)) and sum(cfg["stages"],[])==ARMS
    ranks=read("ranks.json")
    summary=read("summary.json")
    with (OUT/"paired.csv").open(encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    bykey={f'{r["seed"]}/{r["arm"]}':r for r in rows}
    assert len(bykey)==len(rows)==len(ranks)==36
    hits={a:[] for a in ARMS}
    pieces={a:np.zeros(3,dtype=int) for a in ARMS}
    changes={}
    for s in cfg["seeds"]:
        p=rebuild(s,cfg["inputs"][str(s)])
        for a in ARMS:
            key=f"{s}/{a}"
            with np.load(OUT/(key+".npz")) as z:
                g,norm=z["gate"],z["norm"]
                assert g.shape==norm.shape==(512,) and np.isfinite(g).all() and (norm>0).all()
                scores=abs(g)*norm
                assert np.isfinite(scores).all()
                if a=="adaptive":
                    x,y=z["x_params"],z["y_params"]
                    init=np.array([[-2.5,-1.5,-.65,0,.65,1.5,2.5],[.65]*7])
                    assert (x[1]>0).all() and (y[1]>0).all() and x.shape==y.shape==(2,7)
                    assert np.isfinite([x,y]).all() and not np.allclose(x,init) and not np.allclose(x,y)
                    changes[str(s)]=dict(x=x.tolist(),y=y.tolist())
            order=sorted(range(512),key=lambda j:-float(scores[j]))
            assert order[:6]==ranks[key] and scores[order[5]]>scores[order[6]]
            selected=p[order[:6]].tolist()
            row=bykey[key]
            assert row["columns"]==" ".join(map(str,selected))
            parts=[len(set(selected)&{i,i+1}) for i in (0,2,4)]
            assert parts==[int(row[k]) for k in ("ring","xor","sum_pair")]
            h=sum(parts)
            assert int(row["hits"])==h and float(row["recall"])==h/6 and int(row["full"])==(h==6)
            hits[a].append(h)
            pieces[a]+=parts
    assert hits==summary["per_seed"]
    table={}
    for a in ARMS:
        vs,sign_p=compare(hits[a],hits["fm"])
        assert vs==summary["summary"][a]
        table[a]=dict(vs,parts=pieces[a].tolist(),full=hits[a].count(6),each=hits[a],sign_p=sign_p)
    direct,p=compare(hits["weak"],hits["soft"])
    assert direct==summary["weak_over_soft"]
    eligible=[a for a in ("late","budget") if table[a]["qualifies"]]
    if eligible:
        choice=max(eligible,key=lambda a:sum(hits[a]))
    elif table["adaptive"]["qualifies"]:
        choice="adaptive"
    elif table["weak"]["qualifies"] and direct["qualifies"]:
        choice="weak"
    elif table["soft"]["qualifies"]:
        choice="soft"
    else:
        choice="fm"
    assert choice==summary["choice"]
    result=dict(design=KEY,status=sha(OUT/"status.json"),audit=sha(Path(__file__)),rows=len(rows),
                table=table,weak_over_soft=dict(direct,sign_p=p),choice=choice,adaptive=changes)
    (OUT/"verification.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(dict(table=table,direct=direct,choice=choice)))
    return table,cfg["seeds"]


def plot(table,seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    plt.rcParams.update({"font.family":["DejaVu Sans","Microsoft YaHei"],"pdf.fonttype":42})
    fig=plt.figure(figsize=(10.8,5.1),facecolor="white")
    ax=fig.add_axes([0,0,1,1],xlim=(0,15),ylim=(0,9))
    ax.axis("off")
    ink,muted="#163046","#4D6176"
    better,worse="#086357","#A04021"
    def label(x,y,s,c=ink,size=11,weight="normal",ha="center"):
        ax.text(x,y,s,color=c,fontsize=size,fontweight=weight,ha=ha,va="center")
    def rule(y):
        ax.plot([.48,14.58],[y]*2,color="#CED8E4",lw=.85)
    label(.5,8.24,"FM 选列结果    /    六组独立数据的配对比较",ink,16,"bold","left")
    label(.5,7.63,"Ring + XOR + Sum     ·     512 列选 6 列     ·     每格为该组找回的真实特征数",muted,10,"normal","left")
    xs=[3.93+j*1.19 for j in range(len(seeds))]
    label(.51,6.87,"方案",muted,10,"bold","left")
    for x,s in zip(xs,seeds):
        label(x,6.87,str(s),muted,9)
    for x,s in [(10.79,"总命中"),(12.19,"Recall@6"),(13.83,"胜 / 平 / 负")]:
        label(x,6.87,s,muted,10,"bold")
    rule(6.49)
    for i,a in enumerate(ARMS):
        row=table[a]
        y=6.02-.856*i
        label(.5,y,LABELS[a],ink,10.2,"bold" if not i else "normal","left")
        for j,(x,h) in enumerate(zip(xs,row["each"])):
            d=h-table["fm"]["each"][j]
            fill,c=("#DBE7F2",ink) if not i else (
                ("#C6F0E4",better) if d>0 else ("#FDE0D1",worse) if d<0 else ("#EFF3F7",muted))
            ax.add_patch(FancyBboxPatch((x-.52,y-.32),1.04,.64,boxstyle="round,pad=.003,rounding_size=.07",fc=fill,ec="none"))
            label(x,y,str(h),c,11.5,"bold")
        label(10.79,y,f'{row["hits"]}/36',ink,10.5)
        label(12.19,y,f'{row["hits"]/36:.1%}',ink,11,"bold")
        label(13.83,y," / ".join(map(str,row["wtl"])) if i else "—",ink,10.3)
    rule(1.18)
    for x,c,t in [(.52,better,"绿色  多找回"),(2.85,worse,"橙色  少找回"),(5.15,muted,"灰色  命中数相同")]:
        label(x,.62,t,c,9.5,"normal","left")
    label(14.49,.62,"颜色及胜平负均与同列原版比较",muted,9.5,"normal","right")
    fig.savefig(OUT/"paired.png",dpi=170)
    fig.savefig(OUT/"paired.pdf")
    plt.close(fig)


if __name__=="__main__":
    plot(*verify())
