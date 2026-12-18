"""Read-only validation of frozen scores and generation order, plus derived local reports."""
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

OUT=Path("results/studies/fm_transfer_20261213")
HASH="575b0cd0ce9e469da9b193b13cff66856e176ced2eb2d98f073aa5d7e1fb96e0"
LABELS={"original":"原版","p2":"P2","p2_p0":"P2 + P0"}
GROUPS={"six":"Ring + XOR + Sum","four":"Ring + XOR","two":"XOR"}
CONTRASTS=[("p2","original"),("p2_p0","p2"),("p2_p0","original")]


def read(name):
    return json.loads((OUT/name).read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(**data):
    h=hashlib.sha256()
    for k,a in sorted(data.items()):
        h.update(repr((k,a.shape,a.dtype.str)).encode("ascii"))
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def reconstruct(seed,d,k,target):
    rng=np.random.RandomState(seed)
    x=rng.uniform(0,1,(1000,d))
    if k==2:
        y=(x[:,0]-.5)*(.5-x[:,1])>=0
    else:
        radius=np.hypot(x[:,0]-.5,x[:,1]-.5)
        ring=abs(radius-.35)<=(.0479 if k==6 else .0704)
        xor=(x[:,2]-.5)*(.5-x[:,3])>=(.0598 if k==6 else .0337)
        y=ring | xor
        if k==6:
            y |= (x[:,4]+x[:,5]+rng.normal(0,.2,len(x))>=1.4074)
    rng.rand(*x.shape)
    p=rng.permutation(d)
    idx=np.random.default_rng(15).permutation(np.arange(167,1000))[128:]
    a=(2*x[idx][:,p]-1).astype(np.float32)
    b=np.where(y[idx,None],1.,-1.).astype(np.float32)
    assert target==dict(train=digest(x=a,y=b,idx=idx),perm=digest(p=p))
    return p


def check_inputs():
    assert sha(OUT/"design.json")==HASH==(OUT/"run.lock").read_text()
    cfg=read("design.json")
    assert cfg["arms"]==list(LABELS) and list(cfg["specs"])==list(GROUPS)
    assert all(sha(Path(n))==v for n,v in cfg["files"].items())
    assert cfg["steps"]==[1500,1500,6000] and cfg["scale"]==.6
    perms={}
    for group,spec in cfg["specs"].items():
        assert GROUPS[group].lower().replace(" ","")==spec["task"]
        for s in spec["seeds"]:
            assert s not in perms
            perms[s]=reconstruct(s,spec["d"],spec["k"],cfg["inputs"][str(s)])
    assert len(perms)==18
    return cfg,perms


def check_group(group,spec,perms,status):
    d,k=spec["d"],spec["k"]
    for name in (group+".json",group+"_ranks.json"):
        assert sha(OUT/name)==status["files"][name]
    actual=read(group+".json")
    ranks=read(group+"_ranks.json")
    assert len(actual)==len(ranks)==18
    rows=[]
    truth_sets={a:[] for a in LABELS}
    for seed in spec["seeds"]:
        p=perms[seed]
        for arm in LABELS:
            tag=f"{seed}/{arm}"
            path=OUT/(tag+".npz")
            assert sha(path)==status["files"][tag+".npz"]
            with np.load(path) as f:
                gate,norm=f["gate"],f["norm"]
            assert gate.shape==norm.shape==(d,) and (norm>0).all()
            scores=abs(gate)*norm
            assert np.isfinite(scores).all()
            order=sorted(range(d),key=lambda j:-float(scores[j]))
            assert scores[order[k-1]]>scores[order[k]] and order[:k]==ranks[tag]
            cols=p[order[:k]].tolist()
            found={c for c in cols if c<k}
            truth_sets[arm].append(found)
            h=len(found)
            ring=len(found & {0,1}) if k>=4 else ""
            xor=len(found & ({2,3} if k>=4 else {0,1}))
            add=len(found & {4,5}) if k==6 else ""
            rows.append(dict(group=group,seed=seed,arm=arm,k=k,hits=h,recall=h/k,exact=int(h==k),
                             ring=ring,xor=xor,sum_pair=add,columns=" ".join(map(str,cols))))
    assert rows==actual
    return rows,truth_sets


def compare(sets,a,b,k):
    diff=[len(u)-len(v) for u,v in zip(sets[a],sets[b])]
    win=sum(d>0 for d in diff)
    loss=sum(d<0 for d in diff)
    n=win+loss
    p=min(1.,2*sum(math.comb(n,j) for j in range(min(win,loss)+1))/2**n)
    gained=sum(len(u-v) for u,v in zip(sets[a],sets[b]))
    lost=sum(len(v-u) for u,v in zip(sets[a],sets[b]))
    assert gained-lost==sum(diff)
    return dict(arm=a,against=b,net=sum(diff),change_pp=100*sum(diff)/(k*len(diff)),
                wins=win,ties=len(diff)-n,losses=loss,new_hits=gained,dropped=lost,sign_p=p,holm="")


def holm(ps):
    order=sorted(range(len(ps)),key=ps.__getitem__)
    result=[0.]*len(ps)
    upper=0.
    for pos,i in enumerate(order):
        upper=max(upper,min(1.,(len(ps)-pos)*ps[i]))
        result[i]=upper
    return result


def summarize(rows,sets):
    k=rows[0]["k"]
    table={}
    for a in LABELS:
        data=[r for r in rows if r["arm"]==a]
        hits=[r["hits"] for r in data]
        table[a]=dict(hits=sum(hits),total=len(hits)*k,recall=sum(hits)/(len(hits)*k),
                      each=hits,full=hits.count(k),
                      parts=[sum(r[key] for r in data) if data[0][key]!="" else None
                             for key in ("ring","xor","sum_pair")])
    return table,[compare(sets,a,b,k) for a,b in CONTRASTS]


def verify(group=None):
    cfg,perms=check_inputs()
    status=read("status.json")
    assert status["design"]==HASH
    if group:
        rows,sets=check_group(group,cfg["specs"][group],perms,status)
        print(group,summarize(rows,sets))
        return
    assert status["done"] and status["count"]==54 and status["seconds"]<cfg["seconds"]
    assert len(list(OUT.rglob("*.npz")))==54 and set(status["shared"])==set(map(str,perms))
    assert all(sha(OUT/n)==v for n,v in status["files"].items())
    totals,allrows,records,main={},[],[],[]
    for task,spec in cfg["specs"].items():
        rows,sets=check_group(task,spec,perms,status)
        table,contrasts=summarize(rows,sets)
        totals[task]=table
        allrows.extend(rows)
        current=[dict(group=task,**r) for r in contrasts]
        records.extend(current)
        main.extend(current[:2])
    with (OUT/"paired.csv").open(encoding="utf-8",newline="") as f:
        assert list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in allrows]
    for r,pval in zip(main,holm([r["sign_p"] for r in main])):
        r["holm"]=pval
    with (OUT/"contrasts.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    macro={a:sum(t[a]["recall"] for t in totals.values())/3 for a in LABELS}
    consistency={}
    for a,b in CONTRASTS[:2]:
        gains=[r["net"] for r in main if r["arm"]==a and r["against"]==b]
        consistency[a+"-vs-"+b]=min(gains)>=0 and sum(x>0 for x in gains)>=2
    payload=dict(checked=54,source=sha(Path(__file__)),status=sha(OUT/"status.json"),
                 contrasts=sha(OUT/"contrasts.csv"),table=totals,macro=macro,consistent=consistency,
                 comparisons=records)
    (OUT/"verification.json").write_text(json.dumps(payload,indent=2)+"\n",encoding="utf-8")
    print("All 54 endpoints verified.",macro,consistency)
    print([(r["group"],r["arm"],r["against"],r["net"],r["sign_p"],r["holm"]) for r in records])
    return cfg,totals


def plot(cfg,totals):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    plt.rcParams.update({"font.family":["DejaVu Sans","Microsoft YaHei"],"pdf.fonttype":42})
    fig=plt.figure(figsize=(11.2,6.9),facecolor="white")
    ax=fig.add_axes([0,0,1,1],xlim=(0,16),ylim=(0,12))
    ax.axis("off")
    ink,sub="#143349","#4E6374"
    positive,negative="#016454","#9D391C"
    def txt(x,y,t,c=ink,size=10,weight="normal",align="center"):
        ax.text(x,y,t,ha=align,va="center",color=c,fontsize=size,fontweight=weight)
    def line(y):
        ax.plot([.5,15.5],[y,y],color="#CBD8E1",lw=.85)
    txt(.5,11.34,"三种训练配方在新数据上的真特征恢复率",ink,16,"bold","left")
    txt(.5,10.76,"每个任务 6 组新数据，同列使用同一组输入。格内数字为终点 Top-K 找回的真特征数。",sub,10,"normal","left")
    xs=[4.97+i*1.045 for i in range(6)]
    for x,h in [(.52,"任务"),(2.91,"配方")]:
        txt(x,10.02,h,sub,10,"bold","left")
    for i,x in enumerate(xs):
        txt(x,10.02,f"第 {i+1} 组",sub,9)
    for x,h in [(11.41,"总命中"),(12.98,"Recall@K"),(14.71,"全部找齐")]:
        txt(x,10.02,h,sub,9.8,"bold")
    for i,(g,t) in enumerate(totals.items()):
        y0=9.57-i*2.72
        spec=cfg["specs"][g]
        line(y0)
        title=GROUPS[g] if i else "Ring + XOR\n+ Sum"
        txt(.52,y0-1.04,title,ink,10.4,"bold","left")
        txt(.52,y0-1.92,f'{spec["d"]:,} 维选 {spec["k"]} 列',sub,9,"normal","left")
        for j,(a,row) in enumerate(t.items()):
            y=y0-.565-.792*j
            txt(2.91,y,LABELS[a],ink,10,"bold" if j==0 else "normal","left")
            for x,h,h0 in zip(xs,row["each"],t["original"]["each"]):
                fill,c=("#DCE7F1",ink) if j==0 else (("#CAF0E3",positive) if h>h0 else
                             ("#F9DDCD",negative) if h<h0 else ("#F0F3F7",sub))
                ax.add_patch(FancyBboxPatch((x-.46,y-.31),.92,.62,
                             boxstyle="round,pad=.002,rounding_size=.058",fc=fill,ec="none"))
                txt(x,y,str(h),c,11,"bold")
            txt(11.41,y,f'{row["hits"]}/{row["total"]}',ink,10.5)
            txt(12.98,y,f'{row["recall"]:.1%}',ink,11,"bold")
            txt(14.71,y,f'{row["full"]}/6',ink,10.5)
    line(1.41)
    for x,c,t in [(.53,positive,"绿色  多找回"),(2.89,negative,"橙色  少找回"),(5.22,sub,"灰色  命中数相同")]:
        txt(x,.78,t,c,9.8,"normal","left")
    txt(15.47,.78,"颜色均与相同任务、相同组的原版比较",sub,9.8,"normal","right")
    fig.savefig(OUT/"transfer.png",dpi=155)
    fig.savefig(OUT/"transfer.pdf")
    plt.close(fig)


if __name__=="__main__":
    if sys.argv[1:]==["inputs"]:
        print("Matched data and permutations",len(check_inputs()[1]))
        assert np.allclose(holm([.5,.01,.035]),[.5,.03,.07])
        identical=[{0,1}]*6
        gains=compare(dict(a=identical,b=[{0}]*6),"a","b",2)
        assert gains["sign_p"]==.03125 and gains["new_hits"]==6 and gains["wins"]==6
        exchanged=compare(dict(a=identical,b=[{1,2}]*6),"a","b",4)
        assert exchanged["new_hits"]==exchanged["dropped"]==6 and exchanged["sign_p"]==1
    elif len(sys.argv)==2 and sys.argv[1] in GROUPS:
        verify(sys.argv[1])
    elif len(sys.argv)==1:
        plot(*verify())
    else:
        raise SystemExit("Use inputs, six, four, two, or no argument for full verification")
