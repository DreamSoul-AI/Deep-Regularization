"""Verify the eight-arm XOR experiment from gates and effective column norms.

Usage: python -m experiments.ours_vs_lasso.report_xor_adaln [--run DIR] [--write DIR]
Read-only unless --write is given. Reading the saved results only needs NumPy.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs/ours-vs-lasso/xor-adaln/run"
FACTORS = {"backbone":("mlp","adaln"), "warmup":("1500","3000"), "dropout":("fixed","cosine")}
ARMS = [f"{a}_{n}_{p}" for a in FACTORS["backbone"]
        for n in FACTORS["warmup"] for p in FACTORS["dropout"]]


def read(path):
    return json.loads(path.read_bytes())


def digest(**args):
    h = hashlib.sha256()
    for k,v in sorted(args.items()):
        h.update(repr((k,v.shape,v.dtype.str)).encode("ascii"))
        h.update(np.ascontiguousarray(v).tobytes())
    return h.hexdigest()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def permutation(seed, cfg):
    rng = np.random.RandomState(seed)
    x = rng.uniform(0,1,(1000,1024))
    plus = ((x[:, 0]-.5)*(x[:, 1]-.5) <= 0)
    rng.uniform(0,1,x.shape)
    order = rng.permutation(x.shape[1])
    rows = np.random.default_rng(15).permutation(np.arange(167,1000))[128:]
    train_x = (x[rows][:,order]*2-1).astype(np.float32)
    train_y = (2*plus[rows,None]-1).astype(np.float32)
    assert cfg["samples"][str(seed)] == dict(train=digest(x=train_x,y=train_y,idx=rows),
                                              perm=digest(p=order))
    return order


def verify_seed(path, seed, cfg, status):
    perm = permutation(seed, cfg)
    for ext in (".npz",".json"):
        f = path/f"{seed}{ext}"
        assert sha(f) == status["files"][f.name]
    recorded = read(path/f"{seed}.json")
    assert list(recorded) == ARMS
    rows = []
    with np.load(path/f"{seed}.npz", allow_pickle=False) as z:
        assert len(z.files)==16
        for arm in ARMS:
            gate, norm = z[arm+"_gate"], z[arm+"_norm"]
            assert gate.shape == norm.shape == (1024,) and (norm > 0).all()
            score = abs(gate)*norm
            assert np.isfinite(score).all()
            rank = sorted(range(1024), key=lambda j:-float(score[j]))
            assert score[rank[1]] > score[rank[2]] and rank[:2] == recorded[arm]
            ids = [int(perm[j]) for j in rank]
            hits = len(set(ids[:2]) & {0,1})
            b,n,m = arm.split("_")
            rows.append(dict(seed=seed, backbone=b, warmup=int(n), dropout=m,
                             hits=hits, recall=hits/2, exact=int(hits==2),
                             first=ids[0], second=ids[1],
                             rank_signal_0=ids.index(0)+1, rank_signal_1=ids.index(1)+1))
    return rows


def verify(path):
    cfg = read(path/"design.json")
    status = read(path/"status.json")
    assert status["design"] == sha(path/"design.json") == (path/"run.lock").read_text()
    assert status["done"] and status["count"]==48 and status["seconds"]<cfg["seconds"]
    assert cfg["seeds"]==list(range(121451,121457)) and cfg["arms"]==ARMS
    assert cfg["d"]==1024 and cfg["k"]==2 and cfg["x"]==1500 and cfg["sparse"]==6000
    assert set(status["shared"])=={f"{s}/{b}" for s in cfg["seeds"] for b in ("mlp","adaln")}
    assert len(status["files"])==12
    for name, expected in cfg["files"].items():
        src = (ROOT/name).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(src).hexdigest()==expected, name
    rows = [r for seed in cfg["seeds"] for r in verify_seed(path,seed,cfg,status)]
    assert len(rows)==48
    return cfg,rows


def summarize(rows):
    summaries = []
    for arm in ARMS:
        b,n,p = arm.split("_")
        group = [r for r in rows if (r["backbone"],r["warmup"],r["dropout"])==(b,int(n),p)]
        hits = [r["hits"] for r in group]
        assert len(hits)==6
        summaries.append(dict(arm=arm,hits=sum(hits),total=12,recall=sum(hits)/12,
                              exact=hits.count(2),one=hits.count(1),zero=hits.count(0),
                              per_seed=" ".join(map(str,hits))))
    return summaries


def contrasts(rows):
    effects = []
    seeds = sorted({r["seed"] for r in rows})
    for factor,(left,right) in FACTORS.items():
        totals = []
        for value in (left,right):
            curve = []
            for s in seeds:
                block = [r["hits"] for r in rows if str(r[factor])==value and r["seed"]==s]
                assert len(block)==4
                curve.append(sum(block))
            totals.append(curve)
        diffs = [b-a for a,b in zip(*totals)]
        w = sum(d>0 for d in diffs)
        l = sum(d<0 for d in diffs)
        p = min(1.,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))
        effects.append(dict(factor=factor,reference=left,variant=right,
                            reference_hits=sum(totals[0]),variant_hits=sum(totals[1]),
                            delta_pp=sum(diffs)*100/48,wins=w,ties=6-w-l,losses=l,
                            seed_deltas_pp=" ".join(f"{100*d/8:g}" for d in diffs),p=p))
    running = 0.
    for j,entry in enumerate(sorted(effects,key=lambda r:r["p"])):
        running = max(running,min(1.,(len(effects)-j)*entry["p"]))
        entry["holm"] = running
    return effects


def csv_write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot(path, seeds, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42})
    fig = plt.figure(figsize=(11.7,6.25), facecolor="white")
    ax = fig.add_axes((0,0,1,1),xlim=(0,17),ylim=(0,11))
    ax.axis("off")
    ink, sub = "#132E45", "#496072"
    def txt(x,y,t,c=ink,size=10,weight="normal",ha="center"):
        ax.text(x,y,t,color=c,fontsize=size,fontweight=weight,ha=ha,va="center")
    def line(y):
        ax.plot([.5,16.5],[y,y],lw=.9,color="#C8D6E0")
    def tile(x,y,value):
        colors = [("#EFF3F6","#526A7B"),("#FFDFAB","#834809"),("#03766E","white")]
        fill,c = colors[value]
        ax.add_patch(FancyBboxPatch((x-.48,y-.297),.96,.594,boxstyle="round,pad=.002,rounding_size=.066",
                                    fc=fill,ec="none"))
        txt(x,y,str(value),c,11.5,"bold")
    txt(.5,10.26,"XOR feature recovery across six paired datasets",ink,16,"bold","left")
    txt(.52,9.62,"1,024 features    /    705 training rows    /    2 selected features    /    fixed final step",sub,10.2,"normal","left")
    xs = [6.47+1.115*j for j in range(6)]
    for x,h in [(.52,"Backbone"),(2.26,"Y steps"),(3.75,"Column dropout")]:
        txt(x,8.92,h,sub,9.4,"bold","left")
    for x,seed in zip(xs,seeds):
        txt(x,8.92,str(seed),sub,9.1)
    for x,h in [(13.39,"Hits"),(14.73,"Recall@2"),(16.0,"Exact")]:
        txt(x,8.92,h,sub,9.4,"bold")
    line(8.53)
    line(4.98)
    line(1.43)
    for j,r in enumerate(summary):
        b,n,m = r["arm"].split("_")
        y = 8.01-.835*(j%4)-3.55*(j//4)
        if j%4==0:
            txt(.52,y,"MLP" if b=="mlp" else "AdaLN",ink,11,"bold","left")
        txt(2.26,y,f"{int(n):,}",ink,10.6,"normal","left")
        txt(3.75,y,"50% fixed" if m=="fixed" else "75% → 25%",ink,10.3,"normal","left")
        for x,v in zip(xs,r["per_seed"].split()):
            tile(x,y,int(v))
        txt(13.39,y,str(r["hits"])+"/12")
        txt(14.73,y,f'{r["recall"]:.1%}',ink,10.9,"bold")
        txt(16.0,y,str(r["exact"])+"/6")
    txt(.52,.76,"Each cell counts the true features found. Exact counts datasets where both were recovered.",sub,10,"normal","left")
    fig.savefig(path/"recovery.png", dpi=160)
    fig.savefig(path/"recovery.pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=DATA)
    parser.add_argument("--write",type=Path)
    args = parser.parse_args()
    cfg,rows = verify(args.run)
    table, effects = summarize(rows), contrasts(rows)
    print("Checked all 48 endpoints")
    for r in table:
        print(r["arm"], r["per_seed"], "hits",r["hits"],"exact",r["exact"])
    for r in effects:
        print(r)
    if args.write:
        out = args.write
        out.mkdir(parents=True,exist_ok=True)
        csv_write(out/"paired.csv",rows)
        csv_write(out/"summary.csv",table)
        csv_write(out/"contrasts.csv",effects)
        plot(out,cfg["seeds"],table)
        files = {n:sha(out/n) for n in ("paired.csv","summary.csv","contrasts.csv")}
        proof = dict(endpoints=len(rows),summary=files,design=sha(args.run/"design.json"),
                     status=sha(args.run/"status.json"))
        (out/"verification.json").write_bytes((json.dumps(proof,indent=2)+"\n").encode())


if __name__ == "__main__":
    main()
