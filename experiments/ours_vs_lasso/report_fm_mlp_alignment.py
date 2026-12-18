"""Recount the three fixed-MLP studies from locked gates and column norms.

The default checks the portable, NumPy-only evidence. Use --export with a new
path on the original machine to check full PyTorch states before packaging.
"""
import argparse
from collections import defaultdict
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import zipfile

import numpy as np

from .report_fm_xor_p2 import csv_bytes, digest, read, sha

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT/"results/studies/fm_mlp_alignment_20261213"
DOC = ROOT/"docs/ours-vs-lasso/mlp-alignment"
LOCK = "a5fbb5861a578abad798d6c5c189fb3f6467f484515c0c301c12507c8be769d8"
# Groups are ordered to match the locked run. The fold pairs share one seed.
ARMS = {"match": ("local","constant","cpu","reset"), "admm": ("dense","fixed","linear"),
        "six": ("p2","p0"), "four": ("p2","p0"), "two": ("p2","p0")}
K = dict(match=2,admm=2,six=6,four=4,two=2)
D = dict(match=1024,admm=1024,six=512,four=512,two=1024)
START = dict(match=7,admm=121531,six=121541,four=121551,two=121561)
STAGES = ("warm","post1500","final")
PRIMARY = [("match","reset","local"), ("admm","fixed","dense"), ("admm","linear","fixed"),
           ("six","p0","p2"), ("four","p0","p2"), ("two","p0","p2")]
SECONDARY = [("match","constant","local"), ("match","cpu","constant"), ("match","reset","cpu")]


def cases():
    for group in ARMS:
        for i in range(6):
            s = START[group]+(i//2 if group=="match" else i)
            f = i%2 if group=="match" else 0
            yield f"{group}-{s}-{f}",group,s,f


def reconstruct(group,seed,fold,expected):
    """Rebuild the source matrix, row split and identity of the true columns."""
    d,k = D[group], K[group]
    anchored = group in ("match","admm")
    rng = np.random.RandomState(seed)
    raw = rng.uniform(size=(1000, 512 if anchored else d))
    if k==2:
        y = np.where(raw[:,0]>.5,raw[:,1]<=.5,raw[:,1]>=.5)
    else:
        radius = np.sqrt(np.square(raw[:,0]-.5)+np.square(raw[:,1]-.5))
        y = np.abs(radius-.35) <= (.0704 if k==4 else .0479)
        y |= (raw[:,2]-.5)*(.5-raw[:,3]) >= (.0337 if k==4 else .0598)
        if k==6:
            y |= raw[:,4]+raw[:,5]+rng.normal(0,.2,size=1000)>=1.4074
    rng.uniform(size=raw.shape)
    if anchored:
        raw = np.concatenate((raw,np.random.default_rng([seed,512,0]).uniform(size=(1000,512))),axis=1)
    x = 2.*raw-1
    test = np.arange(fold*167,(fold+1)*167)
    train = np.delete(np.arange(1000),test)
    indices = np.random.default_rng(15).permutation(train)
    fit,dev = indices[128:],indices[:128]
    for _ in range(fold+1):
        p = rng.permutation(np.arange(d,dtype=np.int32))
    sample = dict(x=x,y=y.astype(np.int64),test=test,train=train,permutation=p,
                  support=np.nonzero(p<k)[0])
    assert digest(**sample)==expected["data"]
    assert digest(train=fit,dev=dev)==expected["split"]
    assert digest(p=p)==expected["permutation"]
    assert digest(x=x[fit][:,p].astype("f4"),idx=fit,y=y[:,None][fit].astype("f4")*2-1)==expected["train"]
    return p


def scores(g,n,perm,k,locked=None):
    assert g.shape==n.shape==perm.shape
    score = np.abs(g)*n
    assert (n>=0).all() and np.isfinite(score).all()
    order = np.argsort(-score,kind="stable")
    if locked is not None:
        assert score[order[k-1]]>score[order[k]] and order[:k].tolist()==locked
    ids = perm[order]
    ranks = np.argsort(ids)[:k]+1
    hits = int((ranks<=k).sum())
    sub = [int((ranks[i:i+2]<=k).sum()) for i in range(0,k,2)]
    return dict(k=k,hits=hits,recall=hits/k,exact=int(hits==k),
                ring=sub[0] if k>2 else "",xor=sub[0 if k==2 else 1],
                sum_pair=sub[2] if k==6 else "",
                ranks=" ".join(map(str,ranks)),columns=" ".join(map(str,ids[:k])))


def effect(pairs,group,arm,ref):
    by_seed=defaultdict(list)
    for seed,delta in pairs:
        by_seed[seed].append(delta)
    assert len(by_seed)==(3 if group=="match" else 6)
    assert all(len(v)==(2 if group=="match" else 1) for v in by_seed.values())
    diff = [sum(v) for v in by_seed.values()]
    w,l = sum(v>0 for v in diff),sum(v<0 for v in diff)
    n = w+l
    p = min(1., 2*sum(math.comb(n,i) for i in range(min(w,l)+1))/(2**n))
    return dict(group=group,arm=arm,control=ref,net_hits=sum(diff),
                delta_pp=100*sum(diff)/(6*K[group]),wins=w,ties=len(diff)-n,losses=l,p=p,
                holm="",delta_by_seed=" ".join(map(str,diff)))


def holm(rows):
    bound=0.
    for index,row in enumerate(sorted(rows,key=lambda r:r["p"])):
        bound=max(bound,min(1.,row["p"]*(len(rows)-index)))
        row["holm"]=bound


def aggregate(rows):
    expect=[(name,a) for name,tag,_,_ in cases() for a in ARMS[tag]]
    assert [(r["case"],r["arm"]) for r in rows]==expect
    lookup = {(r["case"],r["arm"]):r for r in rows}
    summary=[]
    for group,arms in ARMS.items():
        for a in arms:
            r=[x for x in rows if x["arm"]==a and x["group"]==group]
            assert len(r)==6 and all(0<=x["hits"]<=K[group] for x in r)
            n=sum(x["hits"] for x in r)
            parts={name:sum(x[name] for x in r) if r[0][name]!="" else ""
                   for name in ("ring","xor","sum_pair")}
            assert n==sum(v for v in parts.values() if v!="")
            summary.append(dict(group=group,arm=a,hits=n,available=6*K[group],
                                recall=n/(6*K[group]),exact=sum(x["exact"] for x in r),
                                partial=sum(0<x["hits"]<K[group] for x in r),**parts,
                                by_case=" ".join(str(x["hits"]) for x in r)))
    def compare(group,a,b):
        return effect([(s,lookup[name,a]["hits"]-lookup[name,b]["hits"])
                       for name,tag,s,_ in cases() if group==tag],group,a,b)
    primary=[compare(*spec) for spec in PRIMARY]
    holm(primary)
    return {"paired.csv":rows,"summary.csv":summary,"contrasts.csv":primary,
            "adjacent.csv":[compare(*spec) for spec in SECONDARY]}


def check_run(run,full):
    cfg,state=read(run/"design.json"),read(run/"status.json")
    assert sha(run/"design.json")==LOCK==state["token"]==(run/"run.lock").read_text()
    assert state["done"] and state["last"]=="complete" and state["seconds"]<=cfg["seconds"]
    assert cfg["reference"]=="434a278698ab73973c3acc0992b5e2064d8a78ef"
    assert len(state["picks"])==state["count"]==len(state["shared"])==78
    assert len(state["files"])==217 and len(state["x"])==60
    assert sha(run/"locked.json")==state["files"]["locked.json"]
    assert read(run/"locked.json")==state["picks"]
    assert list(cfg["cases"])==[c[0] for c in cases()]
    for path,h in cfg["files"].items():
        assert hashlib.sha256((ROOT/path).read_bytes().replace(b"\r\n",b"\n")).hexdigest()==h,path
    if full:
        for path,h in state["files"].items():
            assert sha(run/path)==h,path
    return cfg,state


def check_weights(path,g,n,steps=None,locked=None):
    import torch
    raw=torch.load(path,map_location="cpu",weights_only=True)
    params=raw["model"]
    d=len(g)
    assert np.array_equal(g,params["gate"].numpy())
    w=params["endpoint.0.weight"].numpy()
    assert w.shape==(128,32*d+17)
    blocks=w[:,:32*d].reshape(128,d,32)
    norm=np.sqrt(np.square(blocks,dtype=np.float64).sum(axis=(0,2)))
    np.testing.assert_allclose(n,norm,rtol=2e-5,atol=1e-6)
    if steps is not None:
        opt=raw["optimizer"]
        group,=opt["param_groups"]
        assert np.isclose(float(group["lr"]),.001) and group["weight_decay"]==.0001
        assert len(group["params"])==len(opt["state"])==11
        assert all(int(s["step"])==steps for s in opt["state"].values())
    if locked is not None:
        top=np.argsort(-(np.abs(g)*norm),kind="stable")[:len(locked)]
        assert sorted(top.tolist())==sorted(locked),path


def recount(run,full=False):
    cfg,state=check_run(run,full)
    rows,trace,starts=[],[],{}
    names=[f"{case}/{arm}.npz" for case,t,_,_ in cases() for arm in ARMS[t]]
    if full:
        payloads={p:(run/p).read_bytes() for p in names}
    else:
        with zipfile.ZipFile(run/"endpoints.zip") as z:
            assert z.namelist()==names
            payloads={p:z.read(p) for p in names}
    for case,tag,seed,fold in cases():
        rule=cfg["cases"][case]
        k,d=K[tag],D[tag]
        assert (rule["tag"],rule["seed"],rule["fold"],rule["d"],rule["k"])==(tag,seed,fold,d,k)
        assert tuple(rule["arms"])==ARMS[tag]
        p=reconstruct(tag,seed,fold,rule["hashes"])
        for a in ARMS[tag]:
            source="cpu" if a=="reset" else "dense" if tag=="admm" else a
            key,start=f"{case}/{a}",f"{case}/{source}"
            assert state["shared"][key]==state["files"][start+".pt"]
            assert key+"-end.pt" in state["files"]
            b=payloads[key+".npz"]
            assert hashlib.sha256(b).hexdigest()==state["files"][key+".npz"]
            with np.load(io.BytesIO(b),allow_pickle=False) as data:
                assert set(data.files)=={"gate","norm"}
                g,n=data["gate"],data["norm"]
            assert g.shape==n.shape==(3,d) and g.dtype==n.dtype==np.float32
            if start not in starts:
                assert key==start and start in state["x"]
                starts[start]=(g[0],n[0])
                if full:
                    check_weights(run/(start+".pt"),g[0],n[0],3000 if tag in ("match","admm") else 1500)
            assert all(np.array_equal(u,v) for u,v in zip(starts[start],(g[0],n[0])))
            locked=state["picks"][key]
            if full:
                check_weights(run/(key+"-end.pt"),g[-1],n[-1],locked=locked)
            for i,stage in enumerate(STAGES):
                val=scores(g[i],n[i],p,k,locked if stage=="final" else None)
                row=dict(case=case,group=tag,seed=seed,fold=fold,arm=a,**val)
                trace.append(dict(stage=stage,**row))
                if stage=="final":
                    rows.append(row)
    assert set(starts)==set(state["x"])
    tables=aggregate(rows)
    tables["trajectory.csv"]=trace
    tables["match_by_seed.csv"]=[]
    for seed in (7,8,9):
        for a in ARMS["match"]:
            pair=[r["hits"] for r in rows if r["seed"]==seed and r["arm"]==a]
            assert len(pair)==2
            tables["match_by_seed.csv"].append(dict(seed=seed,arm=a,fold0=pair[0],fold1=pair[1],
                                                    mean_hits=sum(pair)/2,recall=sum(pair)/4))
    return tables


def verify(dest=DOC):
    receipt=read(dest/"verification.json")
    assert receipt["design"]==LOCK
    tables=recount(dest/"run")
    paths=set(tables)|{"run/"+s for s in ("design.json","status.json","locked.json","run.lock","endpoints.zip")}
    assert set(receipt["sha256"])==paths
    for name,h in receipt["sha256"].items():
        assert sha(dest/name)==h,name
    for name,values in tables.items():
        assert (dest/name).read_bytes()==csv_bytes(values),name
    return tables


def export(raw,dest):
    import torch
    torch.set_num_threads(1)
    tables=recount(raw,full=True)
    dest.mkdir(parents=True,exist_ok=False)
    run=dest/"run"
    run.mkdir()
    for name in ("design.json","status.json","locked.json","run.lock"):
        shutil.copyfile(raw/name,run/name)
    with zipfile.ZipFile(run/"endpoints.zip","x") as z:
        for r in tables["paired.csv"]:
            name=r["case"]+"/"+r["arm"]+".npz"
            z.writestr(zipfile.ZipInfo(name),(raw/name).read_bytes())
    for name,values in tables.items():
        (dest/name).write_bytes(csv_bytes(values))
    files=sorted([*run.iterdir(),*dest.glob("*.csv")])
    receipt=dict(design=LOCK,raw_hashes_checked=217,optimizer_and_warm_states=60,
                 final_states=78,portable_observations=234,
                 sha256={f.relative_to(dest).as_posix():sha(f) for f in files})
    (dest/"verification.json").write_bytes((json.dumps(receipt,indent=2)+"\n").encode())
    (dest/".gitattributes").write_bytes(
        b"run/** -text\n*.csv -text\nverification.json -text\n*.png binary\n*.pdf binary\n")
    return verify(dest)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable verification")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw",type=Path,default=RAW)
    args=parser.add_mutually_exclusive_group()
    args.add_argument("--export",type=Path)
    args.add_argument("--verify",type=Path,default=DOC)
    opt=parser.parse_args()
    result=export(opt.raw,opt.export) if opt.export else verify(opt.verify)
    for name in ("summary.csv","contrasts.csv","adjacent.csv"):
        print(csv_bytes(result[name]).decode())
    print("Verified 78 locked endpoints, 60 warm starts, 30 data splits.")
