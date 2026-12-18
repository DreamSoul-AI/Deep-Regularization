"""Verify locked mlp_50 results. NumPy suffices for the portable report."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import zipfile

import numpy as np

from .report_fm_xor_p2 import csv_bytes, digest, sha, read

ROOT=Path(__file__).resolve().parents[2]
RAW=ROOT/"results/studies/fm_mlp50_20261214"
DOC=ROOT/"docs/ours-vs-lasso/mlp50"
LOCK="6fc89f4fc06f6b89ad985a328e1a52ef2014e8c4290223079a0b163d5812822a"
GROUPS={"raw":("upstream","main","cpu","soft"),
        "permuted":("main","cpu","soft"),"mixed":("main","cpu","soft")}


def seeds(g):
    start=121611 if g=="mixed" else 121601
    return range(start,start+6)


def reconstruct(g,s,rule):
    mixed=g=="mixed"
    k,d=(4,512) if mixed else (2,1024)
    assert rule["task"]==("ring+xor" if mixed else "xor")
    assert (rule["d"],rule["k"],rule["seed"],rule["permute"])==(d,k,s,g!="raw")
    rng=np.random.RandomState(s)
    x=rng.uniform(size=(1000,512))
    if mixed:
        radius=((x[:,0]-.5)**2+(x[:,1]-.5)**2)**.5
        y=(np.abs(radius-.35)<=.0704)|((x[:,2]-.5)*(.5-x[:,3])>=.0337)
    else:
        y=np.where(x[:,0]>.5,x[:,1]<=.5,x[:,1]>=.5)
        x=np.concatenate((x,np.random.default_rng([s,512,0]).random((1000,512))),axis=1)
    rng.uniform(size=(1000,512))
    perm=np.arange(d,dtype=np.int32)
    if g!="raw":
        rng.shuffle(perm)
    order=np.random.default_rng(15).permutation(np.arange(167,1000))
    fit=order[128:]
    data=(2*x[fit][:,perm]-1).astype("f4")
    yy=2*y[fit,None].astype("f4")-1
    assert digest(x=data,y=yy,fit=fit,dev=order[:128],test=np.arange(167),columns=perm)==rule["inputs"]
    median=np.partition(data,352,axis=0)[352]
    assert digest(x=np.tanh((data-median)*4))==rule["soft"]
    return perm,k


def readout(gate,norm,perm,k,locked):
    assert gate.shape==norm.shape==perm.shape
    assert norm.dtype==gate.dtype==np.float32 and (norm>=0).all()
    score=np.abs(gate)*norm
    assert np.isfinite(score).all()
    top=np.argsort(-score,kind="stable")
    assert top[:k].tolist()==locked and score[top[k-1]]>score[top[k]]
    original=perm[top]
    ranks=np.argsort(original)[:k]+1
    hits=int((ranks<=k).sum())
    return score,dict(k=k,hits=hits,recall=hits/k,exact=int(hits==k),
                      ring=int((ranks[:2]<=k).sum()) if k==4 else "",
                      xor=int((ranks[-2:]<=k).sum()),
                      true_ranks=" ".join(map(str,ranks)),columns=" ".join(map(str,original[:k])))


def compare(deltas,label):
    assert len(deltas)==6
    w,l=sum(v>0 for v in deltas),sum(v<0 for v in deltas)
    n=w+l
    p=min(1.,2*sum(math.comb(n,i) for i in range(1+min(w,l)))/2**n)
    return dict(contrast=label,net_hits=sum(deltas),wins=w,ties=6-n,losses=l,
                delta_by_seed=" ".join(map(str,deltas)),p=p,holm="")


def summarize(rows):
    lookup={(r["group"],r["seed"],r["arm"]):r for r in rows}
    assert len(rows)==len(lookup)==60
    summary=[]
    for group,arms in GROUPS.items():
        for arm in arms:
            block=[lookup[group,s,arm] for s in seeds(group)]
            k=block[0]["k"]
            hits=sum(r["hits"] for r in block)
            summary.append(dict(group=group,arm=arm,hits=hits,available=k*6,recall=hits/(k*6),
                                exact=sum(r["exact"] for r in block),
                                ring=sum(r["ring"] for r in block) if k==4 else "",
                                xor=sum(r["xor"] for r in block),
                                by_seed=" ".join(str(r["hits"]) for r in block)))
    contrasts=[compare([lookup["permuted",s,"main"]["hits"]-lookup["raw",s,"main"]["hits"]
                        for s in seeds("raw")],"permuted - raw (main)")]
    screening=[]
    for arm in ("cpu","soft"):
        gains={}
        for group in GROUPS:
            d=[lookup[group,s,arm]["hits"]-lookup[group,s,"main"]["hits"] for s in seeds(group)]
            contrasts.append(compare(d,f"{arm} - main ({group})"))
            gains[group]=sum(d)
        passed=gains["raw"]>0 and gains["permuted"]>0 and gains["mixed"]>=0
        screening.append(dict(arm=arm,**gains,advance=int(passed)))
    bound=0.
    for i,c in enumerate(sorted(contrasts,key=lambda x:x["p"])):
        bound=max(bound,min(1.,(7-i)*c["p"]))
        c["holm"]=bound
    return dict(zip(("summary.csv","contrasts.csv","screening.csv"),(summary,contrasts,screening)))


def check_model(path,expected,gate,norm,k,locked):
    import torch
    model=torch.load(path,map_location="cpu",weights_only=True)
    assert digest(**{name:t.numpy() for name,t in model.items()})==expected
    assert np.array_equal(model["gate"].numpy(),gate)
    d=len(gate)
    w=model["endpoint.0.weight"].numpy()
    assert w.shape==(128,32*d+17)
    block=w[:,:32*d].reshape(128,d,32)
    cpu=np.sqrt(np.square(block,dtype=np.float64).sum(axis=(0,2)))
    np.testing.assert_allclose(norm,cpu,rtol=2e-5,atol=1e-6)
    assert sorted(np.argsort(-np.abs(gate)*cpu,kind="stable")[:k])==sorted(locked)


def recount(folder,full=False):
    assert sha(folder/"design.json")==LOCK==(folder/"run.lock").read_text()
    cfg,state=read(folder/"design.json"),read(folder/"status.json")
    assert state["done"] and state["last"]=="complete" and state["design"]==LOCK
    assert state["count"]==len(state["models"])==len(state["picks"])==60
    assert state["elapsed"]<=cfg["seconds"] and list(state["picks"])==cfg["order"]
    assert len(state["files"])==121 and sha(folder/"locked.json")==state["files"]["locked.json"]
    assert read(folder/"locked.json")==state["picks"]
    for path,h in cfg["files"].items():
        assert hashlib.sha256((ROOT/path).read_bytes().replace(b"\r\n",b"\n")).hexdigest()==h,path
    if full:
        for path,h in state["files"].items():
            assert sha(folder/path)==h,path
        data={key:(folder/(key+".npz")).read_bytes() for key in cfg["order"]}
    else:
        with zipfile.ZipFile(folder/"readouts.zip") as z:
            assert z.namelist()==[key+".npz" for key in cfg["order"]]
            data={key:z.read(key+".npz") for key in cfg["order"]}
    rows,parity=[],[]
    for group,arms in GROUPS.items():
        for seed in seeds(group):
            name=f"{group}-{seed}"
            perm,k=reconstruct(group,seed,cfg["cases"][name])
            scores={}
            for arm in arms:
                key=name+"/"+arm
                assert hashlib.sha256(data[key]).hexdigest()==state["files"][key+".npz"]
                with np.load(io.BytesIO(data[key]),allow_pickle=False) as item:
                    gate,norm=item["gate"],item["norm"]
                locked=state["picks"][key]
                scores[arm],stats=readout(gate,norm,perm,k,locked)
                if full:
                    check_model(folder/(key+".pt"),state["models"][key],gate,norm,k,locked)
                rows.append(dict(group=group,seed=seed,arm=arm,**stats))
            if group=="raw":
                a,b=name+"/upstream",name+"/main"
                parity.append(dict(seed=seed,same_model=int(state["models"][a]==state["models"][b]),
                                  max_abs_score_diff=float(np.max(np.abs(scores["upstream"]-scores["main"]))),
                                  same_top2=int(set(state["picks"][a])==set(state["picks"][b])),
                                  hits_upstream=rows[-4]["hits"],hits_local=rows[-3]["hits"]))
    return {"paired.csv":rows,"parity.csv":parity,**summarize(rows)}


def verify(folder=DOC):
    receipt=read(folder/"verification.json")
    assert receipt["design"]==LOCK
    tables=recount(folder/"run")
    assets={"run/"+p for p in ("design.json","run.lock","status.json","locked.json","readouts.zip")}
    assert set(receipt["files"])==set(tables)|assets
    for name,h in receipt["files"].items():
        assert sha(folder/name)==h,name
    for name,values in tables.items():
        assert (folder/name).read_bytes()==csv_bytes(values),name
    return tables


def export(raw,folder):
    import torch
    torch.set_num_threads(1)
    tables=recount(raw,full=True)
    folder.mkdir(parents=True,exist_ok=False)
    run=folder/"run"
    run.mkdir()
    for p in ("design.json","run.lock","status.json","locked.json"):
        shutil.copyfile(raw/p,run/p)
    with zipfile.ZipFile(run/"readouts.zip","x") as z:
        for key in read(raw/"design.json")["order"]:
            name=key+".npz"
            z.writestr(zipfile.ZipInfo(name),(raw/name).read_bytes())
    for name,values in tables.items():
        (folder/name).write_bytes(csv_bytes(values))
    files={p.relative_to(folder).as_posix():sha(p) for p in sorted([*run.iterdir(),*folder.glob("*.csv")])}
    receipt=dict(design=LOCK,raw_files=121,model_states=60,files=files)
    (folder/"verification.json").write_bytes((json.dumps(receipt,indent=2)+"\n").encode())
    (folder/".gitattributes").write_bytes(b"run/** -text\n*.csv -text\nverification.json -text\n")
    return verify(folder)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Keep assertion checks enabled")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw",type=Path,default=RAW)
    args=parser.add_mutually_exclusive_group()
    args.add_argument("--export",type=Path)
    args.add_argument("--verify",type=Path,default=DOC)
    opt=parser.parse_args()
    tables=export(opt.raw,opt.export) if opt.export else verify(opt.verify)
    for name in ("parity.csv","summary.csv","contrasts.csv","screening.csv"):
        print(csv_bytes(tables[name]).decode())
    print("Verified all 60 terminal sets of selected columns.")
