"""Paired mlp_50 audit. The only local estimator is current_method.fit_current."""
import argparse
import ast
import contextlib
import csv
import hashlib
import io
import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import current_method as current
from . import fm_mlp_alignment as previous
from . import mlp50_inputs as inputs
from . import xor_adaln as util

flow=current.flow
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"results/studies/fm_mlp50_20261214"
SOURCE="434a278698ab73973c3acc0992b5e2064d8a78ef"
PLAN="docs/plans/PLAN_20261214_FM_MLP50.md"
TEST="tests/ours_vs_lasso/test_fm_mlp50.py"
# SHA-256 over pinned upstream source, LF-normalized. No imports from its entry points.
HASHES={
    "admm_lr_flow_core.py":"e21b6e207ffb7c076bca571a178d4d6f8dbcfb192e0149588ebf7e346c3a1f8a",
    "check_adamw_admm_lr.py":"e04f59ef9c7ca1a2855ccf2dc48343bd57f600bfd6b0d5562a697dab8639e1ae",
    "compare_flow_backbones.py":"2e1099eaca2f6bb2156e551fddde7eb917e4f4351fd1471afd87b048199c49be",
    "data.py":"d50d1c19b73fba0626cce66a56a4de0a84c45ad65b4407a933cee2427bb01022",
    "ranking_seed_sweep.py":"cc4f1a0cf480c5b90055a8e2f8822cb073c4d86532c102764f186a9a06b2879f",
    "replay_flow_rankings.py":"d4fbfb25e492cb018e1030b1a9caac7f2aa175f2274b292e5d2fdda13e23a372",
    "scale.py":"5fb963d24bf41175fb793749c5249359519509000119a4861329c6ca8334a769",
    "summary.json":"c9d78c5e6d26f0f1c4b2138bbc429e06f9c2205ec23fac1ca0aa18cba78e7b0a",
    "paired.csv":"a7acbc542c47a358a04b76f3b8245a6a4825f6eea50dafc8147dfc181b914c43",
}
ARMS=("main","cpu","soft")
N=60


def audited_sources(folder):
    src={name:(folder/name).read_bytes().replace(b"\r\n",b"\n") for name in HASHES}
    for name,b in src.items():
        if hashlib.sha256(b).hexdigest()!=HASHES[name]:
            raise ValueError("Upstream source mismatch: "+name)
    return src


def upstream(src):
    import math
    from sklearn.model_selection import KFold
    from typing import Tuple
    ns=dict(torch=torch,nn=torch.nn,math=math,hashlib=hashlib,np=np,Tuple=Tuple,KFold=KFold,
            WIDTH=128,DIMENSION=1024,BASE_LR=.001,BUDGET=9000,
            TASKS=("xor","ring","ring+xor","ring+xor+sum"),
            SUPPORT_SIZES={"xor":2,"ring":2,"ring+xor":4,"ring+xor+sum":6})
    def load(name,defs):
        tree=ast.parse(src[name])
        if defs is None:
            body=[v for v in tree.body if not isinstance(v,(ast.Import,ast.ImportFrom))]
        else:
            body=[v for v in tree.body if isinstance(v,(ast.ClassDef,ast.FunctionDef)) and v.name in defs.split()]
            assert len(body)==len(defs.split())
        exec(compile(ast.Module(body=body,type_ignores=[]),name,"exec"),ns)
    load("scale.py","cubic_scale")
    load("admm_lr_flow_core.py",None)
    load("check_adamw_admm_lr.py","constant")
    load("replay_flow_rankings.py","fit_resnet_dropout")
    load("compare_flow_backbones.py","models")
    load("data.py",None)
    load("ranking_seed_sweep.py","generate_cases digest")
    return ns


def check_data(src,ns):
    ref=json.loads(src["summary.json"])
    assert ref["manifests"]["matched"]["C"]==flow.PENALTIES
    archived={(r["task"],r["seed"],r["fold"]):r for r in ref["rows"] if r["recipe"]=="mlp_50"}
    table=csv.DictReader(io.StringIO(src["paired.csv"].decode()))
    high={(r["task"],int(r["seed"]),int(r["fold"])):r for r in table
          if r["dim"]=="1024" and r["task"]=="xor" and r["arm"]=="A"}
    assert len(archived)==36 and len(high)==6
    def original(task,s,d):
        with contextlib.redirect_stdout(io.StringIO()):
            return list(ns["generate_cases"](s,task,d))
    def compare(task,s,d,f,orig,perm):
        train=np.random.default_rng(15).permutation(orig["train"])
        fit,dev=train[128:],train[:128]
        data=inputs.fold_inputs(task,s,f,d,permute=perm)
        cols=orig["permutation"] if perm else np.arange(d)
        assert np.array_equal(data["columns"],cols)
        assert np.array_equal(data["fit"],fit) and np.array_equal(data["dev"],dev)
        assert np.array_equal(data["test"],orig["test"])
        assert np.array_equal(data["x"],orig["x"][fit][:,cols].astype("f4"))
        assert np.array_equal(data["y"],(2*orig["y"][fit,None]-1).astype("f4"))
        return fit,dev
    for d,archive in ((512,archived),(1024,high)):
        for task,s in sorted({key[:2] for key in archive}):
            for f,orig in enumerate(original(task,s,d)):
                if (task,s,f) not in archive:
                    continue
                r=archive[task,s,f]
                fit,dev=compare(task,s,d,f,orig,d==1024)
                assert ns["digest"](orig)==r["data_sha256"]
                split=(dict(fit=np.sort(fit),dev=np.sort(dev),test=orig["test"]) if d==512
                       else dict(train=fit,dev=dev))
                assert ns["digest"](split)==r["split_sha256"]
    for case,task,s,d,permuted in cases():
        compare(task,s,d,0,original(task,s,d)[0],permuted)
    return dict(mlp50=36,paired1024=6,prospective=18)


def cases():
    for tag,task,start,d,perm in (("raw","xor",121601,1024,False),
                                   ("permuted","xor",121601,1024,True),
                                   ("mixed","ring+xor",121611,512,True)):
        for seed in range(start,start+6):
            yield f"{tag}-{seed}",task,seed,d,perm


def jobs():
    for block,arms in (("raw",("upstream","main")),("permuted",("main",)),
                       ("raw",("cpu","soft")),("permuted",("cpu","soft")),("mixed",ARMS)):
        for case,task,s,d,p in cases():
            if case.startswith(block+"-"):
                for arm in arms:
                    yield case,arm


def transform(x):
    median=np.median(x,axis=0,keepdims=True)
    return np.tanh(4*(x-median)).astype(np.float32)


def design(folder):
    src=audited_sources(folder)
    ns=upstream(src)
    checked=check_data(src,ns)
    assert (ns["X_STEPS"],ns["WARMUP"],ns["STEPS_PER_CANDIDATE"],ns["RHO"],ns["PROX_INTERVAL"])==(
        flow.X_STEPS,flow.WARMUP_STEPS,flow.ADMM_STEPS,flow.RHO,flow.PROX_INTERVAL)==(1500,3000,6000,.03,32)
    assert flow.BATCH==256 and len(set(jobs()))==len(list(jobs()))==N
    spec={}
    for name,task,s,d,p in cases():
        data=inputs.fold_inputs(task,s,0,d,permute=p)
        spec[name]=dict(task=task,seed=s,d=d,k=2 if task=="xor" else 4,permute=p,
                        inputs=util.digest(data),soft=util.digest(dict(x=transform(data["x"]))))
    paths=[Path(__file__),ROOT/PLAN,ROOT/TEST]+[Path(m.__file__) for m in (
        current,inputs,flow,previous,util,previous.sch,previous.old,previous.old.parent)]
    hashes={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
            for p in paths}
    return dict(source=SOURCE,upstream=HASHES,checked=checked,files=hashes,cases=spec,
                order=[name+"/"+arm for name,arm in jobs()],main="mlp_50",steps=[1500,3000,6000],
                seed=0,streams=[30,71,17,19],rho=.03,penalty=flow.PENALTIES["xor"],batch=256,
                seconds=4200,torch=str(torch.__version__),numpy=np.__version__,gpu=torch.cuda.get_device_name())


def original_fit(ns,x,y,penalty):
    # Validation calls in pretrain_x use a separate RNG and do not affect fitting.
    # Supply a training-only diagnostic slice. Nothing reads test rows or labels.
    model=ns["models"](mlp_only=True)["mlp"]
    tx,ty=torch.from_numpy(x).cuda(),torch.from_numpy(y).cuda()
    ns["pretrain_x"](model,tx,tx[:32])
    end=ns["fit_resnet_dropout"](model,tx,ty,penalty,probability=.5)["final"]
    return dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},
                scores=torch.tensor(end["scores"]),column_norm=model.column_norm().detach().cpu(),
                gate=model.gate.detach().cpu())


def estimate(ns,data,arm,device="cuda"):
    x,y=data["x"],data["y"]
    if arm=="upstream":
        return original_fit(ns,x,y,flow.PENALTIES["xor"])
    if arm not in ARMS:
        raise ValueError(arm)
    if arm=="soft":
        x=transform(x)
    def cpu_head(model,x):
        previous.constant_x(model,x,True,steps=flow.X_STEPS,cosine=True)
    swap=patch.object(flow,"pretrain_x",cpu_head) if arm=="cpu" else contextlib.nullcontext()
    with swap:
        # The pre-registered mixed-task penalty is the same as the XOR penalty.
        return current.fit_current(x,y,device=device,seed=0,penalty=flow.PENALTIES["xor"])


def run(folder,out):
    cfg=util.read(out/"design.json")
    assert set(out.iterdir())=={out/"design.json"} and cfg==design(folder)
    ns=upstream(audited_sources(folder))
    token=util.sha(out/"design.json")
    with (out/"run.lock").open("x",encoding="ascii") as f:
        f.write(token)
    start=time.monotonic()
    state=dict(design=token,files={},picks={},models={},durations={},done=False)
    def note(last):
        state.update(last=last,count=len(state["picks"]),elapsed=round(time.monotonic()-start,2))
        if state["elapsed"]>cfg["seconds"]:
            raise TimeoutError(last)
        util.save(out/"status.json",state)
        print(state["count"],last,state["elapsed"],flush=True)
    note("start")
    for name,arm in jobs():
        key=name+"/"+arm
        assert key==cfg["order"][len(state["picks"])]
        rule=cfg["cases"][name]
        data=inputs.fold_inputs(rule["task"],rule["seed"],0,rule["d"],permute=rule["permute"])
        assert util.digest(data)==rule["inputs"]
        if arm=="soft":
            assert util.digest(dict(x=transform(data["x"])))==rule["soft"]
        (out/name).mkdir(exist_ok=True)
        note(key)
        before=time.monotonic()
        result=estimate(ns,data,arm)
        scores=result["scores"].numpy()
        assert scores.shape==(rule["d"],) and np.isfinite(scores).all()
        assert all(t.isfinite().all() for t in result["model"].values())
        assert np.array_equal(scores,result["column_norm"].numpy()*np.abs(result["gate"].numpy()))
        k=rule["k"]
        order=np.argsort(-scores,kind="stable")
        if scores[order[k-1]]<=scores[order[k]]:
            raise ValueError("Top-K boundary tie: "+key)
        with (out/(key+".pt")).open("xb") as f:
            torch.save(result["model"],f)
        with (out/(key+".npz")).open("xb") as f:
            np.savez_compressed(f,gate=result["gate"].numpy(),norm=result["column_norm"].numpy())
        for ext in (".pt",".npz"):
            state["files"][key+ext]=util.sha(out/(key+ext))
        state["models"][key]=util.digest(result["model"])
        state["picks"][key]=order[:k].tolist()
        state["durations"][key]=round(time.monotonic()-before,3)
        del result
        note("locked/"+key)
    assert state["count"]==N and len(state["files"])==2*N and cfg==design(folder)
    assert all(util.sha(out/key)==digest for key,digest in state["files"].items())
    util.save(out/"locked.json",state["picks"])
    state["files"]["locked.json"]=util.sha(out/"locked.json")
    state["done"]=True
    note("complete")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=["freeze","run"])
    cli.add_argument("--source",required=True,type=Path)
    cli.add_argument("--out",default=OUT,type=Path)
    args=cli.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.action=="freeze":
        config=design(args.source)
        args.out.mkdir(parents=True,exist_ok=False)
        util.save(args.out/"design.json",config)
        print(config["checked"],util.sha(args.out/"design.json"))
    else:
        run(args.source,args.out)
