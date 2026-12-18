"""Matched fixed-endpoint validation of original, P2, and P2 plus attenuated P0."""
import contextlib
import csv
import importlib.util
import io
import sys
import time
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    sys.path.insert(0,str(Path.cwd()))
    from experiments.ours_vs_lasso import fm_warmup_local as offline_guard

import numpy as np
import torch
from experiments.ours_vs_lasso import fm_priority as prior

ep, cm, flow = prior.ep, prior.cm, prior.flow
OUT = Path("results/studies/fm_transfer_20261213")
TEST = Path("tests/ours_vs_lasso/test_fm_transfer.py")
PLAN = Path("docs/plans/PLAN_20261213_FM_TRANSFER.md")
PREV = "5feb090a86e1262dacbbed12f97894f78900bb8eac1416683c17ebc045eab70d"
SPECS = {
    "six": dict(task="ring+xor+sum",d=512,k=6,seeds=list(range(121401,121407))),
    "four": dict(task="ring+xor",d=512,k=4,seeds=list(range(121411,121417))),
    "two": dict(task="xor",d=1024,k=2,seeds=list(range(121421,121427))),
}
ARMS = ["original","p2","p2_p0"]


def case(spec, seed):
    source=importlib.util.spec_from_file_location("benchmark",cm.GEN)
    mod=importlib.util.module_from_spec(source)
    source.loader.exec_module(mod)
    np.random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        x,_,y=mod.generate_dataset(spec["task"],1000,spec["d"])
    p=np.random.permutation(spec["d"])
    idx=ep.split()["train"]
    return dict(x=np.ascontiguousarray(2*x[idx][:,p]-1,dtype=np.float32),
                y=(2*y[idx,None]-1).astype(np.float32),idx=idx),p


def sampling(d):
    with patch.object(ep,"D",d):
        draws=ep.schedule()
        masks=prior.masks()
    assert torch.equal(draws["masks"],masks["fm"])
    return draws,{a:masks[a] for a in ("fm","budget")}


def hashes(draws,masks):
    return dict(schedule=cm.digest({k:v.numpy() for k,v in draws.items()}),
                masks={a:cm.digest(dict(m=v.numpy())) for a,v in masks.items()})


def design():
    assert cm.sha(prior.OUT/"status.json")==PREV
    status=cm.read(prior.OUT/"status.json")
    assert status["done"] and status["design"]==cm.sha(prior.OUT/"design.json")
    old=cm.read(prior.OUT/"design.json")
    files={k:v for k,v in old["files"].items() if k.endswith(".py")}
    for f in [Path(__file__),PLAN,TEST,prior.OUT/"design.json",prior.OUT/"status.json"]:
        files[str(f.resolve().relative_to(Path.cwd()))]=cm.sha(f)
    assert all(cm.sha(Path(f))==v for f,v in files.items())
    assert str(torch.__version__)==old["torch"] and np.__version__==old["numpy"]
    assert old["scale"]==prior.AMPLITUDE==.6
    inputs={}
    for spec in SPECS.values():
        assert spec["k"]==cm.TASKS[spec["task"]]
        for s in spec["seeds"]:
            assert str(s) not in inputs and s not in old["seeds"]
            inputs[str(s)]=prior.ref.digest_inputs(*case(spec,s))
    samples={str(d):hashes(*sampling(d)) for d in (512,1024)}
    assert samples["512"]["schedule"]==old["schedule"]
    assert all(old["masks"][a]==v for a,v in samples["512"]["masks"].items())
    return dict(specs=SPECS,arms=ARMS,files=files,inputs=inputs,samples=samples,
                scale=prior.AMPLITUDE,steps=[flow.X_STEPS,ep.Y_STEPS,ep.S_STEPS],
                penalty=flow.PENALTIES["xor"],rho=flow.RHO,remote=prior.REMOTE,
                torch=str(torch.__version__),numpy=np.__version__,gpu=torch.cuda.get_device_name(),
                seconds=2400)


def rank(gate,norm,d,k):
    if gate.shape!=(d,) or norm.shape!=(d,) or not (norm>=0).all():
        raise ValueError("Bad column geometry")
    score=np.abs(gate)*norm
    if not np.isfinite(score).all():
        raise FloatingPointError("Non-finite score")
    order=np.argsort(-score,kind="stable")
    if score[order[k-1]]==score[order[k]]:
        raise ValueError("Ambiguous boundary")
    return order[:k].tolist()


def fit(arm,x,y,draws,masks,shared):
    if arm in ("original","p2"):
        return prior.run_one("fm" if arm=="original" else "budget",x,y,draws,masks,shared)
    if arm!="p2_p0":
        raise ValueError(arm)
    with patch.object(flow,"spatial_basis",prior.weak):
        model=prior.init(x,"fm")
        ep.run_segments(model,x,y,dict(draws,masks=masks["budget"]),lambda:None)
    return prior.endpoint(model)


def readout(spec,p,picked):
    k=spec["k"]
    assert len(picked)==len(set(picked))==k
    ids=p[picked].tolist()
    hit=set(ids) & set(range(k))
    parts={"xor":0} if k==2 else {"ring":0,"xor":2}
    if k==6:
        parts["sum_pair"]=4
    pair_counts={a:len(hit & {i,i+1}) for a,i in parts.items()}
    assert sum(pair_counts.values())==len(hit)
    return dict(hits=len(hit),recall=len(hit)/k,exact=int(len(hit)==k),
                ring=pair_counts.get("ring",""),xor=pair_counts["xor"],
                sum_pair=pair_counts.get("sum_pair",""),columns=" ".join(map(str,ids)))


def evaluate(group,spec,ranks):
    records=[]
    for seed in spec["seeds"]:
        _,p=case(spec,seed)
        for arm in ARMS:
            tag=f"{seed}/{arm}"
            with np.load(OUT/(tag+".npz")) as saved:
                chosen=rank(saved["gate"],saved["norm"],spec["d"],spec["k"])
            assert chosen==ranks[tag]
            records.append(dict(group=group,seed=seed,arm=arm,k=spec["k"],
                                **readout(spec,p,chosen)))
    return records


def run():
    cfg=cm.read(OUT/"design.json")
    assert set(OUT.iterdir())=={OUT/"design.json"} and cfg==design()
    key=cm.sha(OUT/"design.json")
    with (OUT/"run.lock").open("x") as f:
        f.write(key)
    start=time.monotonic()
    files,streams,shared_hash={}, {}, {}
    all_rows=[]
    count=0

    def save(tag,done=False):
        elapsed=time.monotonic()-start
        assert elapsed < cfg["seconds"]
        cm.save(OUT/"status.json",dict(design=key,count=count,at=cm.now(),last=tag,
                seconds=elapsed,done=done,files=files,shared=shared_hash))
        print(cm.now(),count,tag,round(elapsed,1),flush=True)

    for group,spec in SPECS.items():
        d,k=spec["d"],spec["k"]
        if d not in streams:
            draws_cpu,masks_cpu=sampling(d)
            assert hashes(draws_cpu,masks_cpu)==cfg["samples"][str(d)]
            streams[d]=[{a:t.cuda() for a,t in src.items()} for src in (draws_cpu,masks_cpu)]
            del draws_cpu,masks_cpu
        draws,masks=streams[d]
        ranks={}
        for seed in spec["seeds"]:
            assert time.monotonic()-start<cfg["seconds"]
            train,p=case(spec,seed)
            assert prior.ref.digest_inputs(train,p)==cfg["inputs"][str(seed)]
            x,y=ep.tensors(train,"cuda")
            del train,p
            (OUT/str(seed)).mkdir()
            with patch.object(ep,"D",d):
                shared=prior.init(x,"fm")
                shared_hash[str(seed)]=prior.fingerprint(shared)
                for arm in ARMS:
                    tag=f"{seed}/{arm}"
                    assert time.monotonic()-start<cfg["seconds"]
                    arrays=fit(arm,x,y,draws,masks,shared)
                    assert prior.fingerprint(shared)==shared_hash[str(seed)]
                    ranks[tag]=rank(arrays["gate"],arrays["norm"],d,k)
                    ep.warm.old.save_npz(OUT/(tag+".npz"),arrays)
                    files[tag+".npz"]=cm.sha(OUT/(tag+".npz"))
                    count+=1
                    save(tag)
                del shared
        assert len(ranks)==len(ARMS)*len(spec["seeds"])
        name=group+"_ranks.json"
        cm.save(OUT/name,ranks)
        files[name]=cm.sha(OUT/name)
        assert all(cm.sha(OUT/f)==h for f,h in files.items())
        rows=evaluate(group,spec,cm.read(OUT/name))
        fname=group+".json"
        cm.save(OUT/fname,rows)
        files[fname]=cm.sha(OUT/fname)
        all_rows.extend(rows)
        print(group,{a:[r["hits"] for r in rows if r["arm"]==a] for a in ARMS},flush=True)
        save(group)
    assert cfg==design() and count==len(all_rows)==54
    with (OUT/"paired.csv").open("x",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    files["paired.csv"]=cm.sha(OUT/"paired.csv")
    save("complete",True)


if __name__=="__main__":
    torch.set_num_threads(1)
    if sys.argv[1:]==["test"]:
        import pytest
        raise SystemExit(pytest.main(["-q","-p","no:cacheprovider",str(TEST),str(prior.TEST),
                                       str(prior.ref.TEST),str(ep.TEST)]))
    elif sys.argv[1:]==["freeze"]:
        cfg=design()
        OUT.mkdir()
        cm.save(OUT/"design.json",cfg)
        print("Frozen",cm.sha(OUT/"design.json"))
    elif sys.argv[1:]==["run"]:
        with torch.cuda.stream(torch.cuda.Stream()):
            run()
    else:
        raise SystemExit("test | freeze | run")
