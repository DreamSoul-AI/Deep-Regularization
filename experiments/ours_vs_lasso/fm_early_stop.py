"""Matched validation stopping from a single frozen training trajectory per instance."""
import contextlib
import csv
import hashlib
import importlib.util
import io
import math
import sys
import time
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    sys.path.insert(0,str(Path.cwd()))
    from experiments.ours_vs_lasso import fm_warmup_local as offline_guard

import numpy as np
import torch
from experiments.ours_vs_lasso import fm_warmup as warm

flow, parent, cm = warm.flow, warm.parent, warm.cm
OUT = Path("results/studies/fm_early_stop_20261213")
PLAN = Path("docs/plans/PLAN_20261213_FM_EARLY_STOP.md")
TEST = Path("tests/ours_vs_lasso/test_fm_early_stop.py")
SEEDS = list(range(121321,121329))
D, K, X_STEPS, Y_STEPS, S_STEPS = 512, 6, 1500, 1500, 6000
STRIDE, PATIENCE, DRAWS = 250, 4, 32
STEPS = list(range(STRIDE,Y_STEPS+S_STEPS+1,STRIDE))
METHODS = ("fixed","early","minimum","sparse_early")


def split():
    order = np.random.default_rng(15).permutation(np.arange(167,1000))
    return dict(train=order[128:],val=order[:128],test=np.arange(167))


def sample(seed):
    spec = importlib.util.spec_from_file_location("bench",cm.GEN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    np.random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        x,_,y = module.generate_dataset("ring+xor+sum",1000,D)
    perm = np.random.permutation(D)
    x = np.ascontiguousarray(2*x[:,perm]-1,dtype=np.float32)
    y = (2*y[:,None]-1).astype(np.float32)
    return {name:dict(x=x[idx],y=y[idx],idx=idx) for name,idx in split().items()}, perm


def eval_draws(seed,role,n):
    assert role in ("val","test")
    rng = torch.Generator().manual_seed(seed+{"val":1000000,"test":2000000}[role])
    t = (torch.arange(DRAWS).view(-1,1,1)+torch.rand((DRAWS,n,1),generator=rng))/DRAWS
    z = torch.randn((DRAWS,n,1),generator=rng)
    return {"t":t,"z":z}


def screen(losses, first=0, patience=PATIENCE):
    # Do not read even one loss beyond the stopping time.
    best, value, stale = None, math.inf, 0
    for j,v in enumerate(losses):
        if j<first:
            continue
        if not math.isfinite(v):
            raise FloatingPointError("validation loss")
        if v<value:
            best,value,stale = j,v,0
        else:
            stale += 1
        if stale == patience:
            return j,best
    if best is None:
        raise ValueError("no eligible checkpoint")
    return j,best


def decide(losses):
    if len(losses)!=len(STEPS) or not np.isfinite(losses).all():
        raise ValueError("invalid validation history")
    end = len(STEPS)-1
    pairs = dict(fixed=(end,end),early=screen(losses),minimum=(end,int(np.argmin(losses))),
                 sparse_early=screen(losses,first=Y_STEPS//STRIDE))
    return {a:dict(stop=STEPS[i],restore=STEPS[k]) for a,(i,k) in pairs.items()}


def tensors(part,device):
    return (torch.from_numpy(part["x"]).to(device),torch.from_numpy(part["y"]).to(device))


def eval_inputs(part,noise,device):
    x,y = tensors(part,device)
    t,z = (noise[k].to(device) for k in ("t","z"))
    return flow.spatial_basis(x),y,t,torch.lerp(z,y.unsqueeze(0),t)


@torch.no_grad()
def errors(model,data):
    spatial,y,t,yt = data
    was_training = model.training
    model.eval()
    try:
        estimates = [model.predict_from_basis(flow.basis32(spatial,ti),yi,ti)
                     for ti,yi in zip(t,yt)]
        result = (torch.stack(estimates)-y).double().square().squeeze(-1).cpu().numpy()
        if not np.isfinite(result).all():
            raise FloatingPointError("nonfinite held-out error")
        return result
    finally:
        model.train(was_training)


def state_hash(state):
    return cm.digest({k:v.numpy() for k,v in state.items()})


def run_segments(model,x,y,draws,record,*,length=Y_STEPS,stride=STRIDE):
    opt = torch.optim.AdamW(model.parameters(),lr=y.new_tensor(.001),weight_decay=.0001,
                            fused=True,capturable=True)
    space = flow.spatial_basis(x)
    idx,t,z = [draws[k] for k in ("rows","uniform","noise")]
    clean = y[idx]
    mixed = torch.lerp(z,clean,t)
    with patch.object(parent,"OBSERVE",stride):
        for s,m in [(slice(None,length),draws["masks"][:length]),(slice(length,None),None)]:
            parent.train_segment(model,space,clean[s],t[s],mixed[s],idx[s],opt,m,record)
    assert all(int(st["step"])==len(idx) for st in opt.state.values())


def schedule():
    raw,_ = parent.schedule(705,D,"cpu",9000,3000)
    ix = warm.indices(Y_STEPS,"cpu")
    return {k:(v[:Y_STEPS] if k=="masks" else v[ix]) for k,v in raw.items()}


def fit(train,val,val_draws,draws):
    torch.default_generator.manual_seed(0)
    model = flow.ConditionalLabelEndpoint(D).cuda()
    x,y = tensors(train,"cuda")
    flow.pretrain_x(model,x)
    ev = eval_inputs(val,val_draws,"cuda")
    history, snapshots = [],{}

    @torch.no_grad()
    def record():
        step = STEPS[len(history)]
        history.append(errors(model,ev))
        snapshots[step] = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}

    run_segments(model,x,y,draws,record)
    val_errors = np.stack(history)
    losses = val_errors.mean(axis=(1,2))
    policies = decide(losses)
    saved = {s:snapshots[s] for s in sorted(set(p["restore"] for p in policies.values()))}
    lock = dict(policies=policies,states={str(s):state_hash(v) for s,v in saved.items()})
    return saved,lock,val_errors


def design():
    prior = cm.read(warm.OUT/"design.json")
    assert cm.sha(warm.OUT/"design.json")=="100c8b861709dbd30601a994054a031487a3b51ce1b3d8b75beabb3a9aad1a2f"
    bind = [Path(__file__).resolve().relative_to(Path.cwd()),TEST,PLAN,
            Path("experiments/ours_vs_lasso/fm_warmup_local.py"),
            Path("experiments/ours_vs_lasso/report_fm_warmup.py")]
    files = {k:v for k,v in prior["files"].items() if k.endswith(".py")}
    files.update({str(p):cm.sha(p) for p in bind})
    assert all(cm.sha(Path(k))==v for k,v in files.items())
    inputs = {}
    for seed in SEEDS:
        parts,perm = sample(seed)
        hashes = {k:cm.digest(v) for k,v in parts.items()}
        hashes["perm"] = cm.digest(dict(p=perm))
        for q in ("val","test"):
            hashes[q+"_draws"] = cm.digest({k:v.numpy() for k,v in eval_draws(seed,q,len(parts[q]["x"])).items()})
        inputs[str(seed)] = hashes
    return dict(seeds=SEEDS,inputs=inputs,files=files,methods=list(METHODS),
                steps=STEPS,X=X_STEPS,Y=Y_STEPS,S=S_STEPS,patience=PATIENCE,draws=DRAWS,
                schedule=cm.digest({k:v.numpy() for k,v in schedule().items()}),
                gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                numpy=np.__version__,seconds=1200)


def export_csv(name,rows):
    with (OUT/name).open("x",newline="",encoding="utf8") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_saved(state, data, perm):
    model = flow.ConditionalLabelEndpoint(D).cuda()
    model.load_state_dict(state,strict=True)
    e = errors(model,data)
    g = state["gate"].numpy()
    w = state["endpoint.0.weight"].numpy()[:,:D*32].reshape(-1,D,32)
    norm = model.column_norm().detach().cpu().numpy()
    np.testing.assert_allclose(norm,np.sqrt(np.sum(w.astype(float)**2,axis=(0,2))),rtol=2e-5,atol=1e-6)
    score = np.abs(g)*norm
    if not np.isfinite(score).all():
        raise FloatingPointError("ranking")
    m = cm.metrics(score,np.flatnonzero(perm<K))
    if m["boundary_tie"]:
        raise ValueError("ambiguous top six")
    pick = perm[m["selected"]]
    row = dict(hits=m["hits"],recall=m["hits"]/K,exact=int(m["hits"]==K),
               ring=int((pick<2).sum()),xor=int(((pick>=2)&(pick<4)).sum()),
               sum_pair=int(((pick>=4)&(pick<6)).sum()),columns=" ".join(map(str,pick)),
               test_mse=float(e.mean()))
    return row,dict(gate=g,norm=norm,test_errors=e)

def run():
    cfg = cm.read(OUT/"design.json")
    assert set(OUT.iterdir())=={OUT/"design.json"} and cfg==design()
    key = cm.sha(OUT/"design.json")
    with (OUT/"run.lock").open("x") as f:
        f.write(key)
    deadline = time.monotonic()+cfg["seconds"]
    draws = {k:v.cuda() for k,v in schedule().items()}
    cache, choices, trace = {},{},[]
    for seed in SEEDS:
        assert time.monotonic()<deadline
        parts,_ = sample(seed)
        train,val = parts["train"],parts["val"]
        del parts
        inputs = cfg["inputs"][str(seed)]
        assert cm.digest(train)==inputs["train"] and cm.digest(val)==inputs["val"]
        vdraw = eval_draws(seed,"val",len(val["x"]))
        path = OUT/str(seed)
        path.mkdir()
        cache[seed],lock,err = fit(train,val,vdraw,draws)
        warm.old.save_npz(path/"validation.npz",dict(errors=err))
        lock["val_sha"] = cm.sha(path/"validation.npz")
        choices[str(seed)] = lock
        for st,mse in zip(STEPS,err.mean(axis=(1,2))):
            trace.append(dict(seed=seed,step=st,phase="Y" if st<=Y_STEPS else "S",val_mse=mse))
        cm.save(OUT/"status.json",dict(design=key,trained=len(cache),at=cm.now(),done=False))
        print(cm.now(),"trained",seed,"of",len(SEEDS),flush=True)

    export_csv("validation.csv",trace)
    cm.save(OUT/"decisions.json",dict(design=key,locked=cm.now(),choices=choices))
    decision_key = cm.sha(OUT/"decisions.json")
    with (OUT/"decisions.lock").open("x") as f:
        f.write(decision_key)
    print("All validation decisions locked",decision_key,flush=True)

    results = []
    for seed in SEEDS:
        assert time.monotonic()<deadline
        parts,perm = sample(seed)
        test = parts["test"]
        assert cm.digest(test)==cfg["inputs"][str(seed)]["test"]
        saved = cache.pop(seed)
        lock = choices[str(seed)]
        path = OUT/str(seed)
        ev = eval_inputs(test,eval_draws(seed,"test",len(test["x"])),"cuda")
        with np.load(path/"validation.npz") as f:
            val = f["errors"].mean(axis=(1,2))
        checked = {}
        for step,state in saved.items():
            assert state_hash(state)==lock["states"][str(step)]
            checked[step],arrays = evaluate_saved(state,ev,perm)
            warm.old.save_npz(path/f"step_{step}.npz",arrays)
        for name,decision in lock["policies"].items():
            restored = decision["restore"]
            results.append(dict(seed=seed,method=name,**decision,phase="Y" if restored<=Y_STEPS else "S",
                                val_mse=val[STEPS.index(restored)],**checked[restored]))
    export_csv("paired.csv",results)
    assert cm.sha(OUT/"decisions.json")==decision_key and cfg==design()
    assert time.monotonic()<deadline
    files = {p.relative_to(OUT).as_posix():cm.sha(p) for p in OUT.rglob("*")
             if p.is_file() and p.name!="status.json"}
    cm.save(OUT/"status.json",dict(design=key,trained=len(SEEDS),at=cm.now(),done=True,
                                  decisions=decision_key,files=files))
    print("Finished",len(results),"paired readouts",cm.now(),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode
    torch.set_num_threads(1)
    if sys.argv[1:]==["test"]:
        import pytest
        raise SystemExit(pytest.main(["-q","-p","no:cacheprovider",str(TEST)]))
    elif sys.argv[1:]==["freeze"]:
        cfg = design()
        OUT.mkdir()
        cm.save(OUT/"design.json",cfg)
        print("Frozen",cm.sha(OUT/"design.json"))
    elif sys.argv[1:]==["run"]:
        with torch.cuda.stream(torch.cuda.Stream()):
            run()
    else:
        raise SystemExit("Use test, freeze or run")
