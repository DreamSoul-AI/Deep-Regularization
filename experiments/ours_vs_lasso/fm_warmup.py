"""Matched X/Y warm-up budgets and column masking. Run from the repo with -I -S."""
import copy
import sys
import time
from itertools import product
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))
    from experiments.ours_vs_lasso import fm_gate_noise_offline as guard

import numpy as np
import torch
from experiments.ours_vs_lasso import fm_gate_noise as old

cm, flow, parent = old.common, old.flow, old.parent
OUT = Path("results/studies/fm_warmup_20261212")
PLAN = Path("docs/plans/PLAN_20261212_FM_WARMUP.md")
TEST = Path("tests/ours_vs_lasso/test_fm_warmup.py")
DEV, FRESH = [121281, 121282, 121283], [121311, 121312, 121313, 121314]
BASE = "1500_3000_Y"
REUSED = {BASE:"drop", "1500_3000_off":"none"}
PARENT = "3535c2edf783bc3047b85b08665f1d2fae9e42464d562d3f678a0513d5dfa05d"
CONFIGS = [(1500,3000,"".join(k for k,f in zip("XYS",bits) if f))
           for bits in product((0,1),repeat=3)]
CONFIGS += [(x,4500-x,d) for x in (0,3000) for d in ("","Y")]
CONFIGS += [(1500,1500,"Y"),(1500,4500,"Y"),(0,3000,"Y"),(1500,0,""),(0,0,"")]
ARMS = {f"{x}_{y}_{d or 'off'}":(x,y,d) for x,y,d in CONFIGS}


def choose(totals):
    def key(a):
        x,y,d = ARMS[a]
        return (-totals[a],x+y,len(d))
    return min(ARMS, key=key)


def mask(n, dim, seed, device):
    u = torch.rand((n,dim), generator=torch.Generator().manual_seed(seed))
    return ((u > .5).float()*2).to(device)


def train_x(model, x, steps, masks):
    """Apply a mask only to the column features of the learned correction."""
    if not steps:
        return
    n = 0

    def change_input(layer, args):
        nonlocal n
        flat = args[0]
        basis = flat[:, :x.shape[1]*32].view(len(flat),x.shape[1],32)
        masked = (basis*masks[n,:,None]).flatten(1)
        n += 1
        return (torch.cat((masked,flat[:,x.shape[1]*32:]),dim=1),)

    handle = None if masks is None else model.endpoint[0].register_forward_pre_hook(change_input)
    try:
        with patch.object(flow,"X_STEPS",steps):
            flow.pretrain_x(model,x)
        assert n == (steps if handle else 0)
    finally:
        if handle:
            handle.remove()
    assert model.gate.requires_grad and torch.all(model.gate==1)


def draws_for(n, dim, device):
    draws, _ = parent.schedule(n,dim,"cpu",10500,4500)
    prior = {k:v[:3000 if k=="masks" else 9000].numpy() for k,v in draws.items()}
    assert cm.digest(prior)==cm.read(old.OUT/"design.json")["draws"]
    draws.update(X=mask(3000,dim,23,"cpu"), S=mask(6000,dim,29,"cpu"))
    key = cm.digest({k:a.numpy() for k,a in draws.items()})
    return {k:a.to(device) for k,a in draws.items()}, key


def indices(y,device):
    return torch.cat((torch.arange(min(3000,y),device=device),
                      torch.arange(9000,9000+max(0,y-3000),device=device),
                      torch.arange(3000,9000,device=device)))


def sparse_masked(model, space, targets, times, mixed, rows, opt, masks, record):
    # Same sparse updates as parent.train_segment, now with an independent mask.
    z = model.gate.detach().clone()
    dual = torch.zeros_like(z)
    graph = torch.cuda.CUDAGraph()
    inputs = (rows,times,mixed,targets,masks)
    buffers = [torch.empty_like(v[0]) for v in inputs]
    knots = targets.new_tensor([0.,1/3,2/3,1.])

    def update():
        idx,t,yt,target,m = buffers
        tb = (-(t-knots).square()/.10).exp()
        basis = (space.index_select(0,idx).unsqueeze(-1)*tb[:,None,None,:]).flatten(-2)
        pred = model.predict_from_basis(basis*m[:,None],yt,t)
        loss = (pred-target).square().mean()+.5*flow.RHO*(model.gate-z+dual).square().sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return loss.detach()

    for i in range(len(rows)):
        for buf,v in zip(buffers,inputs):
            buf.copy_(v[i])
        if i<3:
            loss = update()
        else:
            if i==3:
                with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
                    loss = update()
            graph.replay()
        if (i+1)%flow.PROX_INTERVAL==0 or i+1==len(rows):
            flow.update_ratio_admm(model,z,dual,flow.PENALTIES["xor"])
        if (i+1)%parent.OBSERVE==0 or i+1==len(rows):
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite sparse training")
            record()
    return z,dual


def fit(start,space,labels,draws,y,flags):
    model = copy.deepcopy(start)
    opt = torch.optim.AdamW(model.parameters(),lr=labels.new_tensor(.001),
                            weight_decay=.0001,fused=True,capturable=True)
    ix = indices(y,labels.device)
    rows,t,noise = [draws[k][ix] for k in ("rows","uniform","noise")]
    clean = labels[rows]
    mixed = torch.lerp(noise,clean,t)
    history = []

    @torch.no_grad()
    def record():
        history.append(torch.stack((model.gate,model.column_norm())))

    if y:
        m = draws["masks"][:y]
        parent.train_segment(model,space,clean[:y],t[:y],mixed[:y],rows[:y],opt,
                             m if "Y" in flags else torch.ones_like(m),record)
    fn = sparse_masked if "S" in flags else parent.train_segment
    z,dual = fn(model,space,clean[y:],t[y:],mixed[y:],rows[y:],opt,
                draws["S"] if "S" in flags else None,record)
    assert all(int(st["step"])==len(ix) for st in opt.state.values())
    gate,norm = torch.stack(history).cpu().numpy().transpose(1,0,2)
    assert gate.shape==norm.shape==((6000+y)//500,space.shape[1])
    w = model.endpoint[0].weight.detach().cpu().numpy()[:,:space.shape[1]*32]
    w = w.reshape(len(w),space.shape[1],32).astype(float)
    np.testing.assert_allclose(norm[-1],np.sqrt((w*w).sum((0,2))),rtol=2e-5,atol=1e-6)
    out = dict(gate=gate,norm=norm,scores=abs(gate)*norm,z=z.cpu().numpy(),dual=dual.cpu().numpy())
    if not all(np.isfinite(v).all() for v in out.values()):
        raise FloatingPointError("nonfinite record")
    return out

def design():
    old_cfg = cm.read(old.OUT/"design.json")
    assert cm.sha(old.OUT/"design.json")==PARENT and cm.read(old.OUT/"status.json")["done"]
    assert len(ARMS)==17
    files = dict(old_cfg["files"])
    for path in [Path(__file__).resolve().relative_to(Path.cwd()),PLAN,TEST,
                 Path("experiments/ours_vs_lasso/fm_gate_noise_offline.py"),old.OUT/"verification.json"]:
        files[str(path)] = cm.sha(path)
    history = cm.read(old.OUT/"verification.json")["artifacts"]
    for seed in DEV:
        for filename in ("pretrain.pt","drop.npz","none.npz"):
            name = f"{seed}/{filename}"
            files[str(old.OUT/name)] = history[name]
    for p,h in files.items():
        assert cm.sha(Path(p))==h,p
    data = {str(s):cm.digest(old.case(s)) for s in DEV+FRESH}
    assert all(data[str(s)]==old_cfg["inputs"][str(s)] for s in DEV)
    return dict(files=files,inputs=data,dev=DEV,fresh=FRESH,arms={k:list(v) for k,v in ARMS.items()},
                draws=draws_for(833,512,"cpu")[1],gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                numpy=np.__version__,base=BASE,steps=6000,seconds=2400)


def score(file,perm):
    with np.load(file) as f:
        score = np.abs(f["gate"][-1])*f["norm"][-1]
        np.testing.assert_array_equal(score,f["scores"][-1])
    order = np.argsort(-score,kind="stable")
    assert score[order[5]]>score[order[6]]
    return int((perm[order[:6]]<6).sum())


def run():
    cfg = cm.read(OUT/"design.json")
    assert cfg==design()
    key = cm.sha(OUT/"design.json")
    assert set(OUT.iterdir())=={OUT/"design.json"}
    with (OUT/"run.lock").open("x") as f:
        f.write(key)
    deadline = time.monotonic()+cfg["seconds"]
    draws, h = draws_for(833,512,"cuda")
    assert h==cfg["draws"]
    rows = []
    candidate = None
    for stage,seeds in [("dev",DEV),("fresh",FRESH)]:
        if stage=="fresh" and candidate==BASE:
            break
        arms = list(ARMS) if stage=="dev" else [BASE,candidate]
        for seed in seeds:
            path = OUT/str(seed)
            path.mkdir()
            job = old.case(seed)
            assert cm.digest(job)==cfg["inputs"][str(seed)]
            x = torch.from_numpy(job["x"]).float().cuda()
            labels = torch.from_numpy(2*job["y"]-1).float().cuda().reshape(-1,1)
            space = flow.spatial_basis(x)
            starts = {}
            for a in arms:
                assert time.monotonic()<deadline
                xn,yn,flags = ARMS[a]
                ident = (xn,"X" in flags)
                reuse = stage=="dev" and a in REUSED
                if ident not in starts:
                    torch.default_generator.manual_seed(0)
                    model = flow.ConditionalLabelEndpoint(512).cuda()
                    if stage=="dev" and ident==(1500,False):
                        snap = old.load(old.OUT/str(seed)/"pretrain.pt")
                        assert snap["design"]==PARENT and snap["seed"]==seed
                        model.load_state_dict(snap["state"])
                    else:
                        train_x(model,x,xn,draws["X"][:xn] if ident[1] else None)
                    state = cm.digest({k:v.cpu().numpy() for k,v in model.state_dict().items()})
                    starts[ident] = (model,state)
                model,state = starts[ident]
                if reuse:
                    file = old.OUT/str(seed)/(REUSED[a]+".npz")
                else:
                    file = path/(a+".npz")
                    old.save_npz(file,fit(model,space,labels,draws,yn,flags))
                hits = score(file,job["perm"])
                rows.append(dict(stage=stage,seed=seed,arm=a,hits=hits,start=state,reuse=reuse,
                                 file=file.as_posix(),sha=cm.sha(file)))
                cm.save(OUT/"status.json",dict(design=key,rows=rows,at=cm.now(),done=False))
                print(cm.now(),len(rows),seed,a,"reused" if reuse else "new",flush=True)
            del starts,model
        if stage=="dev":
            totals = {a:sum(r["hits"] for r in rows if r["arm"]==a) for a in arms}
            candidate = choose(totals)
            cm.save(OUT/"selection.json",dict(totals=totals,candidate=candidate))
            print("Selected",candidate,flush=True)
    assert len(rows)==(51 if candidate==BASE else 59)
    assert time.monotonic()<deadline and cfg==design()
    cm.save(OUT/"status.json",dict(design=key,rows=rows,at=cm.now(),done=True))
    print("Complete",len(rows),cm.now(),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    assert torch.cuda.is_available() and sys.flags.isolated and sys.flags.no_site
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
    elif sys.argv[1:]==["report"]:
        from experiments.ours_vs_lasso.report_fm_warmup import main
        main()
    else:
        raise SystemExit("Use test, freeze, run or report")
