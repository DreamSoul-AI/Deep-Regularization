"""Ordered paired experiment. No ranking adjustment, classifier, or support-based training."""
import copy
import csv
import math
import sys
import time
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))
    from experiments.ours_vs_lasso import fm_warmup_local as offline_guard

import numpy as np
import torch
from experiments.ours_vs_lasso import fm_basis as ref

ep, cm, flow = ref.parent, ref.cm, ref.flow
OUT = Path("results/studies/fm_priority_20261213")
PLAN = Path("docs/plans/PLAN_20261213_FM_PRIORITY.md")
TEST = Path("tests/ours_vs_lasso/test_fm_priority.py")
SEEDS = list(range(121381,121387))
STAGES = [["fm","late","budget"],["adaptive"],["weak","soft"]]
ARMS = sum(STAGES, [])
AMPLITUDE = .60
PREV = Path("results/studies/fm_basis_cont_20261213")
KEY = "b66662ec3049ce5e4cf1fa9bd6b5156853fb2eae39ce05d212c613843689319e"
REMOTE = "434a278698ab73973c3acc0992b5e2064d8a78ef"


def rates(kind, n=ep.Y_STEPS):
    if kind == "late":
        return torch.cat([torch.full((n//2,),.5),
                          .25*(1+torch.linspace(0,math.pi,n-n//2).cos())])
    if kind == "budget":
        return .5+.25*torch.linspace(0,math.pi,n).cos()
    if kind == "fm":
        return torch.full((n,),.5)
    raise ValueError(kind)


def masks():
    u = torch.rand(ep.Y_STEPS, ep.D, generator=torch.Generator().manual_seed(19))
    result = {}
    for arm in STAGES[0]:
        p = rates(arm)[:, None]
        result[arm] = (u > p).float() / (1-p)
    return result


def weak(x):
    space = ref.spatial(x, "soft")
    scale = x.new_tensor([AMPLITUDE,1,1,1,1,1,AMPLITUDE,1])
    return space * scale


class LearnableRBF(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.centers = torch.nn.Parameter(torch.tensor([-2.5,-1.5,-.65,0.,.65,1.5,2.5]))
        self.log_width = torch.nn.Parameter(torch.zeros(7))

    def forward(self, x):
        delta = x.unsqueeze(-1) - self.centers
        bumps = (-delta.square() / (.65 * self.log_width.exp())).exp()
        return torch.cat([bumps,x.unsqueeze(-1)],dim=-1)

    def snapshot(self):
        return torch.stack([self.centers, .65*self.log_width.exp()]).detach().cpu().numpy()


class OnDemand:
    """Match the existing segment's index_select interface without caching stale activations."""
    def __init__(self, x, mapping):
        self.x, self.mapping = x, mapping

    def index_select(self, dim, rows):
        assert dim == 0
        return self.mapping(self.x.index_select(dim, rows))


def train_adaptive(model, x, y, draws):
    basis = model.endpoint[0].rbf
    opt = torch.optim.AdamW(model.parameters(),lr=y.new_tensor(.001),weight_decay=.0001,
                            fused=True,capturable=True)
    rows, t, z = [draws[k] for k in ("rows","uniform","noise")]
    target = y[rows]
    noisy = torch.lerp(z, target, t)
    n = ep.Y_STEPS
    with patch.object(ep.parent,"OBSERVE",ep.STRIDE):
        ep.parent.train_segment(model,OnDemand(x,basis),target[:n],t[:n],noisy[:n],rows[:n],
                                opt,draws["masks"],lambda:None)
        after = basis.snapshot()
        basis.requires_grad_(False)
        opt.zero_grad(set_to_none=True)
        ep.parent.train_segment(model,basis(x),target[n:],t[n:],noisy[n:],rows[n:],
                                opt,None,lambda:None)
    assert np.array_equal(after,basis.snapshot()) and np.isfinite(after).all()
    for param in model.parameters():
        assert int(opt.state[param]["step"]) == (len(rows) if param.requires_grad else n)
    return after


def init(x, arm):
    torch.default_generator.manual_seed(0)
    model = flow.ConditionalLabelEndpoint(ep.D).to(x.device)
    if arm == "adaptive":
        # The existing X optimizer covers endpoint.parameters(), including this submodule.
        model.endpoint[0].rbf = LearnableRBF().to(x.device)
        with patch.object(flow,"spatial_basis",model.endpoint[0].rbf):
            flow.pretrain_x(model,x)
    else:
        flow.pretrain_x(model,x)
    return model


def endpoint(model):
    g = model.gate.detach().cpu().numpy()
    norm = model.column_norm().detach().cpu().numpy()
    w = model.endpoint[0].weight.detach().cpu().numpy()[:,:ep.D*32].reshape(-1,ep.D,32)
    np.testing.assert_allclose(norm,np.sqrt((w.astype(float)**2).sum((0,2))),rtol=2e-5,atol=1e-6)
    return dict(gate=g,norm=norm)


def run_one(arm, x, y, draws, all_masks, shared):
    if arm in STAGES[0]:
        model = copy.deepcopy(shared)
        ep.run_segments(model,x,y,dict(draws,masks=all_masks[arm]),lambda:None)
    elif arm == "adaptive":
        model = init(x,arm)
        before = model.endpoint[0].rbf.snapshot()
        after = train_adaptive(model,x,y,draws)
        assert not np.array_equal(before, after) and np.isfinite(before).all()
        return dict(endpoint(model), x_params=before, y_params=after)
    elif arm in STAGES[2]:
        fn = weak if arm=="weak" else lambda v:ref.spatial(v,"soft")
        with patch.object(flow,"spatial_basis",fn):
            model = init(x,arm)
            ep.run_segments(model,x,y,draws,lambda:None)
    else:
        raise ValueError(arm)
    return endpoint(model)


def fingerprint(model):
    return cm.digest({k:v.detach().cpu().numpy() for k,v in model.state_dict().items()})


def design():
    assert cm.sha(PREV/"status.json")==KEY
    old = cm.read(PREV/"status.json")
    assert old["done"] and old["design"] == cm.sha(PREV/"design.json")
    cfg = cm.read(PREV/"design.json")
    assert not set(SEEDS) & (set(cfg["dev"]+cfg["confirm"]) | set(ep.SEEDS))
    files = {f:v for f,v in cfg["files"].items() if f.endswith(".py")}
    for f in [Path(__file__),PLAN,TEST,PREV/"design.json",PREV/"status.json"]:
        files[str(f.resolve().relative_to(Path.cwd()))] = cm.sha(f)
    assert all(cm.sha(Path(f))==h for f,h in files.items())
    inputs = {}
    for seed in SEEDS:
        data,p = ep.sample(seed)
        inputs[str(seed)] = ref.digest_inputs(data["train"],p)
    raw = ep.schedule()
    m = masks()
    assert torch.equal(m["fm"],raw["masks"])
    schedule = cm.digest({k:v.numpy() for k,v in raw.items()})
    assert schedule==cfg["draws"] and cfg["torch"]==str(torch.__version__)
    return dict(seeds=SEEDS,stages=STAGES,files=files,inputs=inputs,schedule=schedule,
                masks={a:cm.digest(dict(m=v.numpy())) for a,v in m.items()},
                remote=REMOTE,steps=[flow.X_STEPS,ep.Y_STEPS,ep.S_STEPS],scale=AMPLITUDE,
                torch=str(torch.__version__),numpy=np.__version__,gpu=torch.cuda.get_device_name(),
                seconds=1800)


def measure(hits,base):
    diff = np.subtract(hits,base)
    w,t,l = (int((np.sign(diff)==i).sum()) for i in (1,0,-1))
    return dict(hits=sum(hits),gain=int(diff.sum()),wtl=[w,t,l],
                qualifies=bool(diff.sum()>=2 and w>l))


def recommend(hits):
    summary = {a:measure(hits[a],hits["fm"]) for a in ARMS}
    comparison = measure(hits["weak"],hits["soft"])
    candidates = [a for a in ("late","budget") if summary[a]["qualifies"]]
    if candidates:
        choice = max(candidates,key=lambda a:summary[a]["hits"])
    elif summary["adaptive"]["qualifies"]:
        choice = "adaptive"
    elif summary["weak"]["qualifies"] and comparison["qualifies"]:
        choice = "weak"
    elif summary["soft"]["qualifies"]:
        choice = "soft"
    else:
        choice = "fm"
    return dict(summary=summary,weak_over_soft=comparison,choice=choice)


def score(locked):
    rows, hits = [], {a:[] for a in ARMS}
    for seed in SEEDS:
        _,p = ep.sample(seed)
        for arm in ARMS:
            key = f"{seed}/{arm}"
            with np.load(OUT/(key+".npz")) as f:
                scores = abs(f["gate"]) * f["norm"]
            order = np.argsort(-scores,kind="stable")
            assert order[:ep.K].tolist()==locked[key]
            picked = p[order[:ep.K]]
            h = int((picked<ep.K).sum())
            hits[arm].append(h)
            rows.append(dict(seed=seed,arm=arm,hits=h,recall=h/ep.K,full=int(h==ep.K),
                             ring=int((picked<2).sum()),xor=int(((picked>=2)&(picked<4)).sum()),
                             sum_pair=int(((picked>=4)&(picked<6)).sum()),
                             columns=" ".join(map(str,picked))))
    with (OUT/"paired.csv").open("x",encoding="utf-8",newline="") as dst:
        writer = csv.DictWriter(dst,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = dict(recommend(hits),per_seed=hits)
    cm.save(OUT/"summary.json",result)
    print(result,flush=True)


def run():
    cfg = cm.read(OUT/"design.json")
    assert set(OUT.iterdir())=={OUT/"design.json"} and cfg==design()
    key = cm.sha(OUT/"design.json")
    with (OUT/"run.lock").open("x") as f:
        f.write(key)
    start = time.monotonic()
    draws = {k:v.cuda() for k,v in ep.schedule().items()}
    all_masks = {a:v.cuda() for a,v in masks().items()}
    picks, files, shared_hashes = {},{},{}
    def save(tag,done=False):
        elapsed = time.monotonic()-start
        assert elapsed<cfg["seconds"]
        cm.save(OUT/"status.json",dict(design=key,done=done,at=cm.now(),seconds=elapsed,
                                         count=len(picks),last=tag,files=files,shared=shared_hashes))
        print(cm.now(),tag,len(picks),round(elapsed,1),flush=True)
    for stage,arms in enumerate(STAGES):
        for seed in SEEDS:
            train,p = ep.sample(seed)
            assert ref.digest_inputs(train["train"],p)==cfg["inputs"][str(seed)]
            x,y = ep.tensors(train["train"],"cuda")
            del p,train
            (OUT/str(seed)).mkdir(exist_ok=True)
            shared = init(x,"fm") if stage==0 else None
            if shared is not None:
                shared_hashes[str(seed)] = fingerprint(shared)
            for arm in arms:
                keyname = f"{seed}/{arm}"
                assert keyname not in picks and time.monotonic()-start<cfg["seconds"]
                arrays = run_one(arm,x,y,draws,all_masks,shared)
                if shared is not None:
                    assert fingerprint(shared) == shared_hashes[str(seed)]
                name = keyname + ".npz"
                ep.warm.old.save_npz(OUT/name,arrays)
                files[name] = cm.sha(OUT/name)
                picks[keyname] = ref.ranking(arrays["gate"],arrays["norm"])
                save(keyname)
            del shared
    assert len(picks)==len(SEEDS)*len(ARMS)
    cm.save(OUT/"ranks.json",picks)
    files["ranks.json"] = cm.sha(OUT/"ranks.json")
    assert all(cm.sha(OUT/f)==v for f,v in files.items()) and cfg==design()
    score(cm.read(OUT/"ranks.json"))
    for f in ("paired.csv","summary.json"):
        files[f]=cm.sha(OUT/f)
    save("complete",True)


if __name__=="__main__":
    torch.set_num_threads(1)
    if sys.argv[1:]==["test"]:
        import pytest
        raise SystemExit(pytest.main(["-q","-p","no:cacheprovider",str(TEST),str(ref.TEST),str(ep.TEST)]))
    elif sys.argv[1:]==["freeze"]:
        cfg=design()
        OUT.mkdir()
        cm.save(OUT/"design.json",cfg)
        print(cm.sha(OUT/"design.json"))
    elif sys.argv[1:]==["run"]:
        with torch.cuda.stream(torch.cuda.Stream()):
            run()
    else:
        raise SystemExit("test | freeze | run")
