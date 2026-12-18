"""Frozen, serial MLP comparison. Score top-K only after all endpoints are locked."""
import argparse
import hashlib
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from . import fm_xor_schedules as sch

old, ref, flow, ROOT = sch.old, sch.ref, sch.flow, sch.ROOT
OUT = ROOT/"results/studies/fm_mlp_alignment_20261213"
PLAN = ROOT/"docs/plans/PLAN_20261213_FM_MLP_ALIGNMENT.md"
TEST = ROOT/"tests/ours_vs_lasso/test_fm_mlp_alignment.py"
SOURCE = "434a278698ab73973c3acc0992b5e2064d8a78ef"
DATA_SHA = [
    "3ac6aa675bb817fc477fccb718f6a4637876f711ea89e4b91cd37101da6e29c1",
    "2fc5a463e8951b1dbbe12c4030e0633436ba7557cf99057b764f0af12f8d3e89",
    "5df8eab6426ac0413f338853e39785d72380805a9268c5cabd78a17f6ec7bf20",
    "e1a56609f53bcb8206d04c3b8bfa9d0cd2f5a262d5b24ecf4ad6588da86d3737",
    "3af553029dd95122683024c4add8127f2ff55f47590a4490d7f4e144040c70a4",
    "b6832a496eb9c52043c2b52ad86664b5ba9e0a719aea66385f30bd8e2e6efdd5"
]
SPLIT_SHA = [
    "83ee5693c3ec0c36145b0b6f2d1ce28ef70eca5cc6d8145c4b84a49585105282",
    "8bb737542e91334fe3fabfbf596bf94cf101baa07388c29cb3823b8d0b38b15f"
]
SPECS = {
    "match": (1024, 2, [(s,f) for s in (7,8,9) for f in (0,1)], ["local","constant","cpu","reset"]),
    "admm": (1024, 2, [(s,0) for s in range(121531,121537)], ["dense","fixed","linear"]),
    "six": (512, 6, [(s,0) for s in range(121541,121547)], ["p2","p0"]),
    "four": (512, 4, [(s,0) for s in range(121551,121557)], ["p2","p0"]),
    "two": (1024, 2, [(s,0) for s in range(121561,121567)], ["p2","p0"]),
}


def generate(group, seed, fold):
    dim, k, _, _ = SPECS[group]
    anchor = group in ("match","admm")
    r = np.random.RandomState(seed)
    a = r.rand(1000, 512 if anchor else dim)
    if k == 2:
        y = (a[:,0]-.5)*(.5-a[:,1]) >= 0
    else:
        ring = np.abs(np.sqrt((a[:,0]-.5)**2+(a[:,1]-.5)**2)-.35)
        prod = (a[:,2]-.5)*(.5-a[:,3])
        if k == 4:
            y = (ring <= .0704) | (prod >= .0337)
        else:
            y = ((ring <= .0479) | (prod >= .0598) |
                 (a[:,4]+a[:,5]+r.normal(0,.2,len(a)) >= 1.4074))
    r.rand(*a.shape)  # Preserve the benchmark's unused knockoff draw.
    if anchor:
        extra = np.random.default_rng(np.random.SeedSequence([seed,512,0]))
        a = np.column_stack((a,extra.random((1000,512))))
    x = 2*a-1
    test = np.array_split(np.arange(1000),6)[fold]
    training = np.setdiff1d(np.arange(1000),test)
    for _ in range(fold+1):
        # The published Windows runs hashed int32 column IDs and int64 row IDs.
        perm = r.permutation(dim).astype(np.int32)
    order = np.random.default_rng(15).permutation(training)
    dev, idx = order[:128],order[128:]
    assert len(idx)==705 and not np.intersect1d(idx,np.r_[dev,test]).size
    data = dict(x=np.ascontiguousarray(x[idx][:,perm],dtype="f4"),
                y=np.where(y[idx,None],1.,-1.).astype("f4"), idx=idx)
    fp = dict(data=ref.digest(dict(x=x,y=y.astype(np.int64),train=training,test=test,
                                   permutation=perm,support=np.flatnonzero(perm < k))),
              split=ref.digest(dict(train=idx,dev=dev)),train=ref.digest(data),
              permutation=ref.digest(dict(p=perm)))
    if group=="match":
        assert fp["data"]==DATA_SHA[2*(seed-7)+fold] and fp["split"]==SPLIT_SHA[fold],fp
    return data,perm,fp


def space_p0(x, base=flow.spatial_basis):
    spatial = base(x)
    r = x.abs()
    a = .8*(torch.sigmoid(32*(r-.5))-.5)
    b = 1.65*(torch.sigmoid(32*(r-.75))-.25)
    return torch.cat([(a*.6)[...,None],spatial[...,1:6],(b*.6)[...,None],spatial[...,7:]],-1)


def draws(dim, reset=False):
    if not reset:
        return ref.schedule(705,dim,3000,6000,256)
    gen = torch.Generator().manual_seed(77)
    rows = torch.empty(6000,256,dtype=torch.long)
    t = torch.empty(6000,256,1)
    noise = torch.empty_like(t)
    for i in range(6000):
        rows[i] = torch.randint(705,(256,),generator=gen)
        t[i] = torch.rand(256,1,generator=gen)
        noise[i] = torch.randn(256,1,generator=gen)
    return dict(rows=rows,uniform=t,noise=noise)


def mask(raw, dim, p2):
    assert raw["u"].size(1)==dim
    return ref.mask(raw["u"],1500 if p2 else 3000,"cosine" if p2 else "fixed")


def pretrain(model, x, arm):
    if arm=="p0":
        # Both clean X and the noisy X pretraining inputs use the same basis.
        basis = flow.spatial_basis
        def alternate(v):
            return space_p0(v, basis)
        with patch.object(flow,"spatial_basis",alternate):
            flow.pretrain_x(model,x)
    elif arm in ("constant","cpu"):
        constant_x(model,x,arm=="cpu")
    else:
        flow.pretrain_x(model,x)


def constant_x(model,x,on_cpu,steps=1500,cosine=False):
    model.gate.requires_grad_(False)
    head = model.endpoint[-1]
    saved = model.endpoint[0].weight[:,-1].detach().clone()
    device = torch.device("cpu") if on_cpu else x.device
    if on_cpu:
        torch.default_generator.manual_seed(30)
    else:
        torch.cuda.default_generators[x.device.index].manual_seed(30)
    model.endpoint[-1] = nn.Linear(head.in_features,x.shape[1],device=device).to(x)
    opt = torch.optim.AdamW(model.endpoint.parameters(),lr=.001,weight_decay=.0001,fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00003) if cosine else None
    rng = torch.Generator(device=x.device).manual_seed(71)
    variance = x.var(unbiased=False)
    for _ in range(steps):
        idx = torch.randint(len(x),(flow.BATCH,),device=x.device,generator=rng)
        target = x[idx]
        t = torch.rand(len(target),1,device=x.device,generator=rng)
        noise = torch.randn(target.shape,device=x.device,generator=rng)
        xt = torch.lerp(noise,target,t)
        std = (variance*t.square()+(1-t).square()).sqrt()
        skip = variance*t*xt/std.square()
        basis = flow.basis32(flow.spatial_basis(xt),t).flatten(1)
        correction = model.endpoint(torch.cat((basis,model.time(t),torch.zeros_like(t)),dim=1))
        loss = (skip+(1-t)*correction/std-target).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if sched:
            sched.step()
    if not torch.isfinite(loss):
        raise FloatingPointError("pretrain")
    with torch.no_grad():
        model.endpoint[0].weight[:,-1].copy_(saved)
    model.endpoint[-1] = head
    model.gate.requires_grad_(True)


def design():
    sources = [Path(m.__file__) for m in [sch,old,old.parent,ref,flow]]+[Path(__file__),PLAN,TEST]
    files = {p.relative_to(ROOT).as_posix():hashlib.sha256(
        p.read_bytes().replace(b"\r\n",b"\n")).hexdigest() for p in sources}
    cases,streams,initial = {},{},{}
    for dim in (512,1024):
        raw = draws(dim)
        streams[str(dim)] = dict(raw=ref.digest(raw),masks=old.hashes(
            {str(b):mask(raw,dim,b) for b in [False,True]}))
        initial[str(dim)] = ref.digest(ref.build("mlp",dim).state_dict())
    streams["reset"] = ref.digest(draws(1024,True))
    for tag,(dim,k,group,arms) in SPECS.items():
        for seed,fold in group:
            key = f"{tag}-{seed}-{fold}"
            cases[key] = dict(tag=tag,d=dim,k=k,seed=seed,fold=fold,arms=arms,
                              hashes=generate(tag,seed,fold)[-1])
    assert len(set(c["hashes"]["train"] for c in cases.values()))==30
    assert sum(len(c["arms"]) for c in cases.values())==78
    assert flow.X_STEPS==1500 and flow.ADMM_STEPS==6000 and flow.BATCH==256
    assert flow.RHO==.03 and flow.PROX_INTERVAL==32 and old.C==.021935347467660904
    return dict(cases=cases,streams=streams,init=initial,files=files,reference=SOURCE,
                seconds=3600,x=1500,warm=[3000,1500],post=6000,rho=flow.RHO,c=old.C,
                batch=256,lr=.001,decay=.0001,torch=str(torch.__version__),
                gpu=torch.cuda.get_device_name(),numpy=np.__version__)


def readout(model,k):
    g = model.gate.detach().cpu().numpy().copy()
    n = model.column_norm().detach().cpu().numpy().copy()
    scores = np.abs(g)*n
    assert np.isfinite(scores).all()
    top = np.argsort(-scores,kind="stable")
    return g,n,top[:k].tolist(),bool(scores[top[k-1]]>scores[top[k]])


def unpenalized(model,opt,space,post,callback,observe=1500):
    # The existing unpenalized Y loop with a unit mask. AdamW stays continuous.
    for sl in (slice(None,observe),slice(observe,None)):
        args = tuple(x[sl] for x in post)
        ones = space.new_ones(len(args[0]),space.size(1))
        old.parent.segment(model,space,*args,opt,ones,None,None,None)
        if sl.start is None:
            callback(model,opt,None,None)

def run(out):
    cfg = ref.read(out/"design.json")
    assert set(out.iterdir())=={out/"design.json"} and cfg==design()
    token = ref.sha(out/"design.json")
    with (out/"run.lock").open("x",encoding="ascii") as f:
        f.write(token)
    start = time.monotonic()
    state = dict(token=token,files={},picks={},shared={},x={},count=0,done=False)

    def note(last):
        state.update(last=last,seconds=round(time.monotonic()-start,2))
        if state["seconds"]>cfg["seconds"]:
            raise TimeoutError(last)
        ref.save(out/"status.json",state)
        print(state["count"],last,state["seconds"],flush=True)

    def snapshot(name,m,o=None):
        values = dict(model=m.state_dict())
        tensors = list(values["model"].values())
        if o is not None:
            values["optimizer"] = o.state_dict()
            tensors += [v for s in o.state.values() for v in s.values() if torch.is_tensor(v)]
        if not torch.stack([v.isfinite().all() for v in tensors]).all():
            raise FloatingPointError(name)
        with (out/name).open("xb") as f:
            torch.save(values,f)
        state["files"][name] = ref.sha(out/name)

    def gpu(raw):
        return {k:v.cuda() for k,v in raw.items()}

    note("start")
    groups = {}
    for d in (512,1024):
        raw = draws(d)
        assert ref.digest(raw)==cfg["streams"][str(d)]["raw"]
        groups[d] = gpu(raw)
    reset = draws(1024,True)
    assert ref.digest(reset)==cfg["streams"]["reset"]
    reset = gpu(reset)
    for case,rule in cfg["cases"].items():
        tag,d,k = rule["tag"],rule["d"],rule["k"]
        data,_,fp = generate(tag,rule["seed"],rule["fold"])
        assert fp==rule["hashes"]
        (out/case).mkdir()
        x,y = (torch.from_numpy(data[name]).cuda() for name in ("x","y"))
        raw = groups[d]
        is_p2 = tag in ("six","four","two")
        # Construct on CPU to preserve the exact frozen probabilities.
        masks = mask(dict(u=raw["u"].cpu()),d,is_p2)
        assert ref.digest(dict(m=masks))==cfg["streams"][str(d)]["masks"][str(is_p2)]
        masks = masks.cuda()
        batch = old.paths(y,raw)
        ordinary = tuple(v[3000:] for v in batch)
        for arm in rule["arms"]:
            key = f"{case}/{arm}"
            note(key)
            space = space_p0(x) if arm=="p0" else flow.spatial_basis(x)
            source = "cpu" if arm=="reset" else "dense" if tag=="admm" else arm
            path = f"{case}/{source}.pt"
            base = ref.build("mlp",d)
            assert ref.digest(base.state_dict())==cfg["init"][str(d)]
            base.cuda()
            if arm==source:
                pretrain(base,x,arm)
                assert base.gate.eq(1).all()
                state["x"][key] = ref.digest(base.state_dict())
                model,opt = old.warmup(base,space,batch,masks,"p2")
                snapshot(path,model,opt)
                del model,opt
            assert ref.sha(out/path)==state["files"][path]
            state["shared"][key]=state["files"][path]
            payload = torch.load(out/path,map_location="cuda",weights_only=True)
            model,opt = old.restore(base,payload,"p2")
            del payload,base
            stats = [readout(model,k)]
            post = old.paths(y,reset) if arm=="reset" else ordinary
            assert len(post[0])==6000

            def observe(m,o,z,u):
                assert all(int(o.state[p]["step"])==len(masks)+1500 for p in m.parameters())
                stats.append(readout(m,k))

            if arm=="dense":
                unpenalized(model,opt,space,post,observe)
            else:
                sch.sparse(model,opt,space,post,"linear" if arm=="linear" else "fixed",observe)
            assert all(int(opt.state[p]["step"])==len(masks)+6000 for p in model.parameters())
            stats.append(readout(model,k))
            assert len(stats)==3 and stats[-1][-1]
            snapshot(key+"-end.pt",model)
            name = key+".npz"
            with (out/name).open("xb") as f:
                np.savez_compressed(f,gate=np.stack([v[0] for v in stats]),
                                    norm=np.stack([v[1] for v in stats]))
            state["files"][name] = ref.sha(out/name)
            state["picks"][key] = stats[-1][2]
            state["count"]+=1
            del model,opt
            note("locked/"+key)
    assert len(state["x"])==60 and state["count"]==len(state["picks"])==78
    assert len(state["files"])==216 and token==ref.sha(out/"design.json") and design()==cfg
    assert all(ref.sha(out/f)==h for f,h in state["files"].items())
    ref.save(out/"locked.json",state["picks"])
    state["files"]["locked.json"]=ref.sha(out/"locked.json")
    state["done"]=True
    note("complete")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["freeze","run"])
    parser.add_argument("--out",type=Path,default=OUT)
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.action=="freeze":
        cfg=design()
        args.out.mkdir(parents=True,exist_ok=False)
        ref.save(args.out/"design.json",cfg)
        print("Frozen",ref.sha(args.out/"design.json"))
    else:
        with torch.cuda.stream(torch.cuda.Stream()):
            run(args.out)
