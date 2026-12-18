"""Select one fixed refinement on archived development ranks, then make paired predictions."""
import contextlib
import io
import importlib.util
import sys
import time
from pathlib import Path

if __name__=="__main__":
    sys.path.insert(0,str(Path.cwd()))
    from experiments.ours_vs_lasso import fm_warmup_local as guard

import numpy as np
import scipy
import sklearn
import torch
from experiments.ours_vs_lasso import fm_early_stop as parent, pair_refinement as pf

cm,flow = parent.cm,parent.flow
OUT = Path("results/studies/fm_pair_update_20261213")
PLAN = Path("docs/plans/PLAN_20261213_FM_PAIR_UPDATE.md")
TEST = Path("tests/ours_vs_lasso/test_fm_pair_update.py")
SPECS = dict(dev=("ring+xor+sum",512,6,list(range(121321,121329))),
             primary=("ring+xor+sum",512,6,list(range(121341,121349))),
             transfer=("ring+xor",2048,4,list(range(121351,121355))))
PREVIOUS = "1bece8d7c4f4ecb388c0e74c77c1f372079ff5a94be06b1474dda456568a3927"


def case(group,seed):
    name,d,k,_ = SPECS[group]
    gen = importlib.util.spec_from_file_location("benchmark",cm.GEN)
    module = importlib.util.module_from_spec(gen)
    gen.loader.exec_module(module)
    np.random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        x,_,y = module.generate_dataset(name,1000,d)
    p = np.random.permutation(d)
    ids = parent.split()["train"]
    return dict(x=np.ascontiguousarray(2*x[ids][:,p]-1,dtype=np.float32),
                y=(2*y[ids,None]-1).astype(np.float32),idx=ids), p


def schedule(d):
    draws,_ = parent.parent.schedule(705,d,"cpu",9000,3000)
    ix = parent.warm.indices(1500,"cpu")
    return {k:(v[:1500] if k=="masks" else v[ix]) for k,v in draws.items()}


def digest(data):
    return cm.digest({k:v.numpy() for k,v in data.items()})


def design():
    assert cm.sha(parent.OUT/"status.json")==PREVIOUS
    hist = cm.read(parent.OUT/"status.json")
    assert hist["done"] and hist["design"]==cm.sha(parent.OUT/"design.json")
    old = cm.read(parent.OUT/"design.json")
    files = dict(old["files"])
    for file in [Path(__file__),Path(pf.__file__),PLAN,TEST,parent.OUT/"status.json"]:
        rel = file.resolve().relative_to(Path.cwd())
        files[str(rel)] = cm.sha(file)
    for seed in SPECS["dev"][3]:
        name = str(seed)+"/step_7500.npz"
        files[str(parent.OUT/name)] = hist["files"][name]
    assert all(cm.sha(Path(path))==h for path,h in files.items())
    inputs = {}
    for group,(name,d,k,seeds) in SPECS.items():
        for seed in seeds:
            train,p = case(group,seed)
            h = dict(train=cm.digest(train),perm=cm.digest(dict(p=p)))
            if group=="dev":
                assert all(old["inputs"][str(seed)][a]==b for a,b in h.items())
            inputs[str(seed)] = h
    schedules = {str(d):digest(schedule(d)) for d in (512,2048)}
    assert schedules["512"]==old["schedule"]
    return dict(files=files,inputs=inputs,draws=schedules,variants=list(pf.VARIANTS),specs={k:list(v) for k,v in SPECS.items()},
                gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),numpy=np.__version__,
                scipy=scipy.__version__,sklearn=sklearn.__version__,seconds=1800)


def new_fit(train,draws):
    x,y = parent.tensors(train,"cuda")
    d = x.shape[1]
    torch.default_generator.manual_seed(0)
    model = flow.ConditionalLabelEndpoint(d).cuda()
    flow.pretrain_x(model,x)
    parent.run_segments(model,x,y,draws,lambda:None)
    w = model.endpoint[0].weight.detach().cpu().numpy()[:,:d*32].reshape(-1,d,32)
    norm = model.column_norm().detach().cpu().numpy()
    np.testing.assert_allclose(norm,np.sqrt((w.astype(float)**2).sum((0,2))),rtol=2e-5,atol=1e-6)
    return dict(gate=model.gate.detach().cpu().numpy(),norm=norm)


def select(results):
    dev = [r for r in results if r["group"]=="dev"]
    scores = {m:sum(r["hits"] for r in dev if r["method"]==m) for m in ("fm",)+pf.VARIANTS}
    eligible = [m for m in pf.VARIANTS if scores[m]>=scores["fm"]+2 and
                sum(int(np.sign(r["gain"])) for r in dev if r["method"]==m)>0]
    return dict(totals=scores,candidate=max(eligible,key=scores.get,default=None))


def run():
    cfg = cm.read(OUT/"design.json")
    assert set(OUT.iterdir())=={OUT/"design.json"} and cfg==design()
    key = cm.sha(OUT/"design.json")
    with (OUT/"run.lock").open("x") as f:
        f.write(key)
    deadline = time.monotonic()+cfg["seconds"]
    result,files = [],{}
    winner = None
    for group,(task,d,k,seeds) in SPECS.items():
        dev = group=="dev"
        if not dev and winner is None:
            break
        methods = pf.VARIANTS if dev else (winner,)
        cpu_draws = schedule(d)
        assert digest(cpu_draws)==cfg["draws"][str(d)]
        draws = {n:a.cuda() for n,a in cpu_draws.items()}
        locks = {}
        for seed in seeds:
            assert time.monotonic()<deadline
            train,p = case(group,seed)
            assert dict(train=cm.digest(train),perm=cm.digest(dict(p=p)))==cfg["inputs"][str(seed)]
            directory = OUT/str(seed)
            directory.mkdir()
            if dev:
                with np.load(parent.OUT/str(seed)/"step_7500.npz") as old:
                    arrays = {n:old[n] for n in ("gate","norm")}
            else:
                arrays = new_fit(train,draws)
                parent.warm.old.save_npz(directory/"fm.npz",arrays)
                files[f"{seed}/fm.npz"] = cm.sha(directory/"fm.npz")
            score = abs(arrays["gate"])*arrays["norm"]
            picks = {"fm":np.argsort(-score,kind="stable")[:k].tolist()}
            records = {}
            for m in methods:
                then = time.perf_counter()
                picks[m],records[m] = pf.refine_topk(train["x"],train["y"],score,k,m,device="cuda")
                records[m]["seconds"] = time.perf_counter()-then
            cm.save(directory/"picks.json",dict(seed=seed,group=group,selection=picks,details=records))
            files[f"{seed}/picks.json"] = cm.sha(directory/"picks.json")
            locks[seed] = (p,picks)
            print(cm.now(),group,seed,"locked",flush=True)
            cm.save(OUT/"status.json",dict(design=key,at=cm.now(),done=False,files=files))
        for seed,(p,picks) in locks.items():
            base = int((p[picks["fm"]]<k).sum())
            for m,cols in picks.items():
                original = p[cols]
                hit = int((original<k).sum())
                result.append(dict(group=group,seed=seed,method=m,hits=hit,k=k,gain=hit-base,
                                   exact=int(hit==k),ring=int((original<2).sum()),
                                   xor=int(((original>=2)&(original<4)).sum()),
                                   sum_pair=int(((original>=4)&(original<k)).sum()),
                                   columns=original.tolist()))
        if dev:
            decision = select(result)
            cm.save(OUT/"selection.json",decision)
            files["selection.json"] = cm.sha(OUT/"selection.json")
            winner = decision["candidate"]
            print("Developer sample",decision,flush=True)
    cm.save(OUT/"readouts.json",result)
    files["readouts.json"] = cm.sha(OUT/"readouts.json")
    assert time.monotonic()<deadline and cfg==design()
    cm.save(OUT/"status.json",dict(design=key,at=cm.now(),done=True,files=files))
    print(cm.now(),"finished",len(result),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    if sys.argv[1:]==["test"]:
        import pytest
        raise SystemExit(pytest.main(["-q","-p","no:cacheprovider",str(TEST)]))
    elif sys.argv[1:]==["freeze"]:
        cfg=design()
        OUT.mkdir()
        cm.save(OUT/"design.json",cfg)
        print("Frozen",cm.sha(OUT/"design.json"))
    elif sys.argv[1:]==["run"]:
        with torch.cuda.stream(torch.cuda.Stream()):
            run()
    else:
        raise SystemExit("Use test, freeze or run")
