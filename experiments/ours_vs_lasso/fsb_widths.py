"""Extend only the two missing FSB selectors, retaining their frozen workers."""
import sys
import os
import time
import subprocess
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
    os.environ[key] = "1"
os.environ.update(CUDA_VISIBLE_DEVICES="-1", TF_USE_LEGACY_KERAS="1", TF_CPP_MIN_LOG_LEVEL="2")
import numpy as np
import fsb_panel as p

if not __debug__:
    raise RuntimeError("audit checks require assertions")
action, src, method = sys.argv[1:4]
assert method in ("cae", "cgdfs")
if method == "cae":
    import fsb_cae as m
else:
    import fsb_cgdfs as m
    m.torch.set_num_threads(1)

original = m.design
archived = m.OUT
plan = p.ROOT / "docs/plans/PLAN_20261217_FSB_WIDTHS.md"
script = Path(__file__).resolve()
widths = p.WIDTHS[1:]


def configure(d):
    assert d in widths
    out = p.STUDIES / f"fsb_{method}_{d}_20261217"
    m.OUT, m.LOCK = out, out / "design.json"

    def design():
        ref = original()
        assert ref == p.read(archived / "design.json")
        assert p.sha(archived / "design.json") == p.read(archived / "start.json")["design"]
        data = p.panel()
        folds = {f"{task}-{d}-{i}": data[f"{task}-{d}-{i}"] for task in p.TASKS for i in range(6)}
        assert len(folds) == 24 and folds.keys().isdisjoint(ref["inputs"])
        for name, rec in folds.items():
            assert rec["info"]["d"] == d
            p.unpack(name, rec)
        if method == "cae":
            groups = {}
            for i in range(6):
                a, b = f"xor-{d}-{i}", f"ring-{d}-{i}"
                assert folds[a]["info"]["x"] == folds[b]["info"]["x"]
                x,y = (p.unpack(n,folds[n])[0] for n in (a,b))
                assert x.dtype == y.dtype and x.tobytes() == y.tobytes()
                groups[a] = [a,b]
            groups.update({n:[n] for n, r in folds.items() if r["info"]["k"] > 2})
            assert len(groups) == 18 and sorted(sum(groups.values(), [])) == sorted(folds)
            ref["groups"] = groups
        ref.update(inputs=folds, workers=4 if method == "cae" else 6, seconds=86400)
        for f in (plan, script, archived / "design.json"):
            ref["sources"][str(f.relative_to(p.ROOT))] = p.sha(f)
        return ref
    m.design = design
    return out


def execute(d):
    root = configure(d)
    fixed = p.read(m.LOCK)
    assert fixed == m.design()
    raw = root / "raw"
    raw.mkdir()
    start = time.time()
    p.save(root / "start.json", dict(time=start,design=p.sha(m.LOCK)))
    jobs = []
    try:
        for i in range(fixed["workers"]):
            cmd = [sys.executable,"-B","-u",str(script),"worker",src,method,str(d),str(i)]
            jobs.append(subprocess.Popen(cmd))
        while any(j.poll() is None for j in jobs):
            assert all(j.poll() in (None,0) for j in jobs), [j.poll() for j in jobs]
            assert time.time()-start < fixed["seconds"]
            time.sleep(2)
    finally:
        for j in jobs:
            if j.poll() is None:
                j.kill()
                j.wait()
    codes = [j.wait() for j in jobs]
    assert not any(codes) and fixed == m.design()
    files = {}
    for name in fixed.get("groups", fixed["inputs"]):
        f = raw / (name+".json")
        record = p.read(f)
        assert record["sha"] == p.sha(f.with_suffix(".npz"))
        assert record["input"] == fixed["inputs"][name]["sha"]
        if method == "cae":
            assert record["log"] == p.sha(f.with_suffix(".csv"))
        files[name] = p.sha(f)
    assert set(files) == {f.stem for f in raw.glob("*.start")}
    p.save(root/"done.json",dict(end=time.time(),records=files,codes=codes))
    print(method,d,"closed",len(files),flush=True)


if action == "worker":
    configure(int(sys.argv[4]))
    m.worker(int(sys.argv[5]))
elif action == "check":
    for d in widths:
        assert not configure(d).exists()
        print(method,d,len(m.design()["inputs"]),flush=True)
    if method == "cae":
        cae,tf = m.libraries()
        assert cae.StopperCallback().mean_max_target == .998
        m.estimator(cae,tf,6,2048)
    else:
        rng=np.random.default_rng(8)
        c=m.settings(2)
        c.pool.size=12
        c.invariance_guidance.bootstrap_repetitions=2
        state=m.select(rng.normal(size=(150,8)).astype("f4"),rng.integers(0,2,150),c)
        assert state["masks"].shape == (10,8)
    print("check passed",method)
elif action == "freeze":
    for d in widths:
        folder=configure(d)
        obj=m.design()
        folder.mkdir()
        p.save(m.LOCK,obj)
        print(d,p.sha(m.LOCK))
elif action == "run":
    for d in widths:
        execute(d)
else:
    raise ValueError(action)
