"""Frozen paired direct-label / conditional-denoising experiment on fresh XOR."""
import argparse
import csv
from io import StringIO
import msvcrt
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from sklearn.model_selection import KFold

if __package__:
    from . import conditional_flow as flow
    from . import flow_dimension_dag as common
else:
    import conditional_flow as flow
    import common

ROOT = Path.cwd()
OUT = ROOT / "results/studies/xor_label_objective_20261204_v1"
DIMS = (512, 1024, 2048)
SEEDS = (612041, 612042, 612043)
ARMS = ("direct", "denoise")


class DirectEndpoint(flow.ConditionalLabelEndpoint):
    def predict_from_basis(self, basis, y_t, t):
        condition = (basis * self.gate[:, None]).flatten(1)
        return self.endpoint(torch.cat((condition, self.time(t), torch.zeros_like(t)), dim=1))


def pretrain(x):
    torch.default_generator.manual_seed(0)
    model = flow.ConditionalLabelEndpoint(x.shape[1]).to(x.device)
    flow.pretrain_x(model, x)
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def train_arm(arm, x, y, start):
    cls = DirectEndpoint if arm == "direct" else flow.ConditionalLabelEndpoint
    model = cls(x.shape[1]).to(x.device)
    model.load_state_dict(start)
    lr = torch.tensor(.001, device=x.device) if x.is_cuda else .001
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.0001,
                            fused=x.is_cuda, capturable=x.is_cuda)
    paths = torch.Generator().manual_seed(17)
    masks = torch.rand(flow.WARMUP_STEPS, x.shape[1], generator=torch.Generator().manual_seed(19))
    masks = (masks > .5).to(device=x.device, dtype=x.dtype).div_(.5 + 1e-8)
    spatial = flow.spatial_basis(x)
    flow.fit_y_segment(model, spatial, y, opt, paths, flow.WARMUP_STEPS, masks=masks)
    z, dual = flow.fit_y_segment(model, spatial, y, opt, paths, flow.ADMM_STEPS, penalty=flow.PENALTIES["xor"])
    with torch.no_grad():
        scores = (model.gate.abs() * model.column_norm()).cpu()
    return dict(model={name: val.detach().cpu() for name, val in model.state_dict().items()},
                z=z.cpu(), dual=dual.cpu(), scores=scores)


def prepare():
    if (OUT / "freeze.json").exists():
        raise FileExistsError("Already frozen")
    for folder in ("inputs", "pretrain", "checkpoints", "folds"):
        (OUT / folder).mkdir(exist_ok=True)
    local = ROOT / "experiments/ours_vs_lasso"
    sources = {Path(__file__): "runner.py", local/"conditional_flow.py": "conditional_flow.py",
               local/"flow_dimension_dag.py": "common.py", common.GEN: "generator.py",
               ROOT/"docs/plans/PLAN_20261204_XOR_LABEL_OBJECTIVE.md": "PROTOCOL.md"}
    previous = common.read(common.OUT/"freeze.json")
    assert common.sha(local/"conditional_flow.py") == previous["files"]["numerical/conditional_flow.py"]
    assert common.sha(common.GEN) == previous["files"]["inputs/generator.py"]
    for source, filename in sources.items():
        shutil.copyfile(source, OUT/filename)
    sys.path.insert(0, str(OUT))
    import generator
    frozen = list(sources.values())
    jobs = []
    for seed in SEEDS:
        for dim in DIMS:
            np.random.seed(seed)
            x, _, y = generator.generate_dataset("xor", 1000, dim)
            x = 2*x - 1
            name = f"inputs/{dim}-{seed}.npz"
            assert set(np.unique(y)) == {0,1}
            np.savez(OUT/name, x=x, y=y)
            frozen.append(name)
            for fold, (train, test) in enumerate(KFold(6).split(x)):
                perm = np.random.permutation(dim)
                shuffled = np.random.default_rng(15).permutation(train)
                fit, reserved = shuffled[128:], shuffled[:128]
                assert len(fit) in (705, 706) and len(np.unique(np.r_[fit,reserved,test])) == 1000
                jobs.append(dict(id=f"{dim}-{seed}-{fold}", dim=dim, seed=seed, fold=fold,
                                 input=name, fit=fit.tolist(), reserved=reserved.tolist(),
                                 test=test.tolist(), perm=perm.tolist()))
    assert len({j["id"] for j in jobs}) == 54
    common.save(OUT/"jobs.json", jobs)
    frozen.append("jobs.json")
    common.save(OUT/"freeze.json", dict(files={p:common.sha(OUT/p) for p in frozen},
                created=common.now(), dims=DIMS, seeds=SEEDS, gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__), numpy=np.__version__, pairs=len(jobs)))


def checkpoint(path, payload):
    tmp = path.with_suffix(".partial")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def audit_arm(state, job):
    d = job["dim"]
    scores = state["scores"].numpy()
    model = state["model"]
    weights = model["endpoint.0.weight"][:,:32*d].numpy().reshape(128, d, 32)
    rebuilt = np.sqrt(np.einsum("ijk,ijk->j", weights, weights, dtype=np.float64)) * np.abs(model["gate"].numpy())
    np.testing.assert_allclose(rebuilt, scores, rtol=2e-5, atol=1e-6)
    assert all(torch.isfinite(t).all() for t in [*model.values(), state["scores"], state["z"], state["dual"]])
    perm = np.asarray(job["perm"])
    result = common.metrics(scores, np.flatnonzero(perm < 2))
    top = result["selected"]
    edge = scores[top[-1]]
    independent = set(np.argsort(-rebuilt, kind="stable")[:2])
    assert set(np.flatnonzero(scores > edge)) <= independent <= set(np.flatnonzero(scores >= edge))
    result["original"] = perm[top].tolist()
    assert sum(i < 2 for i in result["original"]) == result["hits"]
    return result


def evaluate(job, key):
    ident = job["id"]
    with np.load(OUT/job["input"]) as data:
        raw = np.ascontiguousarray(data["x"][job["fit"]][:,job["perm"]])
        x = torch.as_tensor(raw, device="cuda").float()
        y = 2*torch.as_tensor(data["y"][job["fit"]],device="cuda").reshape(-1,1).float()-1
    init = OUT/"pretrain"/(ident+".pt")
    if not init.exists():
        checkpoint(init, dict(model=pretrain(x), identity=ident, freeze=key))
    start = load(init)
    assert start["identity"] == ident and start["freeze"] == key
    shared = common.sha(init)
    both = {}
    for arm in ARMS:
        path = OUT/"checkpoints"/f"{ident}-{arm}.pt"
        if not path.exists():
            state = train_arm(arm, x, y, start["model"])
            state.update(identity=ident, arm=arm, shared=shared, freeze=key)
            checkpoint(path, state)
            del state
        state = load(path)
        assert (state["identity"],state["arm"],state["shared"],state["freeze"]) == (ident,arm,shared,key)
        both[arm] = dict(metrics=audit_arm(state, job), sha256=common.sha(path))
    return dict(identity=ident, freeze=key, shared=shared, dim=job["dim"], seed=job["seed"],
                fold=job["fold"], arms=both)


def report(rows):
    flat, groups = [], []
    for row in rows:
        a, b = [row["arms"][arm]["metrics"] for arm in ARMS]
        flat.append(dict(dim=row["dim"],seed=row["seed"],fold=row["fold"],
                         direct=a["hits"],denoise=b["hits"],delta_pp=50*(b["hits"]-a["hits"]),
                         direct_exact=int(a["hits"]==2),denoise_exact=int(b["hits"]==2),
                         direct_low=a["low"],direct_high=a["high"],denoise_low=b["low"],denoise_high=b["high"],
                         direct_original=a["original"],denoise_original=b["original"],
                         boundary_tie=a["boundary_tie"] or b["boundary_tie"]))
    for d in DIMS:
        for seed in (*SEEDS, "all"):
            subset = [v for v in flat if v["dim"]==d and (seed=="all" or seed==v["seed"])]
            if not subset:
                continue
            n=len(subset)
            a,b = [50*sum(v[m] for v in subset)/n for m in ARMS]
            ae,be = [sum(v[m+"_exact"] for v in subset) for m in ARMS]
            groups.append(dict(dim=d,seed=seed,n=n,direct_recall_pct=a,denoise_recall_pct=b,
                               delta_pp=b-a,direct_both=ae,denoise_both=be,delta_both=be-ae,
                               denoise_only=sum(v["denoise_exact"]>v["direct_exact"] for v in subset),
                               direct_only=sum(v["direct_exact"]>v["denoise_exact"] for v in subset),
                               tied_folds=sum(v["boundary_tie"] for v in subset)))
    for filename, records in [("paired_folds.csv",flat),("summary.csv",groups)]:
        s=StringIO()
        w=csv.DictWriter(s,fieldnames=list(records[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(records)
        common.atomic(OUT/filename,s.getvalue())
    lines=["# 高维 XOR 的标签目标配对对照","",f"已完成 {len(rows)}/54 对。差值为去噪减直接预测。","",
           "| 维度 | 数据种子 | 对数 | 直接 Recall@2 | 去噪 Recall@2 | 差（百分点） | 直接找齐 | 去噪找齐 | 净增折数 |",
           "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for v in groups:
        lines.append(f"| {v['dim']} | {v['seed']} | {v['n']} | {v['direct_recall_pct']:.2f}% | {v['denoise_recall_pct']:.2f}% | {v['delta_pp']:+.2f} | {v['direct_both']} | {v['denoise_both']} | {v['delta_both']:+d} |")
    lines.extend(["","[逐折命中及并列上下界](paired_folds.csv) · [分种子汇总和配对胜负](summary.csv) · [事前协议](PROTOCOL.md)"])
    common.atomic(OUT/"SUMMARY.md","\n".join(lines)+"\n")


def run():
    start = time.monotonic()
    frozen=common.read(OUT/"freeze.json")
    assert common.sha(Path(__file__)) == frozen["files"]["runner.py"]
    for p,h in frozen["files"].items():
        assert common.sha(OUT/p)==h,p
    assert (str(torch.__version__),torch.cuda.get_device_name())==(frozen["torch"],frozen["gpu"])
    torch.set_num_threads(1)
    key=common.sha(OUT/"freeze.json")
    rows=[]
    job=None
    try:
        for job in common.read(OUT/"jobs.json"):
            dest=OUT/"folds"/(job["id"]+".json")
            if not dest.exists():
                common.save(OUT/"status.json",dict(state="running",fold=job["id"],accepted=len(rows),
                            total=54,at=common.now(),pid=os.getpid(),freeze=key))
                row=evaluate(job,key)
                common.save(dest,row)
                print(common.now(),"accepted",job["id"],flush=True)
            row=common.read(dest)
            assert row["identity"]==job["id"] and row["freeze"]==key
            rows.append(row)
            report(rows)
        common.save(OUT/"status.json",dict(state="complete",accepted=len(rows),total=54,at=common.now(),
                    seconds=time.monotonic()-start,freeze=key))
    except BaseException as exc:
        common.save(OUT/"status.json",dict(state="stopped",fold=job["id"] if job else None, accepted=len(rows),
                    error=repr(exc),at=common.now(),freeze=key))
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","run"))
    action=parser.parse_args().action
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"study.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        if action=="prepare":
            prepare()
        else:
            run()
