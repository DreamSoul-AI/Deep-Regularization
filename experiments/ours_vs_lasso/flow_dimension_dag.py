"""Freeze, execute and audit the December 4 dimension/DAG ranking extension."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime
import hashlib
import importlib.util
import json
import msvcrt
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch
import numpy as np
from sklearn.model_selection import KFold

ROOT = Path.cwd()
OUT = ROOT / "results/studies/flow_dimension_dag_20261204_v1"
PLAN = ROOT / "docs/plans/PLAN_20261204_FLOW_DIMENSION_DAG.md"
SOURCE = ROOT / "experiments/ours_vs_lasso"
GEN = ROOT / "Feature-Selection-Benchmark/src/data.py"
DAG = ROOT / "Feature-Selection-Benchmark/data/dag.npz"
DAG_SHA = "ac259bc3f0941d4c490ba420e31ff7ab443d9a3d5ef983d6d5f541da19858427"
OLD = "439bbb90a5f05a7f43e836105b49d345607524aa"
MAO = "c81c8278cef008530ecb55c168d87517e0dc81e6"
TASKS = {"xor": 2, "ring": 2, "ring+xor": 4, "ring+xor+sum": 6}
C_XOR, C_RING = .021935347467660904, .020435508340597153


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2 ** 20), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(arrays):
    h = hashlib.sha256()
    for name, array in sorted(arrays.items()):
        h.update(repr((name, array.shape, array.dtype.str)).encode("ascii"))
        h.update(np.ascontiguousarray(array).tobytes())
    return h.hexdigest()


def atomic(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def save(path, obj):
    atomic(path, json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n")


def read(path):
    return json.loads(path.read_bytes())


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def gitfile(ref, path):
    return subprocess.check_output(["git", "show", ref + ":" + path], cwd=ROOT)


def metrics(scores, support):
    order = np.argsort(-scores, kind="stable")
    k = len(support)
    edge = scores[order[k - 1]]
    truth = set(support)
    above = set(np.flatnonzero(scores > edge))
    tied = set(np.flatnonzero(scores == edge))
    slots = k - len(above)
    fixed = len(truth & above)
    low = fixed + max(0, slots - len(tied - truth))
    high = fixed + min(slots, len(tied & truth))
    selected = order[:k].tolist()
    return dict(k=k, selected=selected, hits=len(truth.intersection(selected)), low=low, high=high,
                boundary_tie=bool(len(tied) > slots))


def prepare():
    if (OUT / "freeze.json").exists():
        raise FileExistsError("Study already frozen")
    assert sha(DAG) == DAG_SHA
    for directory in ("inputs", "numerical", "checkpoints", "folds"):
        (OUT / directory).mkdir(parents=True, exist_ok=True)
    frozen = []
    for source, name in [(SOURCE / "current_method.py", "numerical/current_method.py"),
                         (SOURCE / "conditional_flow.py", "numerical/conditional_flow.py"),
                         (GEN, "inputs/generator.py"), (Path(__file__), "runner.py"), (PLAN, "PROTOCOL.md")]:
        shutil.copyfile(source, OUT / name)
        frozen.append(name)
    spec = importlib.util.spec_from_file_location("benchmark_data", GEN)
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    prior = {}
    for filename in ("results.jsonl", "highdim/results.jsonl"):
        raw = gitfile(OLD, "docs/ours-vs-lasso/current-dropout/" + filename)
        for row in map(json.loads, raw.splitlines()):
            prior[row["dimension"], row["task"], row["fold"]] = row["case_sha256"]
    path = "docs/研究记录 Research Record/20261203-flow-backbone-matched/summary.json"
    raw = gitfile(MAO, path)
    reference = [r for r in json.loads(raw)["rows"] if r["recipe"] == "mlp_50"]
    assert {(r["task"], r["seed"], r["fold"]) for r in reference} == {
        (t, s, f) for t in ("xor", "ring") for s in (7, 8, 9) for f in range(6)}
    for r in reference:
        scores = np.asarray(r["scores"])
        assert scores.shape == (512,) and np.isfinite(scores).all()
        m = metrics(scores, [0, 1])
        assert m["low"] == m["high"] == r["hits"] == 2
    save(OUT / "reference.json", dict(commit=MAO, file=path, sha256=hashlib.sha256(raw).hexdigest(), rows=reference))
    frozen.append("reference.json")
    cases = [(d, t) for d in (128, 256, 512, 1024, 2048) for t in TASKS
             if not (d == 512 and t in ("xor", "ring"))] + [(2000, "dag")]
    jobs = []
    for d, task in cases:
        if task == "dag":
            with np.load(DAG, allow_pickle=False) as data:
                x, y = data["X"].astype(np.float32), data["y"]
                assert int(data["k"]) == 7 and int(data["k2"]) == 81
            perm = np.random.default_rng(208609610 + 709).permutation(d)
            supports = {"chain": 7, "chain_fork": 81}
        else:
            np.random.seed(0)
            x, _, y = generator.generate_dataset(task, 1000, d)
            x = 2 * x - 1
            supports = {task: TASKS[task]}
        assert x.shape == (1000, d) and set(np.unique(y)) == {0, 1}
        filename = f"inputs/{d}-{task}.npz"
        np.savez(OUT / filename, x=2*x-1 if task == "dag" else x, y=y)
        frozen.append(filename)
        for fold, (train, test) in enumerate(KFold(6).split(x)):
            if task != "dag":
                perm = np.random.permutation(d)
            case_hash = digest(dict(x=x, y=y, train=train, test=test, permutation=perm))
            if d != 256:
                assert case_hash == prior[d, task, fold], (d, task, fold)
            shuffled = np.random.default_rng(15).permutation(train)
            fit, reserved = shuffled[128:], shuffled[:128]
            assert len(np.unique(np.r_[fit, reserved, test])) == 1000 and len(fit) in (705, 706)
            jobs.append(dict(id=f"{d}-{task}-{fold}", d=d, task=task, fold=fold, input=filename,
                             fit=fit.tolist(), reserved=reserved.tolist(), test=test.tolist(), perm=perm.tolist(),
                             truth={key: np.flatnonzero(perm < k).tolist() for key, k in supports.items()},
                             case_sha256=case_hash, penalty=C_RING if task == "ring" else C_XOR))
    assert len(jobs) == len({j["id"] for j in jobs}) == 114
    # Sample actual per-fold runtime at each size early; outcome-independent order.
    first = ["128-xor-0", "2000-dag-0", "2048-xor-0", "256-xor-0", "512-ring+xor-0", "1024-xor-0"]
    jobs.sort(key=lambda j: first.index(j["id"]) if j["id"] in first else len(first))
    save(OUT / "jobs.json", jobs)
    frozen.append("jobs.json")
    save(OUT / "freeze.json", dict(created=now(), files={n: sha(OUT/n) for n in frozen}, gpu=torch.cuda.get_device_name(),
                                   torch=str(torch.__version__), numpy=np.__version__, dag_sha256=DAG_SHA,
                                   steps_per_fit=10500, fit_budget=114))
    print("Frozen", len(jobs), "fits and", len(reference), "reused endpoints", flush=True)


def validate(state, job):
    assert state["identity"] == job["id"] and state["case_sha256"] == job["case_sha256"]
    assert state["method"] == "conditional_y_flow_mlp32" and state["seed"] == 0
    cfg = state["config"]
    assert (cfg["task"], cfg["penalty"], cfg["x_steps"], cfg["warmup_steps"], cfg["admm_steps"]) == (
        job["task"], job["penalty"], 1500, 3000, 6000)
    scores = state["scores"]
    assert scores.shape == (job["d"],) and torch.isfinite(scores).all()
    weights = state["model"]["endpoint.0.weight"][:, :job["d"]*32].reshape(128, job["d"], 32)
    torch.testing.assert_close(weights.norm(dim=(0, 2)), state["column_norm"], rtol=2e-5, atol=1e-6)
    torch.testing.assert_close(state["model"]["gate"].abs()*state["column_norm"], scores, rtol=0, atol=0)
    return {name: metrics(scores.numpy(), support) for name, support in job["truth"].items()}


def report(jobs):
    groups = defaultdict(list)
    for j in jobs:
        p = OUT / "folds" / (j["id"] + ".json")
        if p.exists():
            row = read(p)
            for label, m in row["metrics"].items():
                groups[j["d"], label].append((j["fold"], m))
    lines = ["# Flow Matching 维度与 DAG 实验", "", f"本地已验收 {sum((OUT/'folds'/(j['id']+'.json')).exists() for j in jobs)}/114 折。"
             " 下表只汇总已完成折，格内顺序为折号和命中列数。", "",
             "| 维度 | 任务 | 完成折数 | 平均 Recall@K | 逐折命中 | 同分界限（均值） |",
             "|---:|---|---:|---:|---|---|"]
    for (d, label), rows in sorted(groups.items()):
        rows.sort()
        k = rows[0][1]["k"]
        def avg(key):
            return 100*sum(m[key] for _, m in rows)/(k*len(rows))
        hits = ", ".join(f"{f}: {m['hits']}/{k}" for f, m in rows)
        lines.append(f"| {d} | {label} | {len(rows)}/6 | {avg('hits'):.2f}% | {hits} | {avg('low'):.2f}–{avg('high'):.2f}% |")
    lines += ["", "另行复用 512 维 XOR 和 Ring，两项均为 Recall@2 100%，各 18/18 折找齐。"
              "作者报告使用种子 7、8、9，本地合成数据各维度使用种子 0。", "",
              "[冻结协议](PROTOCOL.md) · [作者终点分数](reference.json) · [本地逐折记录](folds/)"]
    atomic(OUT / "SUMMARY.md", "\n".join(lines) + "\n")


def run():
    freeze = read(OUT / "freeze.json")
    assert sha(Path(__file__)) == freeze["files"]["runner.py"]
    for n, h in freeze["files"].items():
        assert sha(OUT/n) == h, n
    assert torch.cuda.get_device_name() == freeze["gpu"] and str(torch.__version__) == freeze["torch"]
    sys.path.insert(0, str(OUT))
    from numerical.current_method import fit_current
    torch.set_num_threads(1)
    jobs = read(OUT / "jobs.json")
    key = sha(OUT / "freeze.json")
    start = time.monotonic()
    active = None
    report(jobs)
    try:
        for i, job in enumerate(jobs):
            active = job["id"]
            ck = OUT/"checkpoints"/(active+".pt")
            receipt = OUT/"folds"/(active+".json")
            if receipt.exists():
                saved = read(receipt)
                assert saved["freeze"] == key and sha(ck) == saved["checkpoint_sha256"]
                continue
            save(OUT/"run_status.json", dict(status="running", accepted=i, total=len(jobs), active=active,
                                            active_since=now(), pid=os.getpid(), freeze=key))
            print(now(), "starting", active, flush=True)
            if not ck.exists():
                with np.load(OUT/job["input"], allow_pickle=False) as a:
                    x, y = a["x"][job["fit"]][:, job["perm"]], a["y"][job["fit"]]
                tick = time.monotonic()
                state = fit_current(x, y, seed=0, task=job["task"], penalty=job["penalty"], device="cuda")
                state.update(identity=active, case_sha256=job["case_sha256"], freeze=key, seconds=time.monotonic()-tick)
                tmp = ck.with_suffix(".partial")
                torch.save(state, tmp)
                os.replace(tmp, ck)
                del state
            state = torch.load(ck, map_location="cpu", weights_only=True)
            assert state["freeze"] == key
            scores = validate(state, job)
            save(receipt, dict(id=active, freeze=key, case_sha256=job["case_sha256"], checkpoint_sha256=sha(ck),
                               completed=now(), seconds=state["seconds"], metrics=scores))
            print(now(), "accepted", active, round(state["seconds"], 1), "s", flush=True)
            report(jobs)
        save(OUT/"run_status.json", dict(status="complete", accepted=len(jobs), total=len(jobs), at=now(), freeze=key))
    except BaseException as exc:
        save(OUT/"run_status.json", dict(status="stopped", active=active, error=repr(exc), at=now(), freeze=key,
                                         elapsed_seconds=time.monotonic()-start))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "run"))
    action = parser.parse_args().action
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "study.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        if action == "prepare":
            prepare()
        else:
            run()
