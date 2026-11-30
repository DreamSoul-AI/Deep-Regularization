"""One-shot, frozen fixed-rho comparison with a strict two-hour run boundary."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

SOURCE_ROOT = Path(__file__).resolve().parents[2]
for location in (SOURCE_ROOT, SOURCE_ROOT/"src", SOURCE_ROOT/"vendor"):
    sys.path.insert(0, str(location))

import numpy as np
from deep_regularization.runner import write_json
from experiments.deep_regularization import study as common
from experiments.deep_regularization.round2_data import make_arrays, _seed_values
from experiments.deep_regularization.study_data import generate_dataset, array_sha256, PROVENANCE
from experiments.deep_regularization.round2_study import stop_owned_child

STUDY_ID = "adaptive_alpha_20261108_v1"
PROTOCOL = "docs/plans/PLAN_20261108_ADAPTIVE_ALPHA_V1.md"
ARMS = (("fixed_C", 0), ("m_K", 1), ("m_2K", 2), ("m_4K", 4))


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def prepare(root, verification):
    evidence, proofs = common.validate_verification(verification, "local")
    if root.exists():
        raise FileExistsError("Study root exists; preparation is never repeated")
    prior_paths = sorted((SOURCE_ROOT/"results/studies").glob("*/inputs/manifest.json"))
    priors = [read(p) for p in prior_paths]
    previous_seeds = set().union(*(set(_seed_values(p)) for p in priors))
    previous_raw = {d["raw_sha256"] for p in priors for d in p.get("datasets", []) if "raw_sha256" in d}
    root.mkdir(parents=True)
    for folder in ("inputs", "jobs", "accepted", "logs", "source_snapshot", "preflight", "figures", "prior_inputs"):
        (root/folder).mkdir()
    for p in [Path(verification), *proofs.values()]:
        shutil.copy2(p, root/"preflight"/p.name)
    for index, p in enumerate(prior_paths):
        shutil.copy2(p, root/"prior_inputs"/f"{index}_{p.parents[1].name}.json")
    records, jobs, new_seeds = [], [], set()
    for instance in (1, 2):
        for ti, task in enumerate(("ring", "xor")):
            offset = ti*1000+instance*10
            seeds = dict(zip(("data_seed", "init_seed", "permutation_seed", "split_seed"),
                             (base+offset for base in (2026110800, 2126110800, 2226110800, 2426110800))))
            if previous_seeds.intersection(seeds.values()) or new_seeds.intersection(seeds.values()):
                raise ValueError("Fresh seed collision")
            new_seeds.update(seeds.values())
            raw, labels = generate_dataset(task, seeds["data_seed"], 1000, 128)
            raw_hash = array_sha256(raw)
            if raw_hash in previous_raw:
                raise ValueError("Fresh data collision")
            previous_raw.add(raw_hash)
            arrays = make_arrays(raw, labels, stage="grid", split_seed=seeds["split_seed"], permutation_seed=seeds["permutation_seed"])
            name = f"{task}_i{instance}.npz"
            np.savez_compressed(root/"inputs"/name, **arrays)
            records.append({"task": task, "instance": instance, **seeds, "raw_sha256": raw_hash,
                "input": name, "input_sha256": common.sha(root/"inputs"/name),
                "array_sha256": {key: array_sha256(value) for key, value in arrays.items()}})
            for arm, multiplier in ARMS:
                jobs.append({"job_id": f"{task}_i{instance}_{arm}", "task": task, "instance": instance,
                    "arm": arm, "multiplier": multiplier, "input": name,
                    "input_sha256": common.sha(root/"inputs"/name), "C": .01, "rho": 1., "lr": .001,
                    "seed": seeds["init_seed"], "device": "cuda:0", "epochs": 120, "batch_size": 64,
                    "hidden_dims": [32, 32], "checkpoint_every": 120, "n_train": 800, "p": 128, "k": 2})
    write_json(root/"inputs/manifest.json", {"study_id": STUDY_ID, "datasets": records,
        "generator_provenance": PROVENANCE, "fresh_seed_check": "disjoint from all saved prior manifests"})
    paths = list((SOURCE_ROOT/"src/deep_regularization").rglob("*.py"))
    paths += list((SOURCE_ROOT/"experiments/deep_regularization").glob("*.py"))
    paths += [SOURCE_ROOT/PROTOCOL, SOURCE_ROOT/"pyproject.toml", SOURCE_ROOT/"tests/study/test_adaptive_alpha.py"]
    for p in paths:
        target = root/"source_snapshot"/p.relative_to(SOURCE_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
    protocol = {"study_id": STUDY_ID, "execution_target": "local", "jobs": jobs,
        "metric": "final Recall@2 from abs effective gates; ties reported with bounds",
        "runtime": common.runtime_identity(), "budget_seconds": 7200, "training_deadline_seconds": 6900,
        "reserve_seconds": 300, "policy": "one launch; first failure stops; no retry/resume/extension"}
    write_json(root/"study.json", protocol)
    frozen = {p.relative_to(root).as_posix(): common.sha(p) for p in root.rglob("*") if p.is_file()}
    write_json(root/"freeze.json", {"study_id": STUDY_ID, "files": frozen})
    digest = common.sha(root/"freeze.json")
    write_json(root/"run_status.json", {"status": "prepared", "completed_jobs": 0, "total_jobs": 16, "freeze_sha256": digest})
    (root/"SUMMARY.md").write_text("# Adaptive alpha comparison\n\nPrepared; no accepted results yet.\n", encoding="utf-8")
    return digest


def verify(root, expected):
    if common.sha(root/"freeze.json") != expected:
        raise ValueError("Freeze SHA256 mismatch")
    for name, digest in read(root/"freeze.json")["files"].items():
        p = (root/name).resolve()
        if not p.is_relative_to(root) or common.sha(p) != digest:
            raise ValueError(f"Frozen file differs: {name}")
    protocol = read(root/"study.json")
    jobs = protocol["jobs"]
    if (len(jobs) != 16 or len({j["job_id"] for j in jobs}) != 16
            or {(j["task"], j["instance"], j["multiplier"]) for j in jobs} !=
               {(t, i, m) for t in ("ring", "xor") for i in (1, 2) for _, m in ARMS}):
        raise ValueError("Invalid declared job coverage")
    for job in jobs:
        if (job["rho"], job["lr"], job["C"], job["epochs"], job["k"], job["p"]) != (1., .001, .01, 120, 2, 128):
            raise ValueError("Matched parameters differ")
    return protocol


def validate_job(root, job):
    directory = root/"jobs"/job["job_id"]
    completion = read(directory/"completion.json")
    if completion["job_id"] != job["job_id"]:
        raise ValueError("Job identity mismatch")
    for name, digest in completion["files"].items():
        if common.sha(directory/name) != digest:
            raise ValueError(f"Job artifact differs: {name}")
    cfg = read(directory/"worker_config.json")
    result = read(directory/"result.json")
    if cfg["job"] != job or result["input_sha256"] != job["input_sha256"] or result["audit"]["status"] != "pass" or result["completed_epochs"] != 120:
        raise ValueError("Job config/input/audit/epoch mismatch")
    if job.get("arm") != "fixed_C":
        base = root/"jobs"/job.get("baseline_job_id", f"{job['task']}_i{job['instance']}_fixed_C")
        if read(base/"initialization.json") != read(directory/"initialization.json"):
            raise ValueError("Initial model/RNG pairing failed")
        histories = [[json.loads(line) for line in (p/"history.jsonl").read_text().splitlines()] for p in (base, directory)]
        if [r["sampler_rng_sha256"] for r in histories[0]] != [r["sampler_rng_sha256"] for r in histories[1]]:
            raise ValueError("Minibatch RNG pairing failed")
    return result


def report(root, protocol, status):
    rows = []
    for job in protocol["jobs"]:
        if not (root/"accepted"/f"{job['job_id']}.json").exists():
            continue
        result = validate_job(root, job)
        e = result["evaluation"]
        rows.append({"job_id": job["job_id"], "task": job["task"], "instance": job["instance"], "arm": job["arm"],
            "recall_at_k": e["recall_at_k"], "lower": e["recall_at_k_lower"], "upper": e["recall_at_k_upper"],
            "ambiguous": e["boundary_crossed_by_tie"]})
    contrasts = []
    for row in rows:
        base = next((r for r in rows if r["task"] == row["task"] and r["instance"] == row["instance"] and r["arm"] == "fixed_C"), None)
        if base and row["arm"] != "fixed_C":
            contrasts.append({"task": row["task"], "instance": row["instance"], "arm": row["arm"],
                "difference": row["recall_at_k"]-base["recall_at_k"],
                "lower": row["lower"]-base["upper"], "upper": row["upper"]-base["lower"]})
    summary = {"status": status, "completed_jobs": len(rows), "rows": rows, "paired_differences": contrasts}
    write_json(root/"summary.json", summary)
    lines = ["# Fixed-rho adaptive alpha comparison", "", f"Status: **{status}**; accepted {len(rows)}/16 fits.", "",
        "rho=1, learning rate=0.001; fixed-C baseline C=0.01. All arms use 120 epochs, square inputs, ReLU, p128 and K=2.", "",
        "Four fresh independent datasets: two per task, one initialization and split each. All four arms are paired within each dataset.", "",
        "| Task | Instance | Fixed C | m=K | m=2K | m=4K |", "|---|---:|---:|---:|---:|---:|"]
    for task in ("ring", "xor"):
        for instance in (1, 2):
            values = [next((r for r in rows if (r["task"], r["instance"], r["arm"]) == (task, instance, a)), None) for a, _ in ARMS]
            cells = [f"{r['recall_at_k']:.0%}" + (f" [{r['lower']:.0%}, {r['upper']:.0%}]" if r["ambiguous"] else "") if r else "pending" for r in values]
            lines.append(f"| {task} | {instance} | " + " | ".join(cells) + " |")
    lines += ["", "Only final Recall@2 defines success. Paired differences and tie bounds are in summary.json. No best-arm promotion or general recovery law follows from two instances per task.", "",
              "Numerical support counts, alpha choices and supervised loss are implementation diagnostics in job histories, not selection criteria.", "",
              "![Ring Recall@2](figures/ring_recall.png)", "", "![XOR Recall@2](figures/xor_recall.png)"]
    (root/"SUMMARY.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for task in ("ring", "xor"):
        fig, ax = plt.subplots(figsize=(6.3, 4.1))
        for instance, marker in ((1, "o"), (2, "s")):
            ys = [next((r["recall_at_k"] for r in rows if (r["task"], r["instance"], r["arm"]) == (task, instance, a)), np.nan) for a, _ in ARMS]
            ax.plot(range(4), ys, marker=marker, label=f"Fresh instance {instance}", alpha=.8)
        ax.set(xticks=range(4), xticklabels=["Fixed C", "m=K", "m=2K", "m=4K"], ylim=(-.05,1.05), yticks=[0,.5,1],
               ylabel="Recall@2", title=f"{task.upper()}: paired final feature recovery")
        ax.grid(axis="y", alpha=.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(root/"figures"/f"{task}_recall.png", dpi=160)
        plt.close(fig)
    return summary


def verify_completion(root, expected):
    protocol = verify(root, expected)
    completion = read(root/"completion.json")
    if completion["freeze_sha256"] != expected or completion["completed_jobs"] != 16:
        raise ValueError("Incomplete completion identity")
    for name, digest in completion["files"].items():
        if common.sha(root/name) != digest:
            raise ValueError(f"Output hash differs: {name}")
    summary = read(root/"summary.json")
    if len(summary["rows"]) != 16 or {r["job_id"] for r in summary["rows"]} != {j["job_id"] for j in protocol["jobs"]}:
        raise ValueError("Report coverage mismatch")
    for job in protocol["jobs"]:
        result = validate_job(root, job)
        accepted = read(root/"accepted"/f"{job['job_id']}.json")
        if accepted != {"job_id": job["job_id"], "freeze_sha256": expected, "completion_sha256": common.sha(root/"jobs"/job["job_id"]/"completion.json")}:
            raise ValueError("Acceptance identity mismatch")
        row = next(r for r in summary["rows"] if r["job_id"] == job["job_id"])
        if row["recall_at_k"] != result["evaluation"]["recall_at_k"]:
            raise ValueError("Reported recall differs")
    return {"status": "verified", "completed_jobs": 16, "freeze_sha256": expected}


def run(root, expected, *, entrypoint=None, verifier=verify, reporter=report, completion_verifier=verify_completion, job_validator=validate_job):
    entrypoint = Path(entrypoint or __file__).resolve()
    from experiments.deep_regularization.budget_supervisor import is_coordinator, launch_entrypoint, START
    if not entrypoint.is_relative_to(root/"source_snapshot"):
        raise RuntimeError("Run only the frozen controller")
    if not is_coordinator(root, expected):
        return launch_entrypoint(root, expected, entrypoint, read(root/"study.json")["budget_seconds"])
    protocol = verifier(root, expected)
    if not entrypoint.is_relative_to(root/"source_snapshot"):
        raise RuntimeError("Run only the frozen controller")
    if read(root/"run_status.json")["status"] != "prepared" or any((root/"jobs").iterdir()):
        raise RuntimeError("Already started; no retry/resume")
    lock = root/"controller.lock"
    with lock.open("x") as stream:
        json.dump({"pid": os.getpid(), "freeze_sha256": expected}, stream)
    started, child, awake = float(os.environ[START]), None, False
    deadline = started+protocol["training_deadline_seconds"]
    state = {"status": "running", "controller_pid": os.getpid(), "worker_pid": None,
             "completed_jobs": 0, "total_jobs": len(protocol["jobs"]), "freeze_sha256": expected,
             "reused_jobs": protocol.get("reused_evaluations", 0), "phase": "ready",
             "started_utc": common.utc(), "training_deadline_utc": datetime.fromtimestamp(deadline, timezone.utc).isoformat()}
    try:
        if common.runtime_identity() != protocol["runtime"]:
            raise ValueError("Frozen runtime differs")
        awake = common.acquire_keep_awake(protocol)
        for index, job in enumerate(protocol["jobs"]):
            state.update(current_job=job["job_id"], phase="training_and_worker_audit", updated_utc=common.utc())
            if time.time() >= deadline-60:
                raise TimeoutError("Two-hour budget reserve reached; remaining jobs unstarted")
            write_json(root/"run_status.json", state)
            env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                   "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
            with (root/"logs"/f"{job['job_id']}.txt").open("w", encoding="utf-8") as log:
                child = subprocess.Popen([sys.executable, "-B", str(entrypoint), "worker", "--root", str(root),
                    "--freeze", expected, "--job", job["job_id"], "--deadline", str(deadline)],
                    cwd=root/"source_snapshot", env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=os.name != "nt")
                state["worker_pid"] = child.pid
                write_json(root/"run_status.json", state)
                try:
                    code = child.wait(timeout=max(1, deadline-time.time()))
                except subprocess.TimeoutExpired:
                    if os.name != "nt": stop_owned_child(child)
                    raise TimeoutError("Frozen training deadline reached; partial worker retained")
            if code:
                raise RuntimeError(f"Worker {job['job_id']} exited {code}; inspect its failure evidence")
            state.update(phase="controller_audit", worker_pid=None, updated_utc=common.utc())
            write_json(root/"run_status.json", state)
            job_validator(root, job)
            if time.time() >= deadline:
                raise TimeoutError("Controller audit exceeded work deadline; result not accepted")
            write_json(root/"accepted"/f"{job['job_id']}.json", {"job_id": job["job_id"], "freeze_sha256": expected,
                "completion_sha256": common.sha(root/"jobs"/job["job_id"]/"completion.json")})
            state.update(completed_jobs=index+1, worker_pid=None, elapsed_seconds=time.time()-started)
            write_json(root/"run_status.json", state)
            if (index+1)%protocol.get("report_every",4) == 0:
                reporter(root, protocol, "running")
        state.update(phase="reporting_and_final_verification", current_job=None, updated_utc=common.utc())
        write_json(root/"run_status.json", state)
        verifier(root, expected)
        reporter(root, protocol, "complete")
        files = [p for folder in ("jobs", "accepted", "figures") for p in (root/folder).rglob("*") if p.is_file()]
        files += [root/"summary.json", root/"SUMMARY.md"]
        write_json(root/"completion.json", {"completed_jobs": len(protocol["jobs"]), "freeze_sha256": expected,
                   "completed_utc": common.utc(), "files": {p.relative_to(root).as_posix(): common.sha(p) for p in files}})
        completion_verifier(root, expected)
        state.update(status="complete", phase="complete", current_job=None)
    except BaseException as error:
        # The Windows supervisor owns the entire kill-on-close job. Returning
        # control to it terminates descendants without relying on taskkill.
        if os.name != "nt": stop_owned_child(child)
        state.update(status="stopped_budget" if isinstance(error, TimeoutError) else "stopped_failure",
                     error=str(error), traceback=traceback.format_exc(), worker_pid=None)
        write_json(root/"controller_failure.json", state)
        # A budget stop must not launch another potentially expensive report.
        if not isinstance(error, TimeoutError) and time.time() < deadline:
            try:
                reporter(root, protocol, state["status"])
            except Exception as report_error:
                state["report_error"] = str(report_error)
        raise
    finally:
        common.release_keep_awake(awake)
        state.update(updated_utc=common.utc(), elapsed_seconds=time.time()-started)
        write_json(root/"run_status.json", state)
        lock.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "run", "worker", "verify"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--verification", type=Path)
    parser.add_argument("--freeze")
    parser.add_argument("--job")
    parser.add_argument("--deadline", type=float)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "prepare":
        print(prepare(root, args.verification))
    elif args.action == "verify":
        print(json.dumps(verify_completion(root, args.freeze)))
    elif args.action == "run":
        run(root, args.freeze)
    else:
        protocol = verify(root, args.freeze)
        if not Path(__file__).resolve().is_relative_to(root/"source_snapshot") or read(root/"run_status.json")["status"] != "running":
            raise RuntimeError("Worker requires the active frozen controller")
        job = next(j for j in protocol["jobs"] if j["job_id"] == args.job)
        from experiments.deep_regularization.adaptive_worker import run_job
        run_job(root/"inputs"/job["input"], root/"jobs"/job["job_id"], job, args.deadline)


if __name__ == "__main__":
    main()
