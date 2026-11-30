"""Bounded staged candidate-4 pilot: four fits, then two conditional fits."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

SOURCE_ROOT = Path(__file__).resolve().parents[2]
for path in (SOURCE_ROOT, SOURCE_ROOT / "src", SOURCE_ROOT / "vendor"):
    sys.path.insert(0, str(path))

import numpy as np
import torch
from deep_regularization.runner import write_json
from experiments.deep_regularization import candidate4_worker as worker
from experiments.deep_regularization import xor_structural_study as previous
from experiments.deep_regularization import budget_supervisor as budget
from experiments.deep_regularization.round2_study import stop_owned_child

common = previous.common
STUDY_ID = "candidate4_20261129_v1"
PROTOCOL = "docs/plans/PLAN_20261129_CANDIDATE4_V1.md"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def assert_tree_equal(a, b):
    if torch.is_tensor(a):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError("Paired state keys differ")
        for key in a:
            assert_tree_equal(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        if type(a) is not type(b) or len(a) != len(b):
            raise ValueError("Paired state sequence differs")
        for x, y in zip(a, b):
            assert_tree_equal(x, y)
    elif a != b:
        raise ValueError("Paired state value differs")


def inventory(root):
    return {p.relative_to(root).as_posix(): common.sha(p) for p in sorted(root.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}


def jobs():
    records = [dict(instance=i, input=f"xor512_i{i}.npz", input_sha256=previous.INPUT_HASHES[i - 1],
                    init_seed=261129100 + i, sampler_seed=261129200 + i) for i in (1, 2)]
    native = [j for j in previous.jobs_from_records(records) if j["arm"] == "L_native"]
    return [dict(j, study_id=STUDY_ID, protocol_ref=PROTOCOL, arm=arm,
                 job_id=f"xor512_i{j['instance']}_{arm}", rho=1 / (3 * j["lr"]),
                 delivery="joint" if arm == "native" else "three_copy_split",
                 penalty="ratio" if arm == "admm_ratio" else "l1", stage=2 if arm == "admm_ratio" else 1)
            for arm in ("native", "admm_l1", "admm_ratio") for j in native]


def stage2_decision(rows):
    expected = {(arm, i) for arm in ("native", "admm_l1") for i in (1, 2)}
    selected = {(r["arm"], r["instance"]): r for r in rows if (r["arm"], r["instance"]) in expected}
    passed = set(selected) == expected and all(
        r["evaluation"]["recall_at_k_lower"] == r["evaluation"]["recall_at_k_upper"] == 1.
        for r in selected.values())
    return dict(scientific_gate=passed,
                reason="Both native and ADMM-L1 unambiguously recover both features on both inputs"
                if passed else "Stage-1 exact two-instance recovery gate not met; RatioNorm remains untested")


def numerical_hashes():
    paths = [Path(worker.__file__), Path(__file__), Path(worker.old.__file__),
             SOURCE_ROOT / "experiments/deep_regularization/lassonet_zero_norm.py"]
    paths += list((SOURCE_ROOT / "src/deep_regularization").rglob("*.py"))
    return {p.relative_to(SOURCE_ROOT).as_posix(): common.sha(p) for p in paths}


def prepare(root, verification, timing):
    if root.exists():
        raise FileExistsError("Never overwrite a study")
    checked, proofs = common.validate_verification(verification, "local")
    measured = read(timing)
    if measured["status"] != "passed" or measured["source_hashes"] != numerical_hashes():
        raise ValueError("Timing or numerical identity differs")
    parent = SOURCE_ROOT / "results/studies/xor_components_20261109_v1"
    before = inventory(parent)
    resolved = jobs()
    if sum(measured["estimates"][j["arm"]] for j in resolved) + 300 > 6900:
        raise ValueError("Six-fit worst-case estimate exceeds the run budget")
    for j in resolved:
        if common.sha(parent / "inputs" / j["input"]) != j["input_sha256"]:
            raise ValueError("Input differs")
    root.mkdir(parents=True)
    for name in ("inputs", "source_snapshot", "jobs", "accepted", "logs", "preflight", "figures"):
        (root / name).mkdir()
    for j in resolved[:2]:
        shutil.copy2(parent / "inputs" / j["input"], root / "inputs" / j["input"])
    for path in (Path(verification), Path(timing), *proofs.values()):
        shutil.copy2(path, root / "preflight" / path.name)
    sources = list((SOURCE_ROOT / "src/deep_regularization").rglob("*.py"))
    sources += list((SOURCE_ROOT / "experiments/deep_regularization").glob("*.py"))
    sources += [SOURCE_ROOT / PROTOCOL, SOURCE_ROOT / "pyproject.toml", SOURCE_ROOT / "tests/study/test_candidate4.py"]
    for source in sources:
        name = source.relative_to(SOURCE_ROOT).as_posix()
        expected = checked["test_hashes"] if name.startswith("tests/") else checked["source_hashes"]
        if source.suffix == ".py" and expected.get(name) != common.sha(source):
            raise ValueError(f"Unverified source: {name}")
        target = root / "source_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    import lassonet
    package = Path(lassonet.__file__).parent
    for source in package.rglob("*.py"):
        target = root / "source_snapshot/vendor/lassonet" / source.relative_to(package)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    for item in importlib.metadata.distribution("lassonet").files or []:
        if item.name.upper().startswith(("LICENSE", "COPYING")):
            shutil.copy2(importlib.metadata.distribution("lassonet").locate_file(item),
                         root / "source_snapshot/vendor/lassonet" / item.name)
    write_json(root / "parent_inventory.json", dict(root=str(parent), files=before))
    config = dict(study_id=STUDY_ID, jobs=resolved, runtime=common.runtime_identity(),
                  budget_seconds=7200, work_seconds=6900, reused_outcomes=0, timing=measured,
                  authorization="User corrected the requested attempt to candidate 4; scoped six-fit maximum")
    write_json(root / "study.json", config)
    write_json(root / "freeze.json", dict(files=inventory(root)))
    freeze = common.sha(root / "freeze.json")
    write_json(root / "run_status.json", dict(status="prepared", freeze_sha256=freeze,
               completed_jobs=0, maximum_jobs=6, total_jobs=4, automatic_retry=False))
    if inventory(parent) != before:
        raise ValueError("Parent changed during preparation")
    return dict(freeze_sha256=freeze, frozen_files=len(read(root / "freeze.json")["files"]),
                parent_files=len(before), estimated_seconds=sum(measured["estimates"][j["arm"]] for j in resolved) + 300)


def verify(root, freeze):
    if common.sha(root / "freeze.json") != freeze:
        raise ValueError("Freeze identity differs")
    for name, digest in read(root / "freeze.json")["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or common.sha(path) != digest:
            raise ValueError(f"Frozen file changed: {name}")
    parent = read(root / "parent_inventory.json")
    if inventory(Path(parent["root"])) != parent["files"]:
        raise ValueError("Parent evidence changed")
    p = read(root / "study.json")
    if p["jobs"] != jobs() or p["budget_seconds"] != 7200 or p["work_seconds"] != 6900:
        raise ValueError("Frozen protocol changed")
    return p


def validate_job(root, job, replay=True):
    folder = root / "jobs" / job["job_id"]
    completion = read(folder / "completion.json")
    if completion["job_id"] != job["job_id"]:
        raise ValueError("Completion identity differs")
    for name, digest in completion["files"].items():
        if common.sha(folder / name) != digest:
            raise ValueError(f"Output changed: {name}")
    result = read(folder / "result.json")
    if worker.audit_run(folder, job, root / "inputs" / job["input"], replay) != result["audit"]:
        raise ValueError("Independent saved-state audit differs")
    if job["arm"] != "native":
        control = root / "jobs" / f"xor512_i{job['instance']}_native"
        for name in ("initial.pt", "warm_start.pt"):
            a = torch.load(folder / name, map_location="cpu", weights_only=False)
            b = torch.load(control / name, map_location="cpu", weights_only=False)
            for key in a["model"]:
                torch.testing.assert_close(a["model"][key], b["model"][key], rtol=0, atol=0)
            assert_tree_equal(a["optimizer"], b["optimizer"])
            assert_tree_equal(a["rng"], b["rng"])
        if read(folder / "batch_orders.json") != read(control / "batch_orders.json"):
            raise ValueError("Paired minibatch orders differ")
    return result


def report(root, rows, decision, status):
    lookup = {(r["arm"], r["instance"]): r for r in rows}
    contrasts = []
    for arm, control in (("admm_l1", "native"), ("admm_ratio", "admm_l1")):
        for i in (1, 2):
            if (arm, i) not in lookup or (control, i) not in lookup:
                continue
            a, b = lookup[arm, i]["evaluation"], lookup[control, i]["evaluation"]
            contrasts.append(dict(arm=arm, control=control, instance=i,
                delta=a["recall_at_k"] - b["recall_at_k"],
                lower=a["recall_at_k_lower"] - b["recall_at_k_upper"],
                upper=a["recall_at_k_upper"] - b["recall_at_k_lower"]))
    summary = dict(status=status, rows=rows, decision=decision, contrasts=contrasts, new_trainings=len(rows), reused_outcomes=0)
    write_json(root / "summary.json", summary)
    lines = ["# Candidate 4: ADMM-LassoNet pilot", "", f"Status: **{status}**; {len(rows)} new accepted fits, zero reused outcomes.", "",
        "Primary Recall@2 uses actual-B first removal for native and sparse-copy-Z first removal for ADMM.",
        "ADMM copy selection is not actual model deletion. Brackets are exact-score tie bounds.", "",
        "| Arm | Input | Primary Recall@2 [bounds] | Final actual norm (secondary) | Final selector norm (secondary) |",
        "|---|---:|---:|---:|---:|"]
    cell = lambda e: f"{e['recall_at_k']:.0%} [{e['recall_at_k_lower']:.0%}, {e['recall_at_k_upper']:.0%}]"
    for r in rows:
        lines.append(f"| {r['arm']} | {r['instance']} | {cell(r['evaluation'])} | {cell(r['final_actual'])} | {cell(r['final_selector'])} |")
    lines += ["", "## Frozen stage decision", "", "```json", json.dumps(decision, indent=2), "```", "",
        "Two previously observed inputs, one paired training seed each: development evidence only.",
        "Finite neural steps do not establish converged ADMM. Actual/copy residuals are retained in every update's diagnostics.",
        "An unadmitted RatioNorm stage is untested, not a negative RatioNorm result. No retries, extra fits or default changes.",
        "", "![Primary recovery](figures/recall.png)"]
    (root / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if rows:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        arms = list(dict.fromkeys(r["arm"] for r in rows))
        fig, ax = plt.subplots(figsize=(8, 4.7))
        for i, offset, color in ((1, -.12, "#2069aa"), (2, .12, "#df6b38")):
            for k, arm in enumerate(arms):
                if (arm, i) in lookup:
                    e = lookup[arm, i]["evaluation"]
                    ax.plot([k + offset] * 2, [e["recall_at_k_lower"], e["recall_at_k_upper"]], c=color, lw=4)
                    ax.scatter(k + offset, e["recall_at_k"], c=color, label=f"Input {i}" if k == 0 else None)
        ax.set_xticks(range(len(arms)), arms)
        ax.set_ylim(-.06, 1.06)
        ax.set_ylabel("Primary Recall@2")
        ax.set_title("Candidate 4 pilot: exact-score tie bounds")
        ax.legend()
        fig.text(.5, .015, "Native: actual B; ADMM: sparse copy Z. Secondary readouts kept separate.", ha="center", fontsize=9)
        fig.tight_layout(rect=(0, .04, 1, 1))
        for ext in ("png", "pdf"):
            fig.savefig(root / "figures" / f"recall.{ext}", dpi=180)
        plt.close(fig)
    return summary


def run(root, freeze):
    entry = Path(__file__).resolve()
    if not entry.is_relative_to(root / "source_snapshot"):
        raise RuntimeError("Run frozen source only")
    if not budget.is_coordinator(root, freeze):
        verify(root, freeze)
        return budget.launch_entrypoint(root, freeze, entry, 7200)
    p = verify(root, freeze)
    if read(root / "run_status.json")["status"] != "prepared" or list((root / "jobs").iterdir()):
        raise RuntimeError("No retry/resume")
    started = float(os.environ[budget.START])
    deadline = started + 6900
    rows, decision, child = [], {}, None
    state = dict(status="running", controller_pid=os.getpid(), worker_pid=None,
                 freeze_sha256=freeze, started_wall=started, work_deadline_wall=deadline, completed_jobs=0, total_jobs=4)
    lock = root / "controller.lock"
    with lock.open("x") as f:
        json.dump(dict(pid=os.getpid()), f)
    try:
        for stage in (1, 2):
            pending = [j for j in p["jobs"] if j["stage"] == stage]
            if stage == 2:
                decision = stage2_decision(rows)
                decision["runtime_admitted"] = time.time() + sum(p["timing"]["estimates"][j["arm"]] for j in pending) + 180 < deadline
                decision["admitted"] = decision["scientific_gate"] and decision["runtime_admitted"]
                write_json(root / "stage_decision.json", decision)
                if not decision["admitted"]:
                    break
                state["total_jobs"] = 6
            for j in pending:
                state.update(current_job=j["job_id"], phase="training_and_audit", updated_utc=common.utc())
                env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
                command = [sys.executable, "-B", str(entry), "worker", "--root", str(root), "--job", j["job_id"], "--deadline", str(deadline)]
                with (root / "logs" / f"{j['job_id']}.log").open("x", encoding="utf-8") as log:
                    child = subprocess.Popen(command, cwd=root / "source_snapshot", env=env, stdout=log, stderr=subprocess.STDOUT)
                    state["worker_pid"] = child.pid
                    write_json(root / "run_status.json", state)
                    code = child.wait(timeout=max(1, deadline - time.time()))
                child = None
                if code:
                    raise RuntimeError(f"Worker {j['job_id']} failed with exit {code}; no retry")
                row = validate_job(root, j, replay=True)
                rows.append(row)
                write_json(root / "accepted" / f"{j['job_id']}.json", row)
                state.update(completed_jobs=len(rows), worker_pid=None)
                write_json(root / "run_status.json", state)
        terminal = "complete" if len(rows) == 6 else "complete_stage1"
        report(root, rows, decision, terminal)
        verify(root, freeze)
        state.update(status=terminal, completed_jobs=len(rows), elapsed_seconds=time.time() - started, worker_pid=None)
        write_json(root / "run_status.json", state)
        outputs = {p.relative_to(root).as_posix(): common.sha(p) for p in root.rglob("*") if p.is_file()
                   and p.relative_to(root).parts[0] in ("jobs", "accepted", "figures") and p.name != "run_status.json"}
        for name in ("summary.json", "SUMMARY.md", "stage_decision.json"):
            outputs[name] = common.sha(root / name)
        write_json(root / "completion.json", dict(status=terminal, accepted_jobs=len(rows), files=outputs, freeze_sha256=freeze))
    except BaseException as error:
        stop_owned_child(child)
        state.update(status="stopped_failure", error=str(error), completed_jobs=len(rows), worker_pid=None, automatic_retry=False)
        write_json(root / "run_status.json", state)
        (root / "controller_failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        lock.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("prepare", "run", "worker", "verify"))
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--verification", type=Path)
    ap.add_argument("--timing", type=Path)
    ap.add_argument("--freeze")
    ap.add_argument("--job")
    ap.add_argument("--deadline", type=float)
    args = ap.parse_args()
    root = args.root.resolve()
    if args.command == "prepare":
        print(json.dumps(prepare(root, args.verification, args.timing), indent=2))
    elif args.command == "run":
        run(root, args.freeze)
    elif args.command == "worker":
        job = next(j for j in read(root / "study.json")["jobs"] if j["job_id"] == args.job)
        worker.run_job(root / "inputs" / job["input"], root / "jobs" / job["job_id"], job, args.deadline)
    else:
        p = verify(root, args.freeze)
        completed = read(root / "completion.json")
        for name, digest in completed["files"].items():
            if common.sha(root / name) != digest:
                raise ValueError(f"Output hash changed: {name}")
        rows = [validate_job(root, j, replay=True) for j in p["jobs"] if (root / "accepted" / f"{j['job_id']}.json").exists()]
        if stage2_decision(rows)["scientific_gate"] != read(root / "stage_decision.json")["scientific_gate"]:
            raise ValueError("Stage decision differs")
        print(json.dumps(dict(status="verified", accepted_jobs=len(rows), output_hashes=len(completed["files"])), indent=2))


if __name__ == "__main__":
    main()
