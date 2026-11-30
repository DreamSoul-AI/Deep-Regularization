"""One-shot dense parameter mapping with verified reuse, fixed budget and no retries."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

SOURCE_ROOT = Path(__file__).resolve().parents[2]
for location in (SOURCE_ROOT, SOURCE_ROOT / "src", SOURCE_ROOT / "vendor"):
    sys.path.insert(0, str(location))

from experiments.deep_regularization import study as common
from experiments.deep_regularization.dense_grid_design import build_schedule, STUDY_ID, PROTOCOL, PARENT_FREEZE
from experiments.deep_regularization.round2_study import stop_owned_child

TARGET_SECONDS = 18000
TOTAL_NEW = 428
TOTAL_REUSED = 108
TOTAL_EVALUATIONS = 536


def source_paths():
    paths = list((SOURCE_ROOT / "src/deep_regularization").rglob("*.py"))
    paths += [SOURCE_ROOT / "experiments/deep_regularization" / name for name in
              ("study.py", "current_method.py", "round2_study.py", "dense_grid_study.py",
               "dense_grid_design.py", "dense_parent_evidence.py", "dense_grid_report.py")]
    paths.append(SOURCE_ROOT / PROTOCOL)
    return sorted(paths)


def prepare(root, parent, verification):
    if root.exists():
        raise FileExistsError(f"New study root must not exist: {root}")
    from experiments.deep_regularization.dense_parent_evidence import (
        verify_parent, copy_reuse_evidence, verify_worker_equivalence,
    )
    evidence, proofs = common.validate_verification(verification, execution_target="local")
    for path in source_paths():
        if path.suffix == ".py" and evidence["source_hashes"].get(path.relative_to(SOURCE_ROOT).as_posix()) != common.sha(path):
            raise ValueError(f"Source not covered by successful preflight: {path}")
    parent_check = verify_parent(parent)
    parent_protocol = common.read_json(parent / "study.json")
    equivalence = verify_worker_equivalence(SOURCE_ROOT, parent)
    environment = common.runtime_identity()
    if environment != parent_protocol["environment"]:
        raise ValueError("Current runtime differs from the parent; paired reuse requires identical runtime")
    schedule = build_schedule(parent_protocol)
    root.mkdir(parents=True)
    for name in ("source_snapshot", "jobs", "controller_logs", "software_verification"):
        (root / name).mkdir()
    manifest = copy_reuse_evidence(parent, root, schedule)
    common.write_json(root / "reuse_manifest.json", manifest)
    common.write_json(root / "parent_evidence/verification.json", parent_check)
    common.write_json(root / "parent_evidence/worker_equivalence.json", equivalence)
    snapshot = root / "source_snapshot"
    for path in source_paths():
        target = snapshot / path.relative_to(SOURCE_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    shutil.copy2(verification, root / "software_verification.json")
    for key, target_name in (("junit", "junit.xml"), ("log", "pytest.log")):
        shutil.copy2(proofs[key], root / "software_verification" / target_name)
    protocol = {"study_id": STUDY_ID, "created_utc": common.utc(), "execution_target": "local", "lease": None,
                "environment": environment, **schedule,
                "total_jobs": TOTAL_NEW, "total_reused": TOTAL_REUSED, "total_evaluations": TOTAL_EVALUATIONS,
                "parent_root": str(parent), "parent_freeze_sha256": PARENT_FREEZE,
                "budget": {"new_trainings": TOTAL_NEW, "reused_evaluations": TOTAL_REUSED,
                           "wall_time_target_seconds": TARGET_SECONDS},
                "input_policy": "Same four previously observed datasets, splits, permutations and seeds; exploratory refinement, not independent confirmation",
                "selection_policy": "Fixed epoch120, full declared grid; no recipe promotion or support-selected epoch",
                "failure_policy": "First numeric/software/resource failure stops the queue; no retry, resume or extension",
                "runtime_policy": "Before each new fit reserve60s within18000s; let active bounded fit finish",
                "order": "All392 main-grid additions before36 upper-C checks; each triple paired across both tasks and instances",
                "deferred": ["LassoNet reruns", "new architectures", "p512 grid", "RF500", "independent recipe confirmation"]}
    common.write_json(root / "study.json", protocol)
    files = [root / "study.json", root / "software_verification.json", root / "reuse_manifest.json"]
    for directory in (snapshot, root / "inputs", root / "parent_evidence", root / "reused_jobs", root / "software_verification"):
        files += [p for p in directory.rglob("*") if p.is_file()]
    common.write_json(root / "freeze.json", {"created_utc": common.utc(),
                      "files": {p.relative_to(root).as_posix(): common.sha(p) for p in sorted(files)}})
    freeze = common.sha(root / "freeze.json")
    common.write_json(root / "run_status.json", {"study_id": STUDY_ID, "status": "prepared", "total_jobs": TOTAL_NEW,
                      "completed_jobs": 0, "reused_evaluations": TOTAL_REUSED, "completed_evaluations": TOTAL_REUSED,
                      "total_evaluations": TOTAL_EVALUATIONS, "freeze_sha256": freeze})
    (root / "README.md").write_text(
        "# Dense parameter grid\n\nRead `run_status.json` for actual status and `SUMMARY.md` for the combined map. "
        "This separate study reuses108 verified old fits and schedules428 new fits; reuse is not new training. "
        "The500-evaluation full5x5x5 grid is followed by36 upper-C checks. Inputs are previously observed "
        "development data, not independent confirmation. Frozen protocol: "
        "`source_snapshot/docs/plans/PLAN_20261029_DENSE_GRID_V1.md`. No automatic retry or resume.\n", encoding="utf-8")
    summarize(root, protocol, "prepared")
    return {"status": "prepared", "root": str(root), "freeze_sha256": freeze,
            "new_trainings": TOTAL_NEW, "reused_evaluations": TOTAL_REUSED}


def verify(root, expected):
    protocol = common.verify_frozen(root, expected)
    if (protocol["study_id"] != STUDY_ID or len(protocol["jobs"]) != TOTAL_NEW
            or len(protocol["reused_jobs"]) != TOTAL_REUSED or len(protocol["all_jobs"]) != TOTAL_EVALUATIONS
            or protocol["parent_freeze_sha256"] != PARENT_FREEZE):
        raise ValueError("Dense study identity or fixed budget differs")
    return protocol


def row_from_result(job, result):
    evaluation, native = result["evaluation"], result["native_prediction"]
    row = {key: job[key] for key in ("job_id", "region", "source", "task", "p", "instance", "method")}
    row.update({key: job["config"][key] for key in ("C", "rho", "lr")})
    row.update(recall_at_2=evaluation["recall_at_k"],
               recall_lower=evaluation.get("recall_at_k_lower", evaluation["recall_at_k"]),
               recall_upper=evaluation.get("recall_at_k_upper", evaluation["recall_at_k"]),
               test_auc=native["test"]["auc"], test_accuracy=native["test"]["accuracy"], train_auc=native["train"]["auc"],
               train_bce=native["train"]["bce"], test_bce=native["test"]["bce"],
               elapsed_seconds=result["elapsed_seconds"], optimizer_steps=result["global_step"],
               ratio_norm=result["ratio_norm"], full_train_objective=result["full_train_objective"],
               support_ranks=evaluation.get("support_ranks"))
    scores = dict(zip(result["original_feature_ids"], result["scores_in_model_order"]))
    support = {int(value) for value in evaluation["support_ranks"]}
    row["support_vs_noise_margin"] = min(scores[i] for i in support) - max(v for i, v in scores.items() if i not in support)
    row["normalized_support_margin"] = row["support_vs_noise_margin"] / max(scores.values()) if max(scores.values()) else 0.0
    ranks = list(evaluation["support_ranks"].values())
    row["worst_support_rank"] = max(ranks)
    row["mean_support_rank"] = sum(ranks) / len(ranks)
    if job["source"] == "reused":
        row["parent_job_id"] = job["parent_job_id"]
    return row


def summarize(root, protocol, state):
    from experiments.deep_regularization.dense_grid_report import write_report
    rows = []
    for job in protocol["all_jobs"]:
        if job["source"] == "reused":
            result = common.read_json(root / "reused_jobs" / job["job_id"] / "result.json")
        else:
            if not (root / "jobs" / job["job_id"] / "accepted_job.json").exists():
                continue
            result, _ = common.verified_job_result(root, job, verify_payloads=state == "complete",
                                                  expected=common.sha(root / "freeze.json"))
        rows.append(row_from_result(job, result))
    write_report(root, protocol, rows, state)
    return rows


def assert_initial_pairing(root, protocol, job):
    reference = next(j for j in protocol["reused_jobs"] if j["input"] == job["input"])
    previous = common.read_json(root / "reused_jobs" / reference["job_id"] / "initialization.json")
    current = common.read_json(root / "jobs" / job["job_id"] / "initialization.json")
    for key in ("seed", "policy", "pre_state_sha256", "post_state_sha256", "checks"):
        if key not in current or current[key] != previous[key]:
            raise ValueError(f"New fit initialization differs from reused input partner: {key}")


def worker(root, job_id, expected):
    if not Path(__file__).resolve().is_relative_to(root / "source_snapshot"):
        raise RuntimeError("Execute frozen snapshot workers only")
    protocol = verify(root, expected)
    job = next(j for j in protocol["jobs"] if j["job_id"] == job_id)
    source = root / "inputs" / job["input"]
    if common.sha(source) != job["input_sha256"] or job["source"] != "new":
        raise ValueError("Worker input or new-job identity differs")
    from experiments.deep_regularization.current_method import run_current_job
    result = run_current_job(source, root / "jobs" / job_id, job["config"])
    if result["status"] != "complete_audited":
        raise RuntimeError(f"Worker stopped: {result['status']}; no retry")


def run(root, expected):
    protocol = verify(root, expected)
    if common.read_json(root / "run_status.json")["status"] != "prepared":
        raise RuntimeError("Study already started; no automatic resume or retry")
    if not Path(__file__).resolve().is_relative_to(root / "source_snapshot"):
        raise RuntimeError("Execute frozen snapshot controller only")
    lock = root / "controller.lock"
    with lock.open("x", encoding="utf-8") as stream:
        json.dump({"pid": os.getpid(), "freeze_sha256": expected, "started_utc": common.utc()}, stream)
    started, child, awake = time.monotonic(), None, False
    state = {"study_id": STUDY_ID, "status": "running", "controller_pid": os.getpid(), "started_utc": common.utc(),
             "total_jobs": TOTAL_NEW, "completed_jobs": 0, "reused_evaluations": TOTAL_REUSED,
             "completed_evaluations": TOTAL_REUSED, "total_evaluations": TOTAL_EVALUATIONS,
             "freeze_sha256": expected, "worker_pid": None}
    previous = signal.getsignal(signal.SIGTERM)
    def interrupted(signum, frame):
        raise InterruptedError(f"Controller received signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    try:
        awake = common.acquire_keep_awake(protocol)
        state["keep_awake"] = {"system_required": awake, "display_required": False, "scope": "controller_lifetime"}
        for index, job in enumerate(protocol["jobs"]):
            elapsed = time.monotonic() - started
            if elapsed + 60 > TARGET_SECONDS:
                raise common.StudyBudgetReached("Five-hour target reached; remaining jobs stay unstarted")
            state.update(current_job=job["job_id"], region=job["region"], updated_utc=common.utc(), elapsed_seconds=elapsed)
            common.write_json(root / "run_status.json", state)
            print(f"{common.utc()} {index + 1}/{TOTAL_NEW} {job['job_id']}", flush=True)
            env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                   "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
            log = root / "controller_logs" / (job["job_id"] + ".txt")
            with log.open("w", encoding="utf-8") as stream:
                child = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()), "worker",
                    "--root", str(root), "--job", job["job_id"], "--freeze", expected], cwd=root / "source_snapshot",
                    env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=os.name != "nt")
                state["worker_pid"] = child.pid
                common.write_json(root / "run_status.json", state)
                code = child.wait()
            if code:
                raise RuntimeError(f"Worker {job['job_id']} exited {code}; inspect {log.name}")
            output = root / "jobs" / job["job_id"]
            if common.read_json(output / "requested_config.json") != job["config"]:
                raise ValueError("Executed job configuration differs from the frozen queue")
            assert_initial_pairing(root, protocol, job)
            common.accept_job(root, job, expected)
            state.update(completed_jobs=index + 1, completed_evaluations=TOTAL_REUSED + index + 1,
                         worker_pid=None, updated_utc=common.utc())
            common.write_json(root / "run_status.json", state)
            if (index + 1) % 4 == 0:
                summarize(root, protocol, "running")
        verify(root, expected)
        from experiments.deep_regularization.dense_parent_evidence import verify_parent
        verify_parent(Path(protocol["parent_root"]))
        rows = summarize(root, protocol, "complete")
        if len(rows) != TOTAL_EVALUATIONS or sum(r["source"] == "new" for r in rows) != TOTAL_NEW:
            raise RuntimeError("Completion requires428 accepted new fits plus108 verified reuses")
        artifacts = {p.relative_to(root).as_posix(): common.sha(p) for p in (root / "jobs").rglob("*") if p.is_file()}
        common.write_json(root / "completion.json", {"status": "complete", "completed_jobs": TOTAL_NEW,
            "reused_evaluations": TOTAL_REUSED, "completed_evaluations": TOTAL_EVALUATIONS,
            "completed_utc": common.utc(), "freeze_sha256": expected, "parent_freeze_sha256": PARENT_FREEZE,
            "parent_unchanged_verified": True, "summary_sha256": common.sha(root / "summary.json"),
            "summary_markdown_sha256": common.sha(root / "SUMMARY.md"), "job_artifact_hashes": artifacts,
            "figure_hashes": {p.relative_to(root).as_posix(): common.sha(p)
                              for p in (root / "figures").glob("*") if p.is_file()}})
        state.update(status="complete", current_job=None, completed_utc=common.utc())
    except BaseException as error:
        state.update(status="stopped_budget" if isinstance(error, common.StudyBudgetReached) else "stopped_failure",
                     error=str(error), stopped_utc=common.utc(), traceback=traceback.format_exc())
        try:
            stop_owned_child(child)
            state["worker_pid"] = None
        except Exception as cleanup:
            state["worker_cleanup_error"] = str(cleanup)
        common.write_json(root / "controller_failure.json", state)
        try:
            summarize(root, protocol, state["status"])
        except Exception as reporting:
            state["report_error"] = str(reporting)
        raise
    finally:
        try:
            common.release_keep_awake(awake)
        except Exception as error:
            state["keep_awake_cleanup_error"] = str(error)
        signal.signal(signal.SIGTERM, previous)
        state.update(updated_utc=common.utc(), elapsed_seconds=time.monotonic() - started)
        common.write_json(root / "run_status.json", state)
        if child is None or child.poll() is not None:
            lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "worker", "verify", "summarize"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--verification", type=Path)
    parser.add_argument("--freeze")
    parser.add_argument("--job")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "prepare":
        if args.parent is None or args.verification is None:
            parser.error("prepare needs completed parent and successful software preflight")
        print(json.dumps(prepare(root, args.parent.resolve(), args.verification.resolve()), indent=2))
    elif args.action == "run":
        run(root, args.freeze)
    elif args.action == "worker":
        worker(root, args.job, args.freeze)
    elif args.action == "verify":
        verify(root, args.freeze)
        print("Frozen dense study verified")
    else:
        summarize(root, common.read_json(root / "study.json"), common.read_json(root / "run_status.json")["status"])


if __name__ == "__main__":
    main()
