"""One-shot, prediction-first Top-K validation with a two-hour local target."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import traceback

SOURCE_ROOT = Path(__file__).resolve().parents[2]
for location in (SOURCE_ROOT, SOURCE_ROOT / "src", SOURCE_ROOT / "vendor"):
    sys.path.insert(0, str(location))

from experiments.deep_regularization import study as common
from experiments.deep_regularization.round2_study import stop_owned_child

STUDY_ID = "predictive_scaling_20261030_v1"
PROTOCOL = "docs/plans/PLAN_20261030_PREDICTIVE_SCALING_V1.md"
TARGET_SECONDS = 7200
RESERVE_SECONDS = 60
INITIALIZATION_KEYS = ("seed", "policy", "pre_state_sha256", "post_state_sha256", "checks")


def source_paths():
    """Snapshot the package, study helpers and model/report code before outcomes."""
    paths = list((SOURCE_ROOT / "src/deep_regularization").rglob("*.py"))
    paths += list((SOURCE_ROOT / "experiments/deep_regularization").glob("*.py"))
    paths.append(SOURCE_ROOT / PROTOCOL)
    return sorted(paths)


def _relative_path(root, name):
    if not isinstance(name, str) or Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError(f"Expected a study-relative artifact path: {name}")
    return common._inside(root, name)


def validate_protocol(root, protocol, frozen_files):
    """Reject altered scope, unfrozen predictions and ambiguous job identities."""
    if "study.json" not in frozen_files:
        raise ValueError("The protocol and job queue must be covered by the freeze")
    jobs = protocol.get("jobs", [])
    if (protocol.get("study_id") != STUDY_ID or protocol.get("execution_target") != "local"
            or not jobs or protocol.get("total_jobs") != len(jobs)
            or protocol.get("budget", {}).get("wall_time_target_seconds") != TARGET_SECONDS):
        raise ValueError("Predictive study identity or fixed local budget differs")
    if protocol.get("budget", {}).get("new_trainings", len(jobs)) != len(jobs):
        raise ValueError("Training count differs from the frozen queue")
    if not protocol.get("training_parent_root") or not protocol.get("training_parent_freeze"):
        raise ValueError("Frozen model-training parent identity is required")
    predictions = protocol.get("prediction_artifacts", {})
    if not predictions:
        raise ValueError("Model and predictions must be frozen before any outcome")
    for name, digest in predictions.items():
        _relative_path(root, name)
        if frozen_files.get(name) != digest:
            raise ValueError(f"Prediction artifact is not covered by the freeze: {name}")
    ids, points, input_invariants = set(), set(), {}
    for job in jobs:
        job_id = job.get("job_id", "")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", job_id) or job_id in ids:
            raise ValueError("Every job needs a unique safe identity")
        ids.add(job_id)
        if (job.get("source") != "new" or job.get("method") != "current"
                or job.get("stage") != "predictive_scaling"):
            raise ValueError("Only new current-method predictive-scaling fits are authorized")
        _relative_path(root / "inputs", job["input"])
        input_name = "inputs/" + Path(job["input"]).as_posix()
        if frozen_files.get(input_name) != job.get("input_sha256"):
            raise ValueError(f"Input is not covered by the freeze: {job_id}")
        config = job["config"]
        if config.get("study_id") != STUDY_ID or config.get("job_id") != job_id:
            raise ValueError(f"Worker configuration identity differs: {job_id}")
        for key in ("C", "rho", "lr"):
            value = config.get(key)
            if not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid positive finite {key}: {job_id}")
        point = (job["input_sha256"], config.get("seed"), *(config[k] for k in ("C", "rho", "lr")))
        if point in points:
            raise ValueError("Duplicate scientific fit in the frozen queue")
        points.add(point)
        invariants = {k: v for k, v in config.items() if k not in {"C", "rho", "lr", "job_id"}}
        if job["input"] in input_invariants and input_invariants[job["input"]] != invariants:
            raise ValueError("Paired input changes initialization or non-grid training settings")
        input_invariants[job["input"]] = invariants
        if job.get("reference_initialization"):
            name = job["reference_initialization"]
            _relative_path(root, name)
            if name not in frozen_files:
                raise ValueError("Reference initialization is not covered by the freeze")


def verify(root, expected):
    protocol = common.verify_frozen(root, expected)
    validate_protocol(root, protocol, common.read_json(root / "freeze.json")["files"])
    return protocol


def verify_training_parent(protocol, root=None):
    """Check the original frozen inputs and the completed model-training table."""
    parent = Path(protocol["training_parent_root"])
    expected = protocol["training_parent_freeze"]
    if common.sha(parent / "freeze.json") != expected:
        raise ValueError("Model-training parent freeze changed")
    for name, digest in common.read_json(parent / "freeze.json")["files"].items():
        if common.sha(_relative_path(parent, name)) != digest:
            raise ValueError(f"Model-training parent frozen file changed: {name}")
    completion = common.read_json(parent / "completion.json")
    if (completion.get("status") != "complete" or completion.get("freeze_sha256") != expected
            or completion.get("summary_sha256") != common.sha(parent / "summary.json")):
        raise ValueError("Model-training parent completion or summary changed")
    expected_completion = protocol.get("training_parent_completion")
    if expected_completion:
        if common.sha(parent / "completion.json") != expected_completion:
            raise ValueError("Model-training parent completion identity changed")
        if root is None:
            raise ValueError("Study root is required to verify copied training evidence")
        # This full read-only audit runs at controller entry/completion, never per worker.
        from experiments.deep_regularization.predictive_design import verify_training_evidence
        _, actual = verify_training_evidence(parent)
        copied = common.read_json(_relative_path(root, "training_evidence/verification.json"))
        for key in ("freeze_sha256", "completion_sha256", "summary_sha256", "result_hashes"):
            if key not in copied or copied[key] != actual[key]:
                raise ValueError(f"Copied model-training evidence differs from parent: {key}")


def assert_initial_pairing(root, protocol, job):
    """Use the copied old initialization or the first accepted fresh-input fit."""
    reference = job.get("reference_initialization")
    if reference:
        previous = common.read_json(_relative_path(root, reference))
    else:
        earlier = []
        for candidate in protocol["jobs"]:
            if candidate["job_id"] == job["job_id"]:
                break
            if candidate["input"] == job["input"]:
                earlier.append(candidate)
        if not earlier:
            return
        partner = earlier[0]
        common.verified_job_result(root, partner, verify_payloads=False,
                                   expected=common.sha(root / "freeze.json"))
        previous = common.read_json(root / "jobs" / partner["job_id"] / "initialization.json")
    current = common.read_json(root / "jobs" / job["job_id"] / "initialization.json")
    for key in INITIALIZATION_KEYS:
        if key not in current or key not in previous or current[key] != previous[key]:
            raise ValueError(f"Paired fit initialization differs: {key}")


def summarize(root, protocol, state):
    from experiments.deep_regularization.predictive_report import summarize as write_report
    return write_report(root, protocol, state)


def worker(root, job_id, expected):
    if not Path(__file__).resolve().is_relative_to(root / "source_snapshot"):
        raise RuntimeError("Execute frozen snapshot workers only")
    protocol = verify(root, expected)
    state = common.read_json(root / "run_status.json")
    if (state.get("status") != "running" or state.get("current_job") != job_id
            or state.get("freeze_sha256") != expected):
        raise RuntimeError("Worker must belong to the active frozen controller job")
    matches = [job for job in protocol["jobs"] if job["job_id"] == job_id]
    if len(matches) != 1:
        raise ValueError("Worker identity is absent or ambiguous")
    job = matches[0]
    source = _relative_path(root / "inputs", job["input"])
    if common.sha(source) != job["input_sha256"]:
        raise ValueError("Worker input identity differs")
    from experiments.deep_regularization.current_method import run_current_job
    result = run_current_job(source, root / "jobs" / job_id, job["config"])
    if result["status"] != "complete_audited":
        raise RuntimeError(f"Worker stopped: {result['status']}; no retry")


def _require_unstarted(root, expected):
    state = common.read_json(root / "run_status.json")
    if state.get("status") != "prepared":
        raise RuntimeError("Study already started; no automatic resume or retry")
    if state.get("freeze_sha256") != expected or state.get("completed_jobs", 0) != 0:
        raise ValueError("Prepared status differs from the frozen launch identity")
    if ((root / "completion.json").exists() or (root / "controller_failure.json").exists()
            or any((root / "jobs").iterdir())):
        raise RuntimeError("Existing job or terminal evidence prevents a duplicate launch")


def verify_completion(root, expected):
    protocol = verify(root, expected)
    completion = common.read_json(root / "completion.json")
    if (completion.get("status") != "complete" or completion.get("freeze_sha256") != expected
            or completion.get("completed_jobs") != len(protocol["jobs"])
            or completion.get("prediction_artifacts") != protocol["prediction_artifacts"]):
        raise ValueError("Predictive completion identity differs")
    for job in protocol["jobs"]:
        common.verified_job_result(root, job, expected=expected)
    for field in ("job_artifact_hashes", "report_artifact_hashes", "figure_hashes"):
        for name, digest in completion[field].items():
            if common.sha(_relative_path(root, name)) != digest:
                raise ValueError(f"Completed artifact changed: {name}")
    actual = {p.relative_to(root).as_posix() for p in (root / "jobs").rglob("*") if p.is_file()}
    if actual != set(completion["job_artifact_hashes"]):
        raise ValueError("Completed job artifact inventory differs")
    if (completion.get("summary_sha256") != common.sha(root / "summary.json")
            or completion.get("summary_markdown_sha256") != common.sha(root / "SUMMARY.md")):
        raise ValueError("Completed summary changed")
    verify_training_parent(protocol, root)
    return protocol


def run(root, expected):
    protocol = verify(root, expected)
    _require_unstarted(root, expected)
    if not Path(__file__).resolve().is_relative_to(root / "source_snapshot"):
        raise RuntimeError("Execute frozen snapshot controller only")
    lock = root / "controller.lock"
    with lock.open("x", encoding="utf-8") as stream:
        json.dump({"pid": os.getpid(), "freeze_sha256": expected, "started_utc": common.utc()}, stream)
    started, child, awake = time.monotonic(), None, False
    state = {"study_id": STUDY_ID, "status": "running", "controller_pid": os.getpid(),
             "started_utc": common.utc(), "total_jobs": len(protocol["jobs"]), "completed_jobs": 0,
             "freeze_sha256": expected, "worker_pid": None}
    previous = signal.getsignal(signal.SIGTERM)
    def interrupted(signum, frame):
        raise InterruptedError(f"Controller received signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    try:
        _require_unstarted(root, expected)
        verify_training_parent(protocol, root)
        awake = common.acquire_keep_awake(protocol)
        state["keep_awake"] = {"system_required": awake, "display_required": False, "scope": "controller_lifetime"}
        for index, job in enumerate(protocol["jobs"]):
            elapsed = time.monotonic() - started
            if elapsed + RESERVE_SECONDS > TARGET_SECONDS:
                state.update(current_job=job["job_id"], updated_utc=common.utc(), elapsed_seconds=elapsed)
                raise common.StudyBudgetReached("Two-hour target reached; remaining jobs stay unstarted")
            state.update(current_job=job["job_id"], updated_utc=common.utc(), elapsed_seconds=elapsed)
            common.write_json(root / "run_status.json", state)
            print(f"{common.utc()} {index + 1}/{len(protocol['jobs'])} {job['job_id']}", flush=True)
            env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                   "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
            log = root / "controller_logs" / (job["job_id"] + ".txt")
            with log.open("w", encoding="utf-8") as stream:
                child = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()), "worker",
                    "--root", str(root), "--job", job["job_id"], "--freeze", expected],
                    cwd=root / "source_snapshot", env=env, stdout=stream, stderr=subprocess.STDOUT,
                    start_new_session=os.name != "nt")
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
            state.update(completed_jobs=index + 1, worker_pid=None, updated_utc=common.utc())
            common.write_json(root / "run_status.json", state)
            if (index + 1) % 4 == 0:
                summarize(root, protocol, "running")
        verify(root, expected)
        verify_training_parent(protocol, root)
        rows = summarize(root, protocol, "complete")
        if len(rows) != len(protocol["jobs"]) or {row["job_id"] for row in rows} != {j["job_id"] for j in protocol["jobs"]}:
            raise RuntimeError("Completion requires every frozen job exactly once in the report")
        # Acceptance checks alone do not hash logs; the terminal inventory binds all payloads.
        artifacts = {p.relative_to(root).as_posix(): common.sha(p)
                     for p in (root / "jobs").rglob("*") if p.is_file()}
        reports = [root / "summary.json", root / "SUMMARY.md"] + list(root.glob("*.csv"))
        common.write_json(root / "completion.json", {
            "status": "complete", "completed_jobs": len(protocol["jobs"]), "completed_utc": common.utc(),
            "freeze_sha256": expected, "training_parent_freeze": protocol["training_parent_freeze"],
            "training_parent_unchanged_verified": True, "prediction_artifacts": protocol["prediction_artifacts"],
            "summary_sha256": common.sha(root / "summary.json"),
            "summary_markdown_sha256": common.sha(root / "SUMMARY.md"), "job_artifact_hashes": artifacts,
            "report_artifact_hashes": {p.relative_to(root).as_posix(): common.sha(p) for p in reports},
            "figure_hashes": {p.relative_to(root).as_posix(): common.sha(p)
                              for p in (root / "figures").rglob("*") if p.is_file()}})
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
        from experiments.deep_regularization.predictive_design import prepare
        print(json.dumps(prepare(root, args.parent.resolve(), args.verification.resolve()), indent=2))
    else:
        if not args.freeze:
            parser.error("a frozen launch identity is required")
        if args.action == "run":
            run(root, args.freeze)
        elif args.action == "worker":
            if not args.job:
                parser.error("worker needs a frozen job identity")
            worker(root, args.job, args.freeze)
        elif args.action == "verify":
            if (root / "completion.json").exists():
                verify_completion(root, args.freeze)
            else:
                verify(root, args.freeze)
            print("Frozen predictive study verified")
        else:
            protocol = verify(root, args.freeze)
            state = common.read_json(root / "run_status.json")["status"]
            if state == "complete":
                raise RuntimeError("Completed reports are frozen; verify them without rewriting")
            summarize(root, protocol, state)


if __name__ == "__main__":
    main()
