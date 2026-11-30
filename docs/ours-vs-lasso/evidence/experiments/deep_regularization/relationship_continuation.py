"""One explicitly authorized continuation, preserving the stopped parent unchanged."""
from __future__ import annotations

import argparse
import ast
import copy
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
from experiments.deep_regularization import relationship_study as original
from experiments.deep_regularization.round2_study import stop_owned_child
from deep_regularization.runner import write_json

STUDY_ID = "relationship_20261101_continuation_v1"
PROTOCOL = "docs/plans/PLAN_20261101_RELATIONSHIP_CONTINUATION_V1.md"
PARENT_FREEZE = "13d786d1f09b741534b91267b70b4cb2f44f8a9a7877c0031f21fd91a65643c6"
FAILED_JOB = "rel_c0_r1_l2_xor_i1"
REUSED = 44
NEW = 52
EXPECTED_FIGURES = {f"figures/{stem}.{extension}"
                    for stem in ("recovery_old", "recovery_fresh", "prediction_errors", "contrasts_C_rho", "contrasts_lr")
                    for extension in ("png", "pdf")}


def inventory(root):
    return {p.relative_to(root).as_posix(): common.sha(p)
            for p in sorted(root.rglob("*")) if p.is_file()}


def _parent_state(parent, protocol):
    state = common.read_json(parent / "run_status.json")
    if (state.get("status") != "stopped_failure" or state.get("completed_jobs") != REUSED
            or state.get("current_job") != FAILED_JOB or state.get("freeze_sha256") != PARENT_FREEZE
            or (parent / "controller.lock").exists() or (parent / "completion.json").exists()):
        raise ValueError("Expected the unchanged stopped 44/96 parent with no live lock")
    ids = [j["job_id"] for j in protocol["jobs"]]
    accepted = {p.parent.name for p in (parent / "jobs").glob("*/accepted_job.json")}
    if accepted != set(ids[:REUSED]) or ids[REUSED] != FAILED_JOB:
        raise ValueError("Parent accepted identities are not the frozen 44-job prefix")
    failed = common.read_json(parent / "jobs" / FAILED_JOB / "run_status.json")
    if (failed.get("status") != "failed" or failed.get("error_type") != "PermissionError"
            or "WinError 5" not in failed.get("error", "") or failed.get("completed_epochs") != 72):
        raise ValueError("Continuation is limited to the recorded status-publication failure")
    elapsed = state.get("elapsed_seconds")
    if not isinstance(elapsed, (int, float)) or not 0 < elapsed < original.TARGET_SECONDS:
        raise ValueError("Parent elapsed budget is invalid")
    return state


def numerical_equivalence(parent):
    """Bind all numerical files; only the JSON publisher may differ in package code."""
    proof = {}
    for old in sorted((parent / "source_snapshot/src/deep_regularization").rglob("*.py")):
        name = old.relative_to(parent / "source_snapshot").as_posix()
        new = SOURCE_ROOT / name
        proof[name] = {"parent_sha256": common.sha(old), "continuation_sha256": common.sha(new)}
        if name == "src/deep_regularization/runner.py":
            def remainder(path):
                tree = ast.parse(path.read_text(encoding="utf-8"))
                tree.body = [n for n in tree.body if not
                             (isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "write_json")
                             and not (isinstance(n, ast.Import) and all(a.name == "time" for a in n.names))]
                return ast.dump(tree, include_attributes=False)
            if remainder(old) != remainder(new):
                raise ValueError("Runner changed outside JSON publication")
        elif common.sha(old) != common.sha(new):
            raise ValueError(f"Numerical package file changed: {name}")
    package_names = {p.relative_to(SOURCE_ROOT).as_posix()
                     for p in (SOURCE_ROOT / "src/deep_regularization").rglob("*.py")}
    if package_names != set(proof):
        raise ValueError("Package source inventory changed")
    name = "experiments/deep_regularization/current_method.py"
    if common.sha(parent / "source_snapshot" / name) != common.sha(SOURCE_ROOT / name):
        raise ValueError("Numerical worker changed")
    proof[name] = {"parent_sha256": common.sha(SOURCE_ROOT / name),
                   "continuation_sha256": common.sha(SOURCE_ROOT / name)}
    return {"files": proof, "allowed_change": "Bounded Windows JSON publication retries only",
            "training_identity": "New package source hash; numerical update and initialization unchanged"}


def source_paths():
    return sorted(set(original.source_paths() + [SOURCE_ROOT / PROTOCOL]))


def prepare(root, parent, verification):
    if root.exists() or root == parent or root.is_relative_to(parent):
        raise FileExistsError("Continuation needs a separate, nonexistent result root")
    checked, proofs = common.validate_verification(verification, execution_target="local")
    for p in source_paths():
        if p.suffix == ".py" and checked["source_hashes"].get(p.relative_to(SOURCE_ROOT).as_posix()) != common.sha(p):
            raise ValueError(f"Unverified continuation source: {p}")
    parent_protocol = original.verify(parent, PARENT_FREEZE)
    state = _parent_state(parent, parent_protocol)
    before = inventory(parent)
    for job in parent_protocol["jobs"][:REUSED]:
        original.assert_worker_identity(parent, job)
        common.verified_job_result(parent, job, expected=PARENT_FREEZE)
    original.verify_training_evidence(parent, parent_protocol)
    equivalence = numerical_equivalence(parent)
    if inventory(parent) != before:
        raise ValueError("Stopped parent changed during audit")
    root.mkdir(parents=True)
    for name in ("jobs", "controller_logs", "software_verification", "source_snapshot"):
        (root / name).mkdir()
    # Byte copies of original inputs, forecasts and development proofs. Never regenerate or refit.
    for name in common.read_json(parent / "freeze.json")["files"]:
        if name == "study.json" or name == "software_verification.json" or name.startswith(("source_snapshot/", "software_verification/")):
            continue
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(parent / name, target)
    for p in source_paths():
        target = root / "source_snapshot" / p.relative_to(SOURCE_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
    shutil.copy2(verification, root / "software_verification.json")
    for key, name in (("junit", "junit.xml"), ("log", "pytest.log")):
        shutil.copy2(proofs[key], root / "software_verification" / name)
    ids = [j["job_id"] for j in parent_protocol["jobs"]]
    metadata = {"parent_root": str(parent), "parent_freeze_sha256": PARENT_FREEZE,
                "parent_elapsed_seconds": state["elapsed_seconds"],
                "reused_job_ids": ids[:REUSED], "new_job_ids": ids[REUSED:],
                "restarted_job_id": FAILED_JOB, "planned_new_jobs": NEW,
                "authorization": "User requested 'continue?' after the stopped-failure notification on November 1",
                "failure_policy": "No further scientific retries or resumes; first failure stops",
                "initialization_policy": "Restart failed fit from original seed, not its partial checkpoint",
                "parent_evidence": "parent_evidence.json"}
    write_json(root / "parent_evidence.json", {"parent_root": str(parent), "files": before,
                                               "parent_state": state, "numerical_equivalence": equivalence})
    protocol = copy.deepcopy(parent_protocol)
    protocol.update(study_id=STUDY_ID, created_utc=common.utc(), continuation=metadata,
                    budget={"new_trainings": NEW,
                            "wall_time_target_seconds": original.TARGET_SECONDS - state["elapsed_seconds"]})
    write_json(root / "study.json", protocol)
    write_json(root / "freeze.json", {"created_utc": common.utc(), "files": inventory(root)})
    freeze = common.sha(root / "freeze.json")
    verify(root, freeze)
    write_json(root / "run_status.json", {"study_id": STUDY_ID, "status": "prepared", "total_jobs": 96,
               "completed_jobs": REUSED, "new_completed_jobs": 0, "reused_jobs": REUSED, "new_total_jobs": NEW,
               "freeze_sha256": freeze})
    (root / "README.md").write_text("# Relationship continuation\n\nRead SUMMARY.md and run_status.json. "
        "44 original accepted fits are reused; 52 fits remain, including one explicitly authorized restart. "
        "The stopped parent and its failure remain unchanged. Inputs, 168 forecasts and 406 contrast "
        "forecasts are copied byte-for-byte. Top-K Recall@2 only.\n", encoding="utf-8")
    summarize(root, protocol, "prepared", freeze)
    return {"status": "prepared", "root": str(root), "freeze_sha256": freeze,
            "reused_jobs": REUSED, "new_trainings": NEW, "budget": protocol["budget"]}


def verify(root, expected):
    protocol = common.verify_frozen(root, expected)
    meta = protocol.get("continuation", {})
    parent = Path(meta.get("parent_root", "")).resolve()
    if (protocol.get("study_id") != STUDY_ID or meta.get("parent_freeze_sha256") != PARENT_FREEZE
            or root == parent or root.is_relative_to(parent) or common.sha(parent / "freeze.json") != PARENT_FREEZE):
        raise ValueError("Continuation or parent identity differs")
    old = common.read_json(parent / "study.json")
    original_view = copy.deepcopy(protocol)
    original_view.update(study_id=original.STUDY_ID, budget=old["budget"])
    frozen = common.read_json(root / "freeze.json")["files"]
    original.validate_protocol(root, original_view, frozen)
    original.validate_input_manifest(root, protocol)
    ids = [j["job_id"] for j in old["jobs"]]
    evidence = common.read_json(root / "parent_evidence.json")
    target = original.TARGET_SECONDS - evidence["parent_state"]["elapsed_seconds"]
    if (protocol["jobs"] != old["jobs"] or protocol["prediction_artifacts"] != old["prediction_artifacts"]
            or meta.get("reused_job_ids") != ids[:REUSED] or meta.get("new_job_ids") != ids[REUSED:]
            or meta.get("restarted_job_id") != FAILED_JOB or meta.get("planned_new_jobs") != NEW
            or protocol["budget"] != {"new_trainings": NEW, "wall_time_target_seconds": target}
            or not 60 < target < original.TARGET_SECONDS):
        raise ValueError("Continuation changed the queue, forecasts or remaining budget")
    for name, digest in common.read_json(parent / "freeze.json")["files"].items():
        if name.startswith(("inputs/", "training_evidence/")) or name in old["prediction_artifacts"]:
            if frozen.get(name) != digest:
                raise ValueError(f"Original scientific input changed: {name}")
    return protocol


def verify_parent(root, protocol):
    parent = Path(protocol["continuation"]["parent_root"])
    evidence = common.read_json(root / "parent_evidence.json")
    if inventory(parent) != evidence["files"]:
        raise ValueError("Stopped parent evidence or inventory changed")
    original.verify(parent, PARENT_FREEZE)
    _parent_state(parent, common.read_json(parent / "study.json"))


def result_sources(root, protocol, expected):
    meta = protocol["continuation"]
    reused = set(meta["reused_job_ids"])
    return {j["job_id"]: {"root": meta["parent_root"] if j["job_id"] in reused else str(root),
                          "freeze_sha256": PARENT_FREEZE if j["job_id"] in reused else expected,
                          "source": "reused_parent" if j["job_id"] in reused else "new_continuation"}
            for j in protocol["jobs"]}


def summarize(root, protocol, state, expected):
    from experiments.deep_regularization.relationship_report import summarize as report
    return report(root, protocol, state, result_sources=result_sources(root, protocol, expected))


def assert_pairing(root, protocol, job, expected):
    sources = result_sources(root, protocol, expected)
    first = next(j for j in protocol["jobs"] if j["input"] == job["input"])
    source = sources[first["job_id"]]
    common.verified_job_result(Path(source["root"]), first, expected=source["freeze_sha256"])
    reference = common.read_json(Path(source["root"]) / "jobs" / first["job_id"] / "initialization.json")
    current = common.read_json(root / "jobs" / job["job_id"] / "initialization.json")
    for key in original.INITIALIZATION_KEYS:
        if key not in current or current[key] != reference.get(key):
            raise ValueError(f"Continuation initialization changed: {key}")


def require_unstarted(root, expected):
    state = common.read_json(root / "run_status.json")
    if (state.get("status") != "prepared" or state.get("freeze_sha256") != expected
            or state.get("new_completed_jobs") != 0 or state.get("completed_jobs") != REUSED
            or any((root / "jobs").iterdir()) or (root / "completion.json").exists()
            or (root / "controller_failure.json").exists()):
        raise RuntimeError("Continuation already started; no further automatic retry/resume")


def worker(root, job_id, expected):
    protocol = verify(root, expected)
    state = common.read_json(root / "run_status.json")
    if (not Path(__file__).resolve().is_relative_to(root / "source_snapshot")
            or state.get("status") != "running" or state.get("current_job") != job_id
            or state.get("freeze_sha256") != expected or job_id not in protocol["continuation"]["new_job_ids"]):
        raise RuntimeError("Worker must be a scheduled new job of the frozen active continuation")
    job = next(j for j in protocol["jobs"] if j["job_id"] == job_id)
    output = root / "jobs" / job_id
    if output.exists():
        raise RuntimeError("Scientific job already exists; no restart inside continuation")
    from experiments.deep_regularization.current_method import run_current_job
    result = run_current_job(root / "inputs" / job["input"], output, job["config"])
    if result["status"] != "complete_audited":
        raise RuntimeError(f"Worker stopped: {result['status']}; no retry")


def validate_complete_summary(summary, protocol):
    rows, cells = summary.get("rows", []), summary.get("cells", [])
    expected_jobs = {job["job_id"] for job in protocol["jobs"]}
    expected_cells = {(job["cohort"], job["task"], job["config_id"]) for job in protocol["jobs"]}
    if (summary.get("status") != "complete" or len(rows) != 96
            or {row.get("job_id") for row in rows} != expected_jobs):
        raise ValueError("All 96 unique accepted results are required")
    if (len(cells) != 48 or {(cell.get("cohort"), cell.get("task"), cell.get("config_id")) for cell in cells} != expected_cells
            or any(cell.get("status") != "complete" or cell.get("accepted_instances") != 2 for cell in cells)):
        raise ValueError("All 48 unique complete paired cells are required")


def verify_completion(root, expected):
    protocol = verify(root, expected)
    complete = common.read_json(root / "completion.json")
    if (complete.get("status") != "complete" or complete.get("freeze_sha256") != expected
            or complete.get("completed_jobs") != 96 or complete.get("new_completed_jobs") != NEW
            or complete.get("reused_jobs") != REUSED
            or complete.get("result_sources") != result_sources(root, protocol, expected)
            or complete.get("prediction_artifacts") != protocol["prediction_artifacts"]
            or complete.get("parent_evidence_sha256") != common.sha(root / "parent_evidence.json")):
        raise ValueError("Continuation completion identity differs")
    for job in protocol["jobs"]:
        source = complete["result_sources"][job["job_id"]]
        original.assert_worker_identity(Path(source["root"]), job)
        common.verified_job_result(Path(source["root"]), job, expected=source["freeze_sha256"])
    for field in ("job_artifact_hashes", "report_artifact_hashes", "figure_hashes"):
        for name, digest in complete[field].items():
            if common.sha(common._inside(root, name)) != digest:
                raise ValueError(f"Completed continuation artifact changed: {name}")
    actual = {"jobs/" + name: digest for name, digest in inventory(root / "jobs").items()}
    if actual != complete["job_artifact_hashes"]:
        raise ValueError("New job payload inventory changed")
    reports = [root / "summary.json", root / "SUMMARY.md"] + list(root.glob("*.csv"))
    actual_reports = {p.relative_to(root).as_posix(): common.sha(p) for p in reports}
    actual_figures = {"figures/" + name: digest for name, digest in inventory(root / "figures").items()}
    if (actual_reports != complete["report_artifact_hashes"] or actual_figures != complete["figure_hashes"]
            or set(actual_figures) != EXPECTED_FIGURES):
        raise ValueError("Completed report or figure inventory changed")
    validate_complete_summary(common.read_json(root / "summary.json"), protocol)
    verify_parent(root, protocol)
    original.verify_training_evidence(root, protocol)
    return protocol


def run(root, expected):
    protocol = verify(root, expected)
    require_unstarted(root, expected)
    if not Path(__file__).resolve().is_relative_to(root / "source_snapshot"):
        raise RuntimeError("Launch frozen continuation snapshot only")
    lock = root / "controller.lock"
    with lock.open("x", encoding="utf-8") as stream:
        json.dump({"pid": os.getpid(), "freeze_sha256": expected, "started_utc": common.utc()}, stream)
    started, child, awake = time.monotonic(), None, False
    state = {"study_id": STUDY_ID, "status": "running", "controller_pid": os.getpid(),
             "started_utc": common.utc(), "total_jobs": 96, "completed_jobs": REUSED,
             "new_completed_jobs": 0, "reused_jobs": REUSED, "new_total_jobs": NEW,
             "freeze_sha256": expected, "worker_pid": None}
    previous = signal.getsignal(signal.SIGTERM)
    def interrupted(signum, frame):
        raise InterruptedError(f"Controller received signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    try:
        require_unstarted(root, expected)
        verify_parent(root, protocol)
        original.verify_training_evidence(root, protocol)
        awake = common.acquire_keep_awake(protocol)
        state["keep_awake"] = {"system_required": awake, "display_required": False, "scope": "controller_lifetime"}
        new_ids = set(protocol["continuation"]["new_job_ids"])
        for index, job in enumerate(j for j in protocol["jobs"] if j["job_id"] in new_ids):
            elapsed = time.monotonic() - started
            state.update(current_job=job["job_id"], updated_utc=common.utc(), elapsed_seconds=elapsed)
            if elapsed + original.RESERVE_SECONDS > protocol["budget"]["wall_time_target_seconds"]:
                raise common.StudyBudgetReached("Original two-hour combined runtime target reached")
            write_json(root / "run_status.json", state)
            print(f"{common.utc()} {index + 1}/{NEW} new: {job['job_id']}", flush=True)
            env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                   "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
            log = root / "controller_logs" / (job["job_id"] + ".txt")
            with log.open("x", encoding="utf-8") as stream:
                child = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()), "worker",
                    "--root", str(root), "--job", job["job_id"], "--freeze", expected],
                    cwd=root / "source_snapshot", env=env, stdout=stream, stderr=subprocess.STDOUT,
                    start_new_session=os.name != "nt")
                state["worker_pid"] = child.pid
                write_json(root / "run_status.json", state)
                code = child.wait()
            if code:
                raise RuntimeError(f"Worker {job['job_id']} exited {code}; inspect {log.name}")
            original.assert_worker_identity(root, job)
            assert_pairing(root, protocol, job, expected)
            common.accept_job(root, job, expected)
            state.update(completed_jobs=REUSED + index + 1, new_completed_jobs=index + 1,
                         worker_pid=None, updated_utc=common.utc())
            write_json(root / "run_status.json", state)
            if (index + 1) % 4 == 0:
                summarize(root, protocol, "running", expected)
        verify(root, expected)
        verify_parent(root, protocol)
        original.verify_training_evidence(root, protocol)
        summary = summarize(root, protocol, "complete", expected)
        validate_complete_summary(summary, protocol)
        if {"figures/" + n for n in inventory(root / "figures")} != EXPECTED_FIGURES:
            raise ValueError("All ten declared PNG/PDF figures are required")
        reports = [root / "summary.json", root / "SUMMARY.md"] + list(root.glob("*.csv"))
        write_json(root / "completion.json", {"status": "complete", "freeze_sha256": expected,
            "completed_jobs": 96, "new_completed_jobs": NEW, "reused_jobs": REUSED,
            "completed_utc": common.utc(), "result_sources": result_sources(root, protocol, expected),
            "prediction_artifacts": protocol["prediction_artifacts"],
            "parent_evidence_sha256": common.sha(root / "parent_evidence.json"),
            "job_artifact_hashes": {"jobs/" + n: h for n, h in inventory(root / "jobs").items()},
            "report_artifact_hashes": {p.relative_to(root).as_posix(): common.sha(p) for p in reports},
            "figure_hashes": {"figures/" + n: h for n, h in inventory(root / "figures").items()}})
        state.update(status="complete", current_job=None, completed_utc=common.utc())
    except BaseException as error:
        state.update(status="stopped_budget" if isinstance(error, common.StudyBudgetReached) else "stopped_failure",
                     error=str(error), stopped_utc=common.utc(), traceback=traceback.format_exc())
        try:
            stop_owned_child(child)
            state["worker_pid"] = None
        except Exception as cleanup:
            state["worker_cleanup_error"] = str(cleanup)
        write_json(root / "controller_failure.json", state)
        try:
            summarize(root, protocol, state["status"], expected)
        except Exception as reporting:
            state["report_error"] = str(reporting)
        raise
    finally:
        try:
            common.release_keep_awake(awake)
        except Exception as error:
            state["keep_awake_cleanup_error"] = str(error)
        signal.signal(signal.SIGTERM, previous)
        elapsed = time.monotonic() - started
        state.update(updated_utc=common.utc(), elapsed_seconds=elapsed,
                     combined_elapsed_seconds=protocol["continuation"]["parent_elapsed_seconds"] + elapsed)
        write_json(root / "run_status.json", state)
        if child is None or child.poll() is not None:
            lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "worker", "verify"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--verification", type=Path)
    parser.add_argument("--freeze")
    parser.add_argument("--job")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "prepare":
        if args.parent is None or args.verification is None:
            parser.error("prepare requires parent and successful preflight")
        print(json.dumps(prepare(root, args.parent.resolve(), args.verification.resolve()), indent=2))
    else:
        if not args.freeze:
            parser.error("frozen identity is required")
        if args.action == "run":
            run(root, args.freeze)
        elif args.action == "worker":
            if not args.job:
                parser.error("worker needs job identity")
            worker(root, args.job, args.freeze)
        else:
            if (root / "completion.json").exists():
                verify_completion(root, args.freeze)
            else:
                protocol = verify(root, args.freeze)
                verify_parent(root, protocol)
            print("Continuation freeze and preserved parent verified")


if __name__ == "__main__":
    main()
