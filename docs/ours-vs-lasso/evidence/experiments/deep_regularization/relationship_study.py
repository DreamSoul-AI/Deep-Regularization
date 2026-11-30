"""One-shot relationship validation on observed and fresh Top-K datasets."""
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

STUDY_ID = "relationship_20261101_v1"
PROTOCOL = "docs/plans/PLAN_20261101_RELATIONSHIP_V1.md"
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
    """Require the frozen 12 x 2 x (2 observed + 2 fresh) experiment."""
    jobs, configs = protocol.get("jobs", []), protocol.get("configurations", [])
    if (protocol.get("study_id") != STUDY_ID or protocol.get("execution_target") != "local"
            or len(jobs) != 96 or protocol.get("total_jobs") != 96
            or protocol.get("budget") != {"new_trainings": 96, "wall_time_target_seconds": TARGET_SECONDS}):
        raise ValueError("Relationship identity or exact 96-fit/two-hour budget differs")
    for field in ("input_manifest", "training_evidence"):
        name = protocol.get(field)
        _relative_path(root, name)
        if name not in frozen_files:
            raise ValueError(f"Missing frozen {field}")
    if "study.json" not in frozen_files:
        raise ValueError("Protocol and queue must be frozen")
    artifacts = protocol.get("prediction_artifacts", {})
    if not {"models.json", "predictions.json"} <= set(artifacts):
        raise ValueError("Both models and predictions must be frozen before outcomes")
    for name, digest in artifacts.items():
        _relative_path(root, name)
        if frozen_files.get(name) != digest:
            raise ValueError(f"Prediction artifact is not frozen: {name}")
    configuration = {c["config_id"]: c for c in configs}
    if len(configs) != 12 or len(configuration) != 12:
        raise ValueError("Exactly 12 distinct configurations are required")
    triples = set()
    for point in configs:
        for key in ("C", "rho", "lr"):
            value = point.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid positive finite {key}")
        triple = tuple(point[key] for key in ("C", "rho", "lr"))
        if triple in triples:
            raise ValueError("Duplicate scientific configuration")
        triples.add(triple)
    expected = {(cid, task, cohort, instance) for cid in configuration for task in ("ring", "xor")
                for cohort, instances in (("old", (1, 2)), ("fresh", (3, 4))) for instance in instances}
    identities, ids, inputs, invariants, hashes = set(), set(), {}, {}, {}
    for job in jobs:
        job_id = job.get("job_id", "")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", job_id) or job_id in ids:
            raise ValueError("Each job needs a unique safe identity")
        ids.add(job_id)
        identity = (job.get("config_id"), job.get("task"), job.get("cohort"), job.get("instance"))
        if identity not in expected or identity in identities:
            raise ValueError("Missing, repeated or invalid task/cohort/instance configuration")
        identities.add(identity)
        if (job.get("source") != "new" or job.get("method") != "current"
                or job.get("stage") != "relationship" or job.get("p") != 128):
            raise ValueError("Only new current-method relationship fits at p128 are authorized")
        _relative_path(root / "inputs", job["input"])
        input_name = "inputs/" + Path(job["input"]).as_posix()
        if frozen_files.get(input_name) != job.get("input_sha256"):
            raise ValueError(f"Input is not frozen: {job_id}")
        dataset = (job["task"], job["cohort"], job["instance"])
        data_identity = (job["input"], job["input_sha256"])
        if dataset in inputs and inputs[dataset] != data_identity:
            raise ValueError("A dataset changed input identity across configurations")
        inputs[dataset] = data_identity
        if job["input_sha256"] in hashes and hashes[job["input_sha256"]] != dataset:
            raise ValueError("Distinct dataset identities cannot share an input")
        hashes[job["input_sha256"]] = dataset
        config = job["config"]
        if (config.get("study_id") != STUDY_ID or config.get("job_id") != job_id
                or config.get("protocol_ref") != PROTOCOL
                or config.get("epochs") != 120 or config.get("batch_size") != 64
                or config.get("hidden_dims") != [32, 32] or config.get("device") != "cuda:0"):
            raise ValueError("Worker identity or unchanged 120-epoch recipe differs")
        if any(config[key] != configuration[job["config_id"]][key] for key in ("C", "rho", "lr")):
            raise ValueError("Job hyperparameters differ from its frozen configuration")
        fixed = {key: value for key, value in config.items() if key not in {"C", "rho", "lr", "job_id"}}
        if dataset in invariants and invariants[dataset] != fixed:
            raise ValueError("Paired dataset changes initialization or non-grid settings")
        invariants[dataset] = fixed
        reference = job.get("reference_initialization")
        if job["cohort"] == "old" and not reference:
            raise ValueError("Observed inputs require their original frozen initialization")
        if reference:
            _relative_path(root, reference)
            if reference not in frozen_files:
                raise ValueError("Initialization reference is not frozen")
    if identities != expected or len(inputs) != 8:
        raise ValueError("Full coverage of twelve configurations and eight datasets is required")


def validate_input_manifest(root, protocol):
    manifest = common.read_json(_relative_path(root, protocol["input_manifest"]))
    records = manifest.get("records", [])
    lookup = {record["relative_path"]: record for record in records}
    if len(records) != 8 or len(lookup) != 8:
        raise ValueError("Exactly eight input manifest records are required")
    used = set()
    for job in protocol["jobs"]:
        record = lookup.get(job["input"])
        if (record is None or record.get("sha256") != job["input_sha256"]
                or record.get("init_seed") != job["config"]["seed"]
                or any(record.get(key) != job[key] for key in ("cohort", "task", "p", "instance"))):
            raise ValueError("Job input or initialization differs from its frozen manifest")
        used.add(job["input"])
    if used != set(lookup):
        raise ValueError("Manifest records differ from the scheduled input inventory")


def verify(root, expected):
    protocol = common.verify_frozen(root, expected)
    validate_protocol(root, protocol, common.read_json(root / "freeze.json")["files"])
    validate_input_manifest(root, protocol)
    return protocol


def verify_training_evidence(root, protocol):
    """Recheck sealed historical evidence at controller entry/end only."""
    from experiments.deep_regularization.product_lr_evidence import recheck_sources
    evidence = common.read_json(_relative_path(root, protocol["training_evidence"]))
    if not evidence.get("source_files") or not evidence.get("inventories"):
        raise ValueError("Complete training-evidence hash map and inventories are required")
    recheck_sources(evidence)


def assert_worker_identity(root, job):
    """Check requested and fully resolved parameters before accepting a result."""
    from experiments.deep_regularization.current_method import _resolved_config
    output = root / "jobs" / job["job_id"]
    if common.read_json(output / "requested_config.json") != job["config"]:
        raise ValueError("Executed job configuration differs from the frozen queue")
    envelope = common.read_json(output / "resolved_config.json")
    expected = _resolved_config(root / "inputs" / job["input"], output, job["config"]).to_dict()
    if envelope["config"] != expected:
        raise ValueError("Fully resolved worker parameters differ from the frozen recipe")
    generated = envelope["generated"]
    if (generated["job_identity"].get("study_job_id") != job["job_id"]
            or generated["input_identity"].get("input_sha256") != job["input_sha256"]
            or generated["input_identity"].get("n_features") != 128
            or generated["input_identity"].get("n_rows") != 1000
            or generated["input_identity"].get("n_train") != 800
            or generated["input_identity"].get("n_val") != 0
            or generated["input_identity"].get("n_test") != 200):
        raise ValueError("Resolved input or job identity differs")
    result = common.read_json(output / "result.json")
    if (result.get("completed_epochs") != 120 or result.get("total_epochs") != 120
            or result.get("training_hash") != envelope["training_hash"]):
        raise ValueError("Final epoch or training identity differs")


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
    from experiments.deep_regularization.relationship_report import summarize as write_report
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
            or completion.get("prediction_artifacts") != protocol["prediction_artifacts"]
            or completion.get("training_evidence_sha256") != common.sha(root / protocol["training_evidence"])):
        raise ValueError("Relationship completion identity differs")
    for job in protocol["jobs"]:
        assert_worker_identity(root, job)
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
    verify_training_evidence(root, protocol)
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
        verify_training_evidence(root, protocol)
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
            assert_worker_identity(root, job)
            assert_initial_pairing(root, protocol, job)
            common.accept_job(root, job, expected)
            state.update(completed_jobs=index + 1, worker_pid=None, updated_utc=common.utc())
            common.write_json(root / "run_status.json", state)
            if (index + 1) % 4 == 0:
                summarize(root, protocol, "running")
        verify(root, expected)
        verify_training_evidence(root, protocol)
        summary = summarize(root, protocol, "complete")
        rows = summary["rows"]
        if len(rows) != len(protocol["jobs"]) or {row["job_id"] for row in rows} != {j["job_id"] for j in protocol["jobs"]}:
            raise RuntimeError("Completion requires every frozen job exactly once in the report")
        # Acceptance checks alone do not hash logs; the terminal inventory binds all payloads.
        artifacts = {p.relative_to(root).as_posix(): common.sha(p)
                     for p in (root / "jobs").rglob("*") if p.is_file()}
        reports = [root / "summary.json", root / "SUMMARY.md"] + list(root.glob("*.csv"))
        common.write_json(root / "completion.json", {
            "status": "complete", "completed_jobs": len(protocol["jobs"]), "completed_utc": common.utc(),
            "freeze_sha256": expected, "training_evidence_sha256": common.sha(root / protocol["training_evidence"]),
            "training_evidence_unchanged_verified": True, "prediction_artifacts": protocol["prediction_artifacts"],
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
        from experiments.deep_regularization.relationship_design import prepare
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
            print("Frozen relationship study verified")
        else:
            protocol = verify(root, args.freeze)
            state = common.read_json(root / "run_status.json")["status"]
            if state == "complete":
                raise RuntimeError("Completed reports are frozen; verify them without rewriting")
            summarize(root, protocol, state)


if __name__ == "__main__":
    main()


