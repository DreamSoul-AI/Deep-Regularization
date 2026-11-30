"""One-shot local grid and LassoNet skip attribution; no resume or auto-retry."""
from __future__ import annotations

import argparse
from copy import deepcopy
import itertools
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

STUDY_ID = "grid_skip_20261029_v1"
PROTOCOL = "docs/plans/PLAN_20261029_GRID_SKIP_V1.md"
LEVELS = {"C": [.001, .01, .1], "rho": [.1, 1., 10.], "lr": [.0001, .001, .01]}
TARGET_SECONDS = 7200


def source_paths():
    paths = list((SOURCE_ROOT / "src/deep_regularization").rglob("*.py"))
    paths += [SOURCE_ROOT / "experiments/deep_regularization" / name for name in
              ("study.py", "study_data.py", "current_method.py", "lassonet_reference.py",
               "round2_study.py", "round2_data.py", "lassonet_skip.py", "lassonet_zero_norm.py", "round2_report.py")]
    paths.append(SOURCE_ROOT / PROTOCOL)
    return sorted(paths)


def build_jobs(manifest):
    from experiments.deep_regularization.lassonet_reference import BENCHMARK_PROFILE
    grids, pairs = [], []
    for record in manifest["records"]:
        base = {key: record[key] for key in ("stage", "task", "p", "instance", "fold")}
        base.update(input=record["relative_path"], input_sha256=record["sha256"])
        prefix = f"{record['stage']}_{record['task']}_{record['p']}_i{record['instance']}"
        if record["stage"] == "grid":
            block = []
            for ci, ri, li in itertools.product(range(3), repeat=3):
                point = f"c{ci}_r{ri}_l{li}"
                config = {"C": LEVELS["C"][ci], "rho": LEVELS["rho"][ri], "lr": LEVELS["lr"][li],
                          "seed": record["init_seed"], "device": "cuda:0", "epochs": 120,
                          "batch_size": 64, "hidden_dims": [32, 32], "checkpoint_every": 10,
                          "study_id": STUDY_ID, "job_id": prefix + "_" + point,
                          "protocol_ref": PROTOCOL}
                block.append({**base, "job_id": config["job_id"], "method": "current", "point": point, "config": config})
            grids.append(block)
        elif record["stage"] == "skip":
            pair = []
            for enabled in (True, False):
                point = "skip_on" if enabled else "skip_off"
                config = {"seed": record["init_seed"], "device": "cpu", "runtime_profile": "cpu_reference_v1",
                          "max_sparse_points": 1000, "profile": deepcopy(BENCHMARK_PROFILE),
                          "skip_prediction": enabled}
                pair.append({**base, "job_id": prefix + "_" + point, "method": "lassonet", "point": point, "config": config})
            pairs.append(pair)
        else:
            raise ValueError("Unknown round-two stage")
    if len(grids) != 4 or len(pairs) != 4:
        raise ValueError("Expected four independent grid and four independent skip inputs")
    # Fixed alternating blocks preserve matched skip pairs and complete grids.
    jobs = [job for pair, grid in zip(pairs, grids) for job in pair + grid]
    if len(jobs) != 116 or len({j["job_id"] for j in jobs}) != 116:
        raise ValueError("Exact 116-job budget required")
    return jobs


def prepare(root, verification):
    if root.exists():
        raise FileExistsError(f"New study root must not exist: {root}")
    evidence, proofs = common.validate_verification(verification, execution_target="local")
    for path in source_paths():
        if path.suffix == ".py" and evidence["source_hashes"].get(path.relative_to(SOURCE_ROOT).as_posix()) != common.sha(path):
            raise ValueError(f"Source not covered by successful preflight: {path}")
    from experiments.deep_regularization.round2_data import build_inputs
    import importlib.metadata
    import lassonet
    root.mkdir(parents=True)
    for name in ("source_snapshot", "jobs", "controller_logs", "software_verification"):
        (root / name).mkdir()
    snapshot = root / "source_snapshot"
    for path in source_paths():
        target = snapshot / path.relative_to(SOURCE_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    package = Path(lassonet.__file__).parent
    for path in package.rglob("*.py"):
        target = snapshot / "vendor/lassonet" / path.relative_to(package)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    distribution = importlib.metadata.distribution("lassonet")
    for name in distribution.files or []:
        if Path(name).name.upper() == "LICENSE":
            shutil.copy2(distribution.locate_file(name), snapshot / "vendor/lassonet/LICENSE")
    shutil.copy2(verification, root / "software_verification.json")
    for key, target_name in (("junit", "junit.xml"), ("log", "pytest.log")):
        shutil.copy2(proofs[key], root / "software_verification" / target_name)
    manifest = build_inputs(root / "inputs")
    jobs = build_jobs(manifest)
    protocol = {"study_id": STUDY_ID, "execution_target": "local", "lease": None,
                "created_utc": common.utc(), "environment": common.runtime_identity(),
                "grid_levels": LEVELS, "total_jobs": len(jobs), "jobs": jobs,
                "budget": {"current_trainings": 108, "lassonet_paths": 8, "wall_time_target_seconds": TARGET_SECONDS},
                "runtime_policy": "Check budget before each job; finish active bounded job, then stop; no retry or extension",
                "selection": "No grid winner promotion; fixed epoch120; LassoNet earliest minimum inner-validation loss",
                "pairing": "Same input and initialization seed within every grid and skip pair",
                "failure_policy": "Stop on first software/numeric/resource/incomplete-path failure; retain all evidence",
                "skip_scope": "Direct additive skip prediction on/off; retain original theta, hierarchy, prox, optimizers and path",
                "lassonet_numerics": "Official 0.0.20 plus identical local zero-norm radial fallback in both arms; activation counted",
                "deferred": ["current-method skip transfer", "other LassoNet modifications", "RF500", "recipe confirmation"]}
    common.write_json(root / "study.json", protocol)
    files = [root / "study.json", root / "software_verification.json"]
    for directory in (snapshot, root / "inputs", root / "software_verification"):
        files += [p for p in directory.rglob("*") if p.is_file()]
    common.write_json(root / "freeze.json", {"created_utc": common.utc(),
                      "files": {p.relative_to(root).as_posix(): common.sha(p) for p in sorted(files)}})
    freeze = common.sha(root / "freeze.json")
    common.write_json(root / "run_status.json", {"study_id": STUDY_ID, "status": "prepared", "total_jobs": 116,
                      "completed_jobs": 0, "freeze_sha256": freeze})
    (root / "README.md").write_text("# Grid and skip-connection study\n\nRead `run_status.json` for actual status, "
        "`SUMMARY.md` for results, and `study.json` for the exact116-job scope. The frozen protocol is in "
        "`source_snapshot/docs/plans/PLAN_20261029_GRID_SKIP_V1.md`. No automatic retry or resume.\n", encoding="utf-8")
    summarize(root, protocol, "prepared")
    return {"status": "prepared", "root": str(root), "freeze_sha256": freeze, "total_jobs": 116}


def verify(root, expected):
    protocol = common.verify_frozen(root, expected)
    if protocol["study_id"] != STUDY_ID or len(protocol["jobs"]) != 116 or protocol["grid_levels"] != LEVELS:
        raise ValueError("Round-two budget or identity mismatch")
    return protocol


def summarize(root, protocol, state):
    from experiments.deep_regularization.round2_report import write_report
    rows = []
    for job in protocol["jobs"]:
        if not (root / "jobs" / job["job_id"] / "accepted_job.json").exists():
            continue
        result, _ = common.verified_job_result(root, job, verify_payloads=state == "complete",
                                              expected=common.sha(root / "freeze.json"))
        evaluation, native = result["evaluation"], result["native_prediction"]
        row = {key: job[key] for key in ("job_id", "stage", "task", "p", "instance", "method", "point")}
        row.update(recall_at_2=evaluation["recall_at_k"],
                   recall_lower=evaluation.get("recall_at_k_lower", evaluation["recall_at_k"]),
                   recall_upper=evaluation.get("recall_at_k_upper", evaluation["recall_at_k"]),
                   test_auc=native["test"]["auc"], test_accuracy=native["test"]["accuracy"],
                   train_auc=native["train"]["auc"], elapsed_seconds=result["elapsed_seconds"],
                   optimizer_steps=result.get("optimizer_steps", result.get("global_step")))
        if job["stage"] == "grid":
            row.update({key: job["config"][key] for key in LEVELS})
        else:
            row["skip_prediction"] = job["config"]["skip_prediction"]
            row.update(path_points=result["path_points"], sparse_points=result["sparse_points"],
                       total_epochs=result["total_epochs"], prox_boundary_guard=result["prox_boundary_guard"])
        rows.append(row)
    write_report(root, protocol, rows, state)
    return rows


def worker(root, job_id, expected):
    if not Path(__file__).resolve().is_relative_to(root / "source_snapshot"):
        raise RuntimeError("Execute frozen snapshot workers only")
    protocol = verify(root, expected)
    job = next(j for j in protocol["jobs"] if j["job_id"] == job_id)
    source = root / "inputs" / job["input"]
    if common.sha(source) != job["input_sha256"]:
        raise ValueError("Worker input identity differs")
    if job["method"] == "current":
        from experiments.deep_regularization.current_method import run_current_job
        result = run_current_job(source, root / "jobs" / job_id, job["config"])
    else:
        from experiments.deep_regularization.lassonet_skip import run_lassonet_skip_job
        result = run_lassonet_skip_job(source, root / "jobs" / job_id, job["config"])
    if result["status"] not in common.SUCCESS:
        raise RuntimeError(f"Worker stopped: {result['status']}; no retry")


def stop_owned_child(child):
    if child is None or child.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(child.pid), "/T", "/F"], check=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)
        child.wait(timeout=15)
    else:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=15)


def verify_skip_pair(root, protocol, job, expected):
    """Accept an off arm only when its recorded starting conditions match on."""
    if job["stage"] != "skip" or job["config"]["skip_prediction"]:
        return
    paired = [candidate for candidate in protocol["jobs"]
              if candidate["stage"] == "skip" and candidate["input"] == job["input"]
              and candidate["config"]["skip_prediction"]]
    if len(paired) != 1:
        raise ValueError("Skip pair requires exactly one on arm")
    on, _ = common.verified_job_result(root, paired[0], verify_payloads=True, expected=expected)
    off = common.read_json(root / "jobs" / job["job_id"] / "result.json")
    for key in ("input_sha256", "initial_parameter_hashes", "initial_parameters_sha256",
                "initial_torch_rng_sha256", "preprocessing"):
        if key not in on or key not in off or on[key] != off[key]:
            raise ValueError(f"Skip pair starting conditions differ: {key}")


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
             "total_jobs": 116, "completed_jobs": 0, "freeze_sha256": expected, "worker_pid": None}
    previous = signal.getsignal(signal.SIGTERM)
    def interrupted(signum, frame):
        raise InterruptedError(f"Controller received signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    try:
        awake = common.acquire_keep_awake(protocol)
        state["keep_awake"] = {"system_required": awake, "display_required": False, "scope": "controller_lifetime"}
        for index, job in enumerate(protocol["jobs"]):
            elapsed = time.monotonic() - started
            reserve = 180 if job["method"] == "lassonet" else 60
            if elapsed + reserve > TARGET_SECONDS:
                raise common.StudyBudgetReached("Two-hour target reached; remaining jobs stay unstarted")
            state.update(current_job=job["job_id"], updated_utc=common.utc(), elapsed_seconds=elapsed)
            common.write_json(root / "run_status.json", state)
            print(f"{common.utc()} {index + 1}/116 {job['job_id']}", flush=True)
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
            config_path = output / ("requested_config.json" if job["method"] == "current" else "result.json")
            recorded = common.read_json(config_path)
            if (recorded if job["method"] == "current" else recorded["config"]) != job["config"]:
                raise ValueError("Executed job configuration differs from the frozen queue")
            verify_skip_pair(root, protocol, job, expected)
            common.accept_job(root, job, expected)
            state.update(completed_jobs=index + 1, worker_pid=None, updated_utc=common.utc())
            common.write_json(root / "run_status.json", state)
            summarize(root, protocol, "running")
        verify(root, expected)
        rows = summarize(root, protocol, "complete")
        if len(rows) != 116:
            raise RuntimeError("Completion requires all116 accepted jobs")
        artifact_hashes = {p.relative_to(root).as_posix(): common.sha(p) for p in (root / "jobs").rglob("*") if p.is_file()}
        common.write_json(root / "completion.json", {"status": "complete", "completed_jobs": 116,
            "completed_utc": common.utc(), "freeze_sha256": expected, "summary_sha256": common.sha(root / "summary.json"),
            "summary_markdown_sha256": common.sha(root / "SUMMARY.md"), "job_artifact_hashes": artifact_hashes,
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
    parser.add_argument("--verification", type=Path)
    parser.add_argument("--freeze")
    parser.add_argument("--job")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "prepare":
        if args.verification is None:
            parser.error("prepare needs successful preflight evidence")
        print(json.dumps(prepare(root, args.verification.resolve()), indent=2))
    elif args.action == "run":
        run(root, args.freeze)
    elif args.action == "worker":
        worker(root, args.job, args.freeze)
    elif args.action == "verify":
        verify(root, args.freeze)
        print("Frozen study verified")
    else:
        summarize(root, common.read_json(root / "study.json"), common.read_json(root / "run_status.json")["status"])


if __name__ == "__main__":
    main()
