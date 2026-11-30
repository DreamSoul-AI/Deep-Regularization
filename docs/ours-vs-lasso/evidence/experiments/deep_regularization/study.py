"""Frozen, serial A1/B1 controller. No automatic retries or budget extensions."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET

SOURCE_ROOT = Path(__file__).resolve().parents[2]
for location in (SOURCE_ROOT, SOURCE_ROOT / "src", SOURCE_ROOT / "vendor"):
    sys.path.insert(0, str(location))

STUDY_ID = "parameter_lassonet_20261028_v1"
ANCHOR = {"C": 0.003171730342473674, "rho": 0.18857002282120344,
          "lr": 0.0020843627765860726}
SUCCESS = {"complete_audited", "completed"}
PACKAGE_NAMES = ("numpy", "scipy", "torch", "scikit-learn", "lassonet")


class StudyBudgetReached(RuntimeError):
    """A fixed paid-runtime deadline was reached; never auto-extend it."""


def utc_datetime(value, field):
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (ValueError, TypeError, AttributeError) as error:
        raise ValueError(f"Lease {field} must be an explicit UTC timestamp") from error
    if parsed.tzinfo is None or parsed.utcoffset().total_seconds() != 0:
        raise ValueError(f"Lease {field} must include UTC Z or +00:00")
    return parsed


def validate_lease(path):
    lease = read_json(path)
    if lease.get("provider") != "AutoDL":
        raise ValueError("Only the user-authorized AutoDL lease is permitted")
    rate, cap = lease.get("hourly_rate_cny"), lease.get("max_cost_cny")
    if (type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0
            or type(cap) not in (int, float) or not math.isfinite(cap) or not .5 < cap <= 20):
        raise ValueError("Lease must have a positive hourly price and at most CNY20 total cap")
    start = utc_datetime(lease.get("billing_started_utc"), "billing_started_utc")
    stop = utc_datetime(lease.get("shutdown_deadline_utc"), "shutdown_deadline_utc")
    controller = utc_datetime(lease.get("controller_deadline_utc"), "controller_deadline_utc")
    now = datetime.now(timezone.utc)
    if not start <= now < controller < stop or (stop - controller).total_seconds() < 300:
        raise ValueError("Lease must be active, with at least five minutes between controller and provider shutdown")
    worst_bill = rate * (stop - start).total_seconds() / 3600
    if worst_bill > min(19.5, cap - .5):
        raise ValueError("Lease worst-case bill exceeds the CNY19.5 limit or remaining 0.5-yuan cushion")
    return {**lease, "planned_max_bill_cny": worst_bill,
            "budget_policy": "No extension or automatic retry; provider shutdown remains the hard limit"}


def remaining_controller_seconds(protocol):
    target = protocol.get("execution_target")
    if target == "local":
        if protocol.get("lease") is not None:
            raise ValueError("Local execution must not carry a rental lease")
        return None
    if target != "autodl":
        raise ValueError("An explicit local or autodl execution target is required")
    deadline = utc_datetime(protocol["lease"]["controller_deadline_utc"], "controller_deadline_utc")
    remaining = (deadline - datetime.now(timezone.utc)).total_seconds()
    if remaining <= 0:
        raise StudyBudgetReached("Paid-runtime controller deadline reached; remaining jobs stay unstarted")
    return remaining


def source_paths():
    paths = list((SOURCE_ROOT / "src/deep_regularization").rglob("*.py"))
    paths += [SOURCE_ROOT / "experiments/deep_regularization" / name for name in
              ("study.py", "study_data.py", "current_method.py", "lassonet_reference.py")]
    paths += [SOURCE_ROOT / "docs/plans/PLAN_20261028_PARAMETER_LASSONET_V1.md"]
    return sorted(paths)


def runtime_identity():
    """Record actual hardware/runtime, excluding varying free memory."""
    import torch
    environment = {name: importlib.metadata.version(name) for name in PACKAGE_NAMES}
    environment.update(python=sys.version, executable=str(Path(sys.executable).resolve()),
                       platform=platform.platform(), machine=platform.machine(),
                       cuda_available=torch.cuda.is_available(), cuda_runtime=torch.version.cuda,
                       cudnn_version=torch.backends.cudnn.version())
    if environment["cuda_available"]:
        device = torch.cuda.get_device_properties(0)
        environment["cuda_device"] = {"name": device.name, "capability": [device.major, device.minor],
                                      "total_memory": device.total_memory}
        try:
            environment["cuda_driver"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True, timeout=10).strip()
        except (OSError, subprocess.SubprocessError) as error:
            raise RuntimeError("Cannot verify the CUDA driver before a frozen study") from error
    return environment


def validate_verification(verification, execution_target="autodl"):
    """Read test evidence and source identities; a claimed pass alone is insufficient."""
    if execution_target not in {"local", "autodl"}:
        raise ValueError("Execution target must be local or autodl")
    systems = {"Linux"} if execution_target == "autodl" else {"Windows", "Linux"}
    if platform.system() not in systems or sys.version_info[:2] != (3, 10):
        raise RuntimeError(f"{execution_target} preparation requires Python3.10 on {sorted(systems)}")
    verification = Path(verification).resolve()
    evidence = read_json(verification)
    if evidence.get("execution_target") != execution_target:
        raise ValueError("Preflight execution target differs from the requested study target")
    tests = evidence.get("tests", {})
    if (evidence.get("schema") != 1 or evidence.get("status") != "passed"
            or any(tests.get(k) != 0 for k in ("failures", "errors", "skipped", "returncode"))
            or not isinstance(tests.get("collected"), int) or tests["collected"] <= 0
            or tests.get("passed") != tests["collected"]):
        raise ValueError("Preflight must establish a positive full test count with no failures/errors/skips")
    proofs = {}
    for kind in ("junit", "log"):
        path = (verification.parent / tests[f"{kind}_path"]).resolve()
        if sha(path) != tests.get(f"{kind}_sha256"):
            raise ValueError(f"Preflight {kind} evidence hash differs")
        proofs[kind] = path
    xml = ET.parse(proofs["junit"]).getroot()
    cases = list(xml.iter("testcase"))
    if (len(cases) != tests["collected"] or any(list(xml.iter(kind)) for kind in ("failure", "error", "skipped"))):
        raise ValueError("JUnit evidence disagrees with the required all-pass, zero-skip preflight")
    required_sources = set(source_paths()) | {SOURCE_ROOT / "pyproject.toml"}
    required_sources.update((SOURCE_ROOT / "experiments/deep_regularization").glob("*.py"))
    source_hashes = evidence.get("source_hashes", {})
    if not all(source_hashes.get(p.relative_to(SOURCE_ROOT).as_posix()) == sha(p) for p in required_sources):
        raise ValueError("Preflight source hashes do not cover the current study implementation")
    required_tests = set((SOURCE_ROOT / "tests/deep_regularization").rglob("*.py"))
    required_tests.update((SOURCE_ROOT / "tests/study").rglob("*.py"))
    required_tests.update(p for p in (SOURCE_ROOT / "tests/fixtures/deep_regularization").rglob("*")
                          if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc")
    test_hashes = evidence.get("test_hashes", {})
    if not all(test_hashes.get(p.relative_to(SOURCE_ROOT).as_posix()) == sha(p) for p in required_tests):
        raise ValueError("Preflight test/reference hashes do not cover current verification inputs")
    for mapping in (source_hashes, test_hashes):
        for name, digest in mapping.items():
            path = (SOURCE_ROOT / name).resolve()
            if not path.is_relative_to(SOURCE_ROOT) or sha(path) != digest:
                raise ValueError(f"Preflight checked file has changed: {name}")
    packages = {name: importlib.metadata.version(name) for name in PACKAGE_NAMES}
    if any(evidence.get("packages", {}).get(name) != version for name, version in packages.items()):
        raise ValueError("Preflight package versions differ from the execution environment")
    python = evidence.get("python", {})
    if (python.get("version") not in (sys.version, platform.python_version())
            or Path(python.get("executable", "")).resolve() != Path(sys.executable).resolve()):
        raise ValueError("Preflight Python identity differs")
    import torch
    if (not torch.cuda.is_available() or torch.cuda.mem_get_info(0)[0] < 2048 * 1024**2
            or evidence.get("cuda", {}).get("available") is not True):
        raise RuntimeError("Preflight and startup both require CUDA with at least 2048 MiB free")
    if execution_target == "autodl":
        manifest = SOURCE_ROOT / "bundle_manifest.json"
        if not manifest.is_file() or sha(manifest) != evidence.get("bundle_manifest_sha256"):
            raise ValueError("Preflight bundle manifest identity differs")
    elif evidence.get("bundle_manifest_sha256") is not None:
        raise ValueError("Local preflight must identify the checked sources directly, without a rental bundle manifest")
    return evidence, proofs


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def parameter_points():
    points = [{"point": "anchor", **ANCHOR}]
    for key, values in (("C", (0.001, 0.1)), ("rho", (0.1, 10.)),
                        ("lr", (0.0001, 0.01))):
        for label, value in zip(("low", "high"), values):
            points.append({"point": f"{key}_{label}", **ANCHOR, key: value})
    return points


def build_jobs(records, profile):
    """The fixed schedule is independent of all outcomes and support scores."""
    jobs = []
    for record in records:
        base = {k: record[k] for k in ("stage", "task", "p", "instance", "fold")}
        common = {"seed": record["init_seed"], "device": "cuda:0"}
        points = parameter_points() if record["stage"] == "A1" else [parameter_points()[0]]
        for point in points:
            name = "_".join(str(base[k]) for k in ("stage", "task", "p", "instance", "fold"))
            name += "_current_" + point["point"]
            jobs.append({**base, "job_id": name, "method": "current", "point": point["point"],
                         "input": record["input_path"], "input_sha256": record["sha256"],
                         "config": {**common, **{k: point[k] for k in ANCHOR},
                                    "epochs": 120, "batch_size": 64, "hidden_dims": [32, 32],
                                    "checkpoint_every": 10, "study_id": STUDY_ID, "job_id": name}})
        if record["stage"] == "B1":
            name = "_".join(str(base[k]) for k in ("stage", "task", "p", "instance", "fold")) + "_lassonet"
            jobs.append({**base, "job_id": name, "method": "lassonet", "point": "reference",
                         "input": record["input_path"], "input_sha256": record["sha256"],
                         "config": {**common, "device": "cpu", "runtime_profile": "cpu_reference_v1",
                                    "max_sparse_points": 1000, "profile": profile}})
    counts = Counter((j["stage"], j["method"]) for j in jobs)
    if counts != {("A1", "current"): 168, ("B1", "current"): 48, ("B1", "lassonet"): 48}:
        raise ValueError(f"Unexpected study budget: {counts}")
    if len({j["job_id"] for j in jobs}) != 264:
        raise ValueError("Duplicate job identities")
    return jobs


def prepare(root, verification, lease_path=None, execution_target="autodl"):
    if execution_target not in {"local", "autodl"}:
        raise ValueError("Execution target must be local or autodl")
    if execution_target == "autodl" and lease_path is None:
        raise ValueError("AutoDL preparation requires the approved rental lease")
    if execution_target == "local" and lease_path is not None:
        raise ValueError("Local preparation does not use a rental lease")
    _, proofs = validate_verification(verification, execution_target)
    lease = validate_lease(lease_path) if execution_target == "autodl" else None
    from experiments.deep_regularization.study_data import prepare_data
    from experiments.deep_regularization.lassonet_reference import BENCHMARK_PROFILE
    import lassonet
    root.mkdir(parents=True, exist_ok=False)
    (root / "jobs").mkdir()
    (root / "controller_logs").mkdir()
    snapshot = root / "source_snapshot"
    snapshot.mkdir()
    # Only scoped software, never historical trainers or result payloads.
    for path in source_paths():
        target = snapshot / path.relative_to(SOURCE_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    vendor = Path(lassonet.__file__).parent
    for path in vendor.rglob("*.py"):
        target = snapshot / "vendor/lassonet" / path.relative_to(vendor)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    package_dist = importlib.metadata.distribution("lassonet")
    for file in package_dist.files or []:
        if file.name.upper().startswith(("LICENSE", "COPYING")):
            source = Path(package_dist.locate_file(file))
            target = snapshot / "vendor/lassonet" / file.name
            shutil.copy2(source, target)
    shutil.copy2(verification, root / "software_verification.json")
    if lease_path is not None:
        shutil.copy2(lease_path, root / "autodl_lease.json")
    evidence_dir = root / "software_verification"
    evidence_dir.mkdir()
    for name, path in proofs.items():
        shutil.copy2(path, evidence_dir / ("junit.xml" if name == "junit" else "pytest.log"))
    if execution_target == "autodl":
        shutil.copy2(SOURCE_ROOT / "bundle_manifest.json", evidence_dir / "bundle_manifest.json")
    data = prepare_data(root / "inputs")
    jobs = build_jobs(data["records"], BENCHMARK_PROFILE)
    environment = runtime_identity()
    protocol = {"schema": 1, "study_id": STUDY_ID, "created_utc": utc(),
                "authorization": ("User approved A1+B1 implementation/run, then explicitly requested local execution after AutoDL provisioning was unavailable"
                                  if execution_target == "local" else
                                  "User approved A1+B1 implementation/run and AutoDL execution under the CNY20 total cap"),
                "budget": {"A1_current": 168, "B1_current": 48, "B1_lassonet_paths": 48},
                "devices": {"current": "cuda:0", "lassonet": "cpu"}, "environment": environment, "jobs": jobs,
                "execution_target": execution_target,
                "execution": {"location": execution_target, "rental_lease": lease is not None,
                              "controller_os_shutdown": False},
                "parameter_points": parameter_points(), "lassonet_profile": BENCHMARK_PROFILE,
                "failure_policy": "Stop entire study on first failed or incomplete job; no retries",
                "deferred": ["A2 interactions", "B2 path ablation", "hybrid", "RF500", "recipe promotion"],
                "prediction_policy": {"current": "fixed final epoch 120",
                                      "lassonet": "minimum inner-validation loss along full path; earliest tie"}}
    if lease is not None:
        protocol["lease"] = lease
    write_json(root / "study.json", protocol)
    frozen = [root / "study.json", root / "software_verification.json"]
    if lease is not None:
        frozen.append(root / "autodl_lease.json")
    frozen += sorted(evidence_dir.rglob("*"))
    frozen += sorted(snapshot.rglob("*")) + sorted((root / "inputs").rglob("*"))
    identities = {p.relative_to(root).as_posix(): sha(p) for p in frozen if p.is_file()}
    write_json(root / "freeze.json", {"created_utc": utc(), "files": identities})
    write_json(root / "run_status.json", {"status": "prepared", "study_id": STUDY_ID,
               "total_jobs": len(jobs), "completed_jobs": 0, "freeze_sha256": sha(root / "freeze.json")})
    (root / "README.md").write_text(
        "# Parameter diagnostics and matched LassoNet reference\n\n"
        "Authorized A1+B1 study. Start with `run_status.json` for actual status, "
        "`study.json` for the exact 264-job budget, and `source_snapshot/docs/plans/"
        "PLAN_20261028_PARAMETER_LASSONET_V1.md` for the frozen protocol.\n\n"
        "`SUMMARY.md` and `summary.json` are updated after completed jobs and are provisional "
        "until `completion.json` exists. `inputs/` contains shared immutable splits; "
        "`jobs/` contains per-job diagnostics, predictions and retained checkpoints. "
        "No historical results are changed or reused as new training.\n", encoding="utf-8")
    return {"status": "prepared", "root": str(root), "freeze_sha256": sha(root / "freeze.json")}


def verify_frozen(root, expected):
    if sha(root / "freeze.json") != expected:
        raise ValueError("Freeze identity differs from the launch identity")
    freeze = read_json(root / "freeze.json")
    for name, digest in freeze["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or sha(path) != digest:
            raise ValueError(f"Frozen file changed: {name}")
    protocol = read_json(root / "study.json")
    actual = runtime_identity()
    if actual != protocol["environment"]:
        changed = sorted(key for key in set(actual) | set(protocol["environment"])
                         if actual.get(key) != protocol["environment"].get(key))
        raise ValueError(f"Runtime or hardware identity differs: {changed}")
    return protocol


def _inside(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Artifact path escapes study: {relative}")
    return path


def verified_job_result(root, job, *, acceptance_required=True, verify_payloads=True, expected=None):
    """Verify terminal outputs before including a job in a scientific summary."""
    output = root / "jobs" / job["job_id"]
    result_path = output / "result.json"
    status_path = output / ("run_status.json" if job["method"] == "current" else "status.json")
    result, status = read_json(result_path), read_json(status_path)
    if (result.get("status") not in SUCCESS or status.get("status") != result["status"]
            or result.get("input_sha256") != job["input_sha256"]):
        raise ValueError(f"Job terminal status/input/result disagree: {job['job_id']}")
    completion_path = output / "completion.json"
    completion = read_json(completion_path)
    if completion.get("result_sha256") != sha(result_path):
        raise ValueError(f"Job result hash differs: {job['job_id']}")
    if job["method"] == "current" and verify_payloads:
        if (completion.get("audit_sha256") != sha(output / "audit.json")
                or completion.get("predictions_sha256") != sha(output / "native_predictions.npz")
                or read_json(output / "audit.json").get("status") != "pass"):
            raise ValueError(f"Current-method audit or prediction identity differs: {job['job_id']}")
        pointer = read_json(output / "checkpoints/latest.json")
        if completion.get("final_checkpoint_id") != pointer.get("final", {}).get("checkpoint_id"):
            raise ValueError(f"Current-method final checkpoint identity differs: {job['job_id']}")
        from deep_regularization.artifacts import CheckpointStore
        CheckpointStore(output, pointer["identity"], keep_last=2).load("final")
    elif job["method"] == "lassonet" and verify_payloads:
        if completion.get("status") != "completed" or completion.get("input_sha256") != job["input_sha256"]:
            raise ValueError(f"LassoNet completion identity differs: {job['job_id']}")
        artifacts = completion.get("artifact_hashes", {})
        required = {"result.json", "status.json", "resolved_config.json", "path.jsonl", "initial_state.pt",
                    "dense_state.pt", "best_validation_state.pt", "final_path_state.pt", "scores.npz", "predictions.npz"}
        if not required <= set(artifacts):
            raise ValueError(f"LassoNet completion is missing artifacts: {job['job_id']}")
        for name, digest in artifacts.items():
            if sha(_inside(output, name)) != digest:
                raise ValueError(f"LassoNet artifact changed: {job['job_id']}/{name}")
    identities = {"job_id": job["job_id"], "input_sha256": job["input_sha256"],
                  "result_sha256": sha(result_path), "status_sha256": sha(status_path),
                  "completion_sha256": sha(completion_path)}
    if acceptance_required:
        accepted = read_json(output / "accepted_job.json")
        if (accepted.get("status") != "accepted"
                or any(accepted.get(key) != value for key, value in identities.items())
                or (expected is not None and accepted.get("freeze_sha256") != expected)):
            raise ValueError(f"Accepted job identity differs: {job['job_id']}")
    return result, identities


def accept_job(root, job, expected):
    result, identities = verified_job_result(root, job, acceptance_required=False)
    accepted = root / "jobs" / job["job_id"] / "accepted_job.json"
    if accepted.exists():
        raise RuntimeError(f"Job was already accepted: {job['job_id']}")
    write_json(accepted, {"schema": 1, "status": "accepted", "accepted_utc": utc(),
                          "freeze_sha256": expected, **identities})
    return result


def summarize(root, protocol, state):
    groups = defaultdict(list)
    rows = []
    for job in protocol["jobs"]:
        path = root / "jobs" / job["job_id"] / "accepted_job.json"
        if not path.exists():
            continue
        result, _ = verified_job_result(root, job, verify_payloads=state == "complete",
                                       expected=sha(root / "freeze.json"))
        evaluation = result.get("evaluation", {})
        native = result.get("native_prediction", {})
        row = {k: job[k] for k in ("job_id", "stage", "task", "p", "instance", "fold", "method", "point")}
        row.update(recall_at_2=evaluation.get("recall_at_k"),
                   recall_lower=evaluation.get("recall_at_k_lower", evaluation.get("recall_at_k")),
                   recall_upper=evaluation.get("recall_at_k_upper", evaluation.get("recall_at_k")),
                   boundary_tie=bool(evaluation.get("boundary_crossed_by_tie", False)),
                   test_auc=native.get("test", {}).get("auc"),
                   test_accuracy=native.get("test", {}).get("accuracy"),
                   elapsed_seconds=result.get("elapsed_seconds"))
        if row["recall_at_2"] is None:
            raise ValueError(f"Missing fixed readout in completed result: {path}")
        rows.append(row)
        key = tuple(row[k] for k in ("stage", "task", "p", "method", "point", "instance"))
        groups[key].append(row)
    summary_rows = []
    for key, values in sorted(groups.items()):
        row = dict(zip(("stage", "task", "p", "method", "point", "instance"), key))
        row["completed_folds"] = len(values)
        row["boundary_tie_folds"] = sum(x["boundary_tie"] for x in values)
        for metric in ("recall_at_2", "recall_lower", "recall_upper", "test_auc", "test_accuracy", "elapsed_seconds"):
            measured = [x[metric] for x in values if x[metric] is not None]
            row[metric] = sum(measured) / len(measured) if measured else None
        summary_rows.append(row)
    instance_groups = defaultdict(list)
    for row in summary_rows:
        if row["completed_folds"] == 6:
            instance_groups[tuple(row[k] for k in ("stage", "task", "p", "method", "point"))].append(row)
    aggregates = []
    for key, values in sorted(instance_groups.items()):
        row = dict(zip(("stage", "task", "p", "method", "point"), key))
        row.update(complete_instances=len(values), expected_instances=2,
                   provisional=len(values) != 2, weighting="equal independent-instance means")
        for metric in ("recall_at_2", "recall_lower", "recall_upper", "test_auc", "test_accuracy", "elapsed_seconds"):
            measured = [x[metric] for x in values if x[metric] is not None]
            row[metric] = sum(measured) / len(measured) if measured else None
        aggregates.append(row)
    indexed = {(r["stage"], r["task"], r["p"], r["instance"], r["fold"], r["method"], r["point"]): r for r in rows}
    contrasts = defaultdict(list)
    for row in rows:
        if row["stage"] == "A1" and row["point"] != "anchor":
            key = ("A1", row["task"], row["p"], row["instance"], row["fold"], "current", "anchor")
            contrast = row["point"] + " minus anchor"
        elif row["stage"] == "B1" and row["method"] == "lassonet":
            key = ("B1", row["task"], row["p"], row["instance"], row["fold"], "current", "anchor")
            contrast = "lassonet minus current"
        else:
            continue
        if key in indexed:
            reference = indexed[key]
            value = {metric: (row[metric] - reference[metric] if row[metric] is not None and reference[metric] is not None else None)
                     for metric in ("recall_at_2", "test_auc", "test_accuracy")}
            contrasts[(row["stage"], row["task"], row["p"], row["instance"], contrast)].append(value)
    paired = []
    for key, values in sorted(contrasts.items()):
        row = dict(zip(("stage", "task", "p", "instance", "contrast"), key))
        row["paired_folds"] = len(values)
        for metric in ("recall_at_2", "test_auc", "test_accuracy"):
            measured = [x[metric] for x in values if x[metric] is not None]
            row[metric + "_difference"] = sum(measured) / len(measured) if measured else None
        paired.append(row)
    write_json(root / "summary.json", {"status": state, "updated_utc": utc(),
               "completed_jobs": len(rows), "total_jobs": 264, "per_instance": summary_rows,
               "aggregate_complete_instances": aggregates,
               "paired_differences_per_instance": paired, "jobs": rows})
    lines = ["# A1/B1 study results", "", f"Status: **{state}**. Completed {len(rows)}/264 jobs.", "",
             "Each instance is one independent dataset; its six folds overlap. Partial rows are provisional.", "",
             "| Stage | Task | p | Method | Point | Instance | Folds | Recall@2 | Tie bounds | Test AUC |",
             "|---|---|---:|---|---|---:|---:|---:|---:|---:|"]
    for row in summary_rows:
        auc = "NA" if row["test_auc"] is None else f'{row["test_auc"]:.4f}'
        lines.append(f'| {row["stage"]} | {row["task"]} | {row["p"]} | {row["method"]} | '
                     f'{row["point"]} | {row["instance"]} | {row["completed_folds"]}/6 | '
                     f'{row["recall_at_2"]:.4f} | {row["recall_lower"]:.4f}–{row["recall_upper"]:.4f} | {auc} |')
    if paired:
        lines += ["", "| Stage | Task | p | Instance | Paired contrast | Folds | Recall difference |",
                  "|---|---|---:|---:|---|---:|---:|"]
        for row in paired:
            lines.append(f'| {row["stage"]} | {row["task"]} | {row["p"]} | {row["instance"]} | '
                         f'{row["contrast"]} | {row["paired_folds"]}/6 | {row["recall_at_2_difference"]:+.4f} |')
    if aggregates:
        lines += ["", "Only instances with all six accepted folds enter the equal-instance aggregate; "
                  "a one-instance row remains provisional.", "",
                  "| Stage | Task | p | Method | Point | Complete instances | Mean Recall@2 |",
                  "|---|---|---:|---|---|---:|---:|"]
        for row in aggregates:
            lines.append(f'| {row["stage"]} | {row["task"]} | {row["p"]} | {row["method"]} | '
                         f'{row["point"]} | {row["complete_instances"]}/2 | {row["recall_at_2"]:.4f} |')
    lines += ["", "A1 estimates conditional effects around trial8, not global optimality. "
              "B1 compares whole pipelines on shared data, not isolated architecture effects or equal compute. "
              "Current predictions use epoch120; LassoNet predictions use inner-validation selection. "
              "Top2 recovery uses final effective gates or removal-lambda scores respectively. "
              "Tie bounds give the minimum/maximum recovery under arbitrary boundary-tie ordering; "
              "original-ID ordering can favor the low-numbered true features and is not evidence of separation. "
              "Current runs on GPU and LassoNet on CPU; runtime is descriptive. "
              "No RF500 refit or truth-selected epoch is used.", ""]
    (root / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    return rows


def worker(root, job_id, expected):
    if not Path(__file__).resolve().is_relative_to(root / "source_snapshot"):
        raise RuntimeError("Workers must execute the frozen source_snapshot controller")
    protocol = verify_frozen(root, expected)
    job = next(j for j in protocol["jobs"] if j["job_id"] == job_id)
    input_path = root / "inputs" / job["input"]
    if sha(input_path) != job["input_sha256"]:
        raise ValueError("Worker input differs")
    output = root / "jobs" / job_id
    if job["method"] == "current":
        from experiments.deep_regularization.current_method import run_current_job
        result = run_current_job(input_path, output, job["config"])
    else:
        from experiments.deep_regularization.lassonet_reference import run_lassonet_job
        result = run_lassonet_job(input_path, output, job["config"])
    if result["status"] not in SUCCESS:
        raise RuntimeError(f'Job ended {result["status"]}; no retry')


def stop_child(child):
    """Do not release controller ownership while a child may still be alive."""
    if child is None or child.poll() is not None:
        return {"worker_stopped": True}
    try:
        child.terminate()
        try:
            child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=15)
        return {"worker_stopped": child.poll() is not None, "worker_exit_code": child.poll()}
    except Exception as error:
        return {"worker_stopped": child.poll() is not None,
                "worker_stop_error": f"{type(error).__name__}: {error}"}


def _set_thread_execution_state(flags):
    import ctypes
    function = ctypes.WinDLL("kernel32", use_last_error=True).SetThreadExecutionState
    function.argtypes = [ctypes.c_uint32]
    function.restype = ctypes.c_uint32
    return function(flags)


def acquire_keep_awake(protocol):
    """Prevent system sleep only for this local Windows controller thread."""
    if protocol["execution_target"] != "local" or platform.system() != "Windows":
        return False
    # ES_CONTINUOUS | ES_SYSTEM_REQUIRED; deliberately no display-awake flag.
    if not _set_thread_execution_state(0x80000001):
        raise RuntimeError("Cannot establish process-scoped Windows keep-awake; no study jobs started")
    return True


def release_keep_awake(active):
    if active and not _set_thread_execution_state(0x80000000):
        raise RuntimeError("Cannot clear controller keep-awake request; Windows clears it when this process exits")


def run(root, expected):
    protocol = verify_frozen(root, expected)
    if read_json(root / "run_status.json")["status"] != "prepared":
        raise RuntimeError("Study already started; automatic continuation or retry is forbidden")
    if not Path(__file__).resolve().is_relative_to(root / "source_snapshot"):
        raise RuntimeError("Launch the frozen source_snapshot controller")
    lock_path = root / "controller.lock"
    with lock_path.open("x", encoding="utf-8") as stream:
        json.dump({"pid": os.getpid(), "started_utc": utc(), "freeze_sha256": expected}, stream)
    state = {"status": "running", "controller_pid": os.getpid(), "started_utc": utc(),
             "freeze_sha256": expected, "total_jobs": 264, "completed_jobs": 0}
    started = time.monotonic()
    child = None
    keep_awake_active = False
    previous_sigterm = signal.getsignal(signal.SIGTERM)
    def interrupted(signum, frame):
        raise InterruptedError(f"Controller received signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    try:
        keep_awake_active = acquire_keep_awake(protocol)
        state["keep_awake"] = {"system_required": keep_awake_active, "display_required": False,
                               "scope": "controller_thread_lifetime"}
        for index, job in enumerate(protocol["jobs"]):
            remaining_controller_seconds(protocol)
            state.update(current_job=job["job_id"], completed_jobs=index, updated_utc=utc(),
                         elapsed_seconds=time.monotonic() - started)
            write_json(root / "run_status.json", state)
            print(f'{utc()} {index + 1}/264 {job["job_id"]}', flush=True)
            log = root / "controller_logs" / (job["job_id"] + ".txt")
            env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                   "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
            with log.open("w", encoding="utf-8") as stream:
                child = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()), "worker",
                         "--root", str(root), "--job", job["job_id"], "--freeze", expected],
                         cwd=root / "source_snapshot", stdout=stream, stderr=subprocess.STDOUT, env=env,
                         start_new_session=os.name != "nt")
                state["worker_pid"] = child.pid
                write_json(root / "run_status.json", state)
                try:
                    code = child.wait(timeout=remaining_controller_seconds(protocol))
                except subprocess.TimeoutExpired as error:
                    raise StudyBudgetReached("Paid-runtime deadline reached during worker; no retry or budget extension") from error
            if code:
                raise RuntimeError(f'Worker {job["job_id"]} exited {code}; see {log.name}')
            accept_job(root, job, expected)
            state.update(completed_jobs=index + 1, worker_pid=None, updated_utc=utc())
            summarize(root, protocol, "running")
            write_json(root / "run_status.json", state)
        verify_frozen(root, expected)
        rows = summarize(root, protocol, "complete")
        if len(rows) != 264:
            raise RuntimeError("Final job count differs")
        artifacts = {p.relative_to(root).as_posix(): sha(p) for p in sorted((root / "jobs").rglob("*"))
                     if p.is_file()}
        write_json(root / "completion.json", {"status": "complete", "completed_utc": utc(),
                   "completed_jobs": 264, "freeze_sha256": expected,
                   "summary_sha256": sha(root / "summary.json"), "job_artifact_hashes": artifacts})
        state.update(status="complete", current_job=None, completed_jobs=264, completed_utc=utc())
    except BaseException as error:
        stopped_status = "stopped_budget" if isinstance(error, StudyBudgetReached) else "stopped_failure"
        state.update(status=stopped_status, error=str(error), failed_utc=utc(), traceback=traceback.format_exc())
        state.update(stop_child(child))
        if state["worker_stopped"]:
            state["worker_pid"] = None
        write_json(root / "controller_failure.json", state)
        try:
            summarize(root, protocol, stopped_status)
        except Exception as summary_error:
            state["failure_summary_error"] = f"{type(summary_error).__name__}: {summary_error}"
            write_json(root / "controller_failure.json", state)
        raise
    finally:
        try:
            release_keep_awake(keep_awake_active)
        except Exception as awake_error:
            state["keep_awake_cleanup_error"] = str(awake_error)
        signal.signal(signal.SIGTERM, previous_sigterm)
        state.update(updated_utc=utc(), elapsed_seconds=time.monotonic() - started)
        write_json(root / "run_status.json", state)
        if child is None or child.poll() is not None:
            lock_path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "worker", "verify", "summarize"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--verification", type=Path)
    parser.add_argument("--lease", type=Path)
    parser.add_argument("--execution-target", "--target", choices=("autodl", "local"), default="autodl")
    parser.add_argument("--freeze")
    parser.add_argument("--job")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "prepare":
        if args.verification is None:
            parser.error("prepare requires matching software verification evidence")
        if args.execution_target == "autodl" and args.lease is None:
            parser.error("AutoDL prepare requires an approved budget lease")
        if args.execution_target == "local" and args.lease is not None:
            parser.error("Local prepare does not use an AutoDL budget lease")
        print(json.dumps(prepare(root, args.verification, args.lease, args.execution_target), indent=2))
    elif args.action == "run":
        run(root, args.freeze)
    elif args.action == "worker":
        worker(root, args.job, args.freeze)
    elif args.action == "verify":
        verify_frozen(root, args.freeze)
        print("Frozen sources, inputs, job budget and environment verified")
    else:
        summarize(root, read_json(root / "study.json"), read_json(root / "run_status.json")["status"])


if __name__ == "__main__":
    main()
