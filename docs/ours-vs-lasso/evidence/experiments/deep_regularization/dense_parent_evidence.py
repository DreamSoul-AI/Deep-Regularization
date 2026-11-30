"""Read-only verification and explicit reuse of the completed coarse grid.

Only the destination study is written. Reused results keep their original
metadata and are never relabeled as newly trained jobs. No training libraries
or checkpoints are loaded by this module.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil


PARENT_FREEZE = "414fa4a6745daeca1442c42c5856ace2e09a0e7a1b54f5bff957e76cd475e2b4"
PARENT_STUDY_ID = "grid_skip_20261029_v1"
REUSE_FILES = ("result.json", "accepted_job.json", "completion.json", "audit.json",
               "requested_config.json", "initialization.json", "initial_diagnostics.json",
               "run_status.json")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _inside(root, name):
    name = Path(name)
    if name.is_absolute() or not name.parts or any(part == ".." for part in name.parts):
        raise ValueError(f"Unsafe evidence path: {name}")
    path = (root / name).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError(f"Evidence path leaves its root: {name}")
    return path


def _job_folder(root, job_id):
    if not isinstance(job_id, str) or job_id in {"", ".", ".."} or any(c in job_id for c in "/\\"):
        raise ValueError(f"Invalid job identity: {job_id!r}")
    return _inside(root, job_id)


def _check(path, expected, label):
    if not path.is_file() or _sha(path) != expected:
        raise ValueError(f"Evidence SHA256 mismatch: {label}")


def _hash_mapping(root, mapping, label):
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(f"Missing {label} hash manifest")
    for name, expected in mapping.items():
        _check(_inside(root, name), expected, name)


def verify_parent(parent, *, expected_freeze=PARENT_FREEZE):
    """Verify complete frozen inputs, all payloads, and all accepted identities.

    ``expected_freeze`` is injectable for temporary software fixtures. Formal
    callers use the default, fixed completed-study hash.
    """
    parent = Path(parent).resolve()
    _check(parent / "freeze.json", expected_freeze, "parent freeze")
    freeze = _read(parent / "freeze.json")
    _hash_mapping(parent, freeze.get("files"), "frozen input/source")
    protocol, state, completion, summary = (
        _read(parent / name) for name in ("study.json", "run_status.json", "completion.json", "summary.json"))
    if (protocol.get("study_id") != PARENT_STUDY_ID
            or any(record.get("status") != "complete" for record in (state, completion, summary))
            or any(record.get("completed_jobs") != 116 for record in (state, completion, summary))
            or state.get("freeze_sha256") != expected_freeze
            or completion.get("freeze_sha256") != expected_freeze
            or (parent / "controller.lock").exists() or (parent / "controller_failure.json").exists()):
        raise ValueError("Parent must be the complete, closed 116-job study")
    jobs = protocol.get("jobs", [])
    identities = [job.get("job_id") for job in jobs]
    if len(jobs) != 116 or len(set(identities)) != 116:
        raise ValueError("Parent queue must contain exactly 116 unique identities")
    if Counter(job.get("stage") for job in jobs) != {"grid": 108, "skip": 8}:
        raise ValueError("Parent stage counts differ from the completed protocol")
    rows = summary.get("rows", [])
    if len(rows) != 116 or {row.get("job_id") for row in rows} != set(identities):
        raise ValueError("Parent summary identities differ from its queue")
    _check(parent / "summary.json", completion.get("summary_sha256"), "parent summary")
    _check(parent / "SUMMARY.md", completion.get("summary_markdown_sha256"), "parent Markdown")
    _hash_mapping(parent, completion.get("figure_hashes"), "parent figure")
    _hash_mapping(parent, completion.get("job_artifact_hashes"), "parent job artifact")
    actual_files = {path.relative_to(parent).as_posix() for path in (parent / "jobs").rglob("*") if path.is_file()}
    if actual_files != set(completion["job_artifact_hashes"]):
        raise ValueError("Parent job file inventory differs from its completion manifest")
    if {path.parent.name for path in (parent / "jobs").glob("*/accepted_job.json")} != set(identities):
        raise ValueError("Parent accepted-job inventory differs from its queue")
    nested = 0
    for job in jobs:
        folder = _job_folder(parent / "jobs", job["job_id"])
        result, accepted, terminal = (_read(folder / name) for name in
                                      ("result.json", "accepted_job.json", "completion.json"))
        if job.get("method") not in {"current", "lassonet"}:
            raise ValueError("Unknown parent worker method")
        status_path = folder / ("run_status.json" if job["method"] == "current" else "status.json")
        status = _read(status_path)
        if (result.get("status") not in {"complete_audited", "completed"}
                or status.get("status") != result["status"] or (folder / "run.lock").exists()
                or any(folder.glob("failure*"))):
            raise ValueError(f"Parent job is not cleanly complete: {job['job_id']}")
        _check(_inside(parent / "inputs", job["input"]), job["input_sha256"], job["input"])
        if (result.get("input_sha256") != job["input_sha256"]
                or accepted.get("input_sha256") != job["input_sha256"]
                or accepted.get("status") != "accepted" or accepted.get("job_id") != job["job_id"]
                or accepted.get("freeze_sha256") != expected_freeze):
            raise ValueError(f"Parent acceptance/input identity differs: {job['job_id']}")
        for key, path in (("result_sha256", folder / "result.json"), ("status_sha256", status_path),
                          ("completion_sha256", folder / "completion.json")):
            _check(path, accepted.get(key), f"{job['job_id']}:{key}")
        _check(folder / "result.json", terminal.get("result_sha256"), job["job_id"])
        executed = _read(folder / "requested_config.json") if job["method"] == "current" else result.get("config")
        if executed != job["config"]:
            raise ValueError(f"Parent executed config differs: {job['job_id']}")
        if job["method"] == "current":
            audit = _read(folder / "audit.json")
            if audit.get("status") != "pass" or status.get("completed_epochs") != 120 or status.get("total_epochs") != 120:
                raise ValueError(f"Parent current-worker audit/epoch mismatch: {job['job_id']}")
            _check(folder / "audit.json", terminal.get("audit_sha256"), job["job_id"])
            _check(folder / "native_predictions.npz", terminal.get("predictions_sha256"), job["job_id"])
            if terminal.get("final_checkpoint_id") != _read(folder / "checkpoints/latest.json")["final"]["checkpoint_id"]:
                raise ValueError(f"Parent final checkpoint identity differs: {job['job_id']}")
        else:
            if (terminal.get("status") != "completed" or terminal.get("input_sha256") != job["input_sha256"]
                    or result.get("last_selected_count") != 0 or not 0 < result.get("sparse_points", 0) <= 1000):
                raise ValueError(f"Parent LassoNet path is incomplete: {job['job_id']}")
            _hash_mapping(folder, terminal.get("artifact_hashes"), "LassoNet artifact")
            nested += len(terminal["artifact_hashes"])
    return {
        "parent_root": str(parent), "expected_freeze_sha256": expected_freeze,
        "completion_sha256": _sha(parent / "completion.json"),
        "protocol": protocol, "state": state, "completion": completion, "freeze": freeze, "summary": summary,
        "auditcounts": {"jobs": 116, "current_jobs": 108, "lassonet_jobs": 8,
                        "frozen_files": len(freeze["files"]), "job_files": len(actual_files),
                        "figure_files": len(completion["figure_hashes"]), "summary_files": 2,
                        "nested_lassonet_hashes": nested},
    }


def verify_worker_equivalence(source_root, parent):
    """Check that the numerical worker and reusable package equal the parent."""
    source_root, parent = Path(source_root).resolve(), Path(parent).resolve()
    freeze = _read(parent / "freeze.json")
    _check(parent / "freeze.json", PARENT_FREEZE, "parent freeze")
    paths = sorted((source_root / "src/deep_regularization").rglob("*.py"))
    paths += [source_root / "experiments/deep_regularization/current_method.py"]
    if not paths or not (source_root / "src/deep_regularization").is_dir():
        raise ValueError("Current reusable package is missing")
    relative = {path.relative_to(source_root).as_posix() for path in paths}
    expected = {name.removeprefix("source_snapshot/") for name in freeze["files"]
                if name.startswith("source_snapshot/src/deep_regularization/") and name.endswith(".py")}
    expected.add("experiments/deep_regularization/current_method.py")
    if relative != expected:
        raise ValueError("Current numerical source inventory differs from the parent")
    hashes = {}
    for path in paths:
        name = path.relative_to(source_root).as_posix()
        frozen_name = "source_snapshot/" + name
        digest = freeze["files"].get(frozen_name)
        _check(_inside(parent, frozen_name), digest, frozen_name)
        _check(path, digest, name)
        hashes[name] = digest
    return hashes


def _write_new_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _copy_new(source, destination, expected):
    _check(source, expected, str(source))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as src, destination.open("xb") as dst:
        shutil.copyfileobj(src, dst)
    _check(destination, expected, str(destination))


def copy_reuse_evidence(parent, newroot, schedule):
    """Copy four existing inputs and 108 small, unchanged result proof sets."""
    parent, newroot = Path(parent).resolve(), Path(newroot).resolve()
    if newroot == parent or newroot.is_relative_to(parent) or parent.is_relative_to(newroot):
        raise ValueError("New evidence root must be separate from the parent")
    if not newroot.is_dir():
        raise ValueError("Controller must create the new study root first")
    directories = [newroot / name for name in ("inputs", "parent_evidence", "reused_jobs")]
    if any(path.exists() for path in directories):
        raise FileExistsError("Refusing to overwrite existing input or reuse evidence directories")
    verified = verify_parent(parent)
    parent_jobs = {job["job_id"]: job for job in verified["protocol"]["jobs"]}
    reused = schedule["reused_jobs"]
    if len(reused) != 108 or len({job["job_id"] for job in reused}) != 108:
        raise ValueError("Exactly 108 distinct reused evaluations are required")
    if {job["parent_job_id"] for job in reused} != {job["job_id"] for job in parent_jobs.values() if job["stage"] == "grid"}:
        raise ValueError("Reused evaluations must cover the exact completed parent grid")
    selected_inputs = {}
    for job in reused:
        _job_folder(newroot / "reused_jobs", job["job_id"])
        original = parent_jobs[job["parent_job_id"]]
        if (job.get("source") != "reused" or job.get("parent_config") != original["config"]
                or any(job.get(key) != original[key] for key in
                       ("input", "input_sha256", "task", "p", "instance", "fold", "method"))):
            raise ValueError(f"Reuse metadata differs from parent job: {job['job_id']}")
        for key in ("C", "rho", "lr", "seed", "epochs", "batch_size", "hidden_dims", "device", "checkpoint_every"):
            if job["config"].get(key) != original["config"].get(key):
                raise ValueError(f"Reuse numerical config differs: {job['job_id']}:{key}")
        selected_inputs[job["input"]] = job["input_sha256"]
    if len(selected_inputs) != 4:
        raise ValueError("Exactly four independent parent grid inputs are required")
    parent_manifest = _read(parent / "inputs/manifest.json")
    records = [deepcopy(record) for record in parent_manifest["records"] if record["relative_path"] in selected_inputs]
    if len(records) != 4 or any(record.get("stage") != "grid" or selected_inputs[record["relative_path"]] != record["sha256"] for record in records):
        raise ValueError("Parent input manifest does not identify the four reused datasets")
    for directory in directories:
        directory.mkdir()
    for name, digest in selected_inputs.items():
        _copy_new(_inside(parent / "inputs", name), _inside(newroot / "inputs", name), digest)
    # The full eight-input parent manifest is provenance only, not the new input inventory.
    _copy_new(parent / "inputs/manifest.json", newroot / "parent_evidence/input_manifest.json",
              _sha(parent / "inputs/manifest.json"))
    for name in ("freeze.json", "completion.json", "study.json", "run_status.json"):
        _copy_new(parent / name, newroot / "parent_evidence" / name, _sha(parent / name))
    proofs = []
    for job in reused:
        original = parent_jobs[job["parent_job_id"]]
        source = _job_folder(parent / "jobs", original["job_id"])
        output = _job_folder(newroot / "reused_jobs", job["job_id"])
        output.mkdir()
        hashes = {}
        for name in REUSE_FILES:
            digest = verified["completion"]["job_artifact_hashes"][f"jobs/{original['job_id']}/{name}"]
            _copy_new(source / name, output / name, digest)
            hashes[name] = digest
        record = {"schema": 1, "source": "reused", "status": "verified_reuse", "job_id": job["job_id"],
                  "parent_job_id": original["job_id"], "parent_root": str(parent),
                  "parent_study_id": PARENT_STUDY_ID, "parent_freeze_sha256": PARENT_FREEZE,
                  "parent_completion_sha256": verified["completion_sha256"],
                  "input": job["input"], "input_sha256": job["input_sha256"],
                  "artifact_hashes": hashes,
                  "evidence_role": "Previously completed training, reused unchanged; not an independent replication or new training"}
        _write_new_json(output / "reuse_record.json", record)
        proofs.append(record)
    manifest = {"schema": 1, "source": "reused_parent_inputs", "parent_study_id": PARENT_STUDY_ID,
                "parent_root": str(parent), "parent_freeze_sha256": PARENT_FREEZE,
                "parent_completion_sha256": verified["completion_sha256"],
                "records": records, "input_count": 4, "reused_evaluations": 108, "reused_jobs": proofs,
                "parent_verification": verified["auditcounts"],
                "evidence_limit": "Same four previously observed datasets/splits/seeds; exploratory refinement, not fresh confirmation"}
    _write_new_json(newroot / "inputs/manifest.json", {key: value for key, value in manifest.items() if key != "reused_jobs"})
    return manifest
