"""Authenticate existing Top-K evidence for retrospective product/lr analysis.

No scientific worker, model fitter, runtime-equivalence check or checkpoint
deserializer is called. The completed studies are read without being changed.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from experiments.deep_regularization import dense_parent_evidence as hashes
from experiments.deep_regularization import study as common

DENSE_FREEZE = "930881d7d07d308d51969bf69613cb3472137045c1e6479892f7d0cc51ce59dd"
SCALING_FREEZE = "4f4f5f9819c7c985ed66cf124bac356a49ad6ee25ef96291313057570a85d053"
SCALING_COMPLETION = "06b07fa86559e6494bf67358aed6700270724a1f55474badef625134e6cd39c6"


def _closed_state(root, count, freeze):
    state = hashes._read(root / "run_status.json")
    if (state.get("status") != "complete" or state.get("completed_jobs") != count
            or state.get("freeze_sha256") != freeze
            or (root / "controller.lock").exists() or (root / "controller_failure.json").exists()):
        raise ValueError(f"Study is not complete and closed: {root}")


def _inventory(root, folder, expected):
    actual = {p.relative_to(root).as_posix() for p in (root / folder).rglob("*") if p.is_file()}
    if actual != set(expected):
        raise ValueError(f"Evidence inventory changed: {root.name}/{folder}")
    return {"root": str(root), "directory": folder, "files": sorted(actual)}


def _register_study(root, freeze, completion, source_files, inventories, *, verify_hashes):
    """Reuse prior audits; record every authenticated byte and directory inventory."""
    mapping = dict(freeze["files"])
    for field in ("job_artifact_hashes", "report_artifact_hashes", "figure_hashes"):
        for name, digest in completion.get(field, {}).items():
            if name in mapping and mapping[name] != digest:
                raise ValueError(f"Conflicting recorded artifact hashes: {name}")
            mapping[name] = digest
    for name, digest in (("summary.json", completion["summary_sha256"]),
                         ("SUMMARY.md", completion["summary_markdown_sha256"])):
        if name in mapping and mapping[name] != digest:
            raise ValueError(f"Conflicting summary hash: {name}")
        mapping[name] = digest
    for name in ("freeze.json", "completion.json", "run_status.json"):
        mapping[name] = hashes._sha(root / name)
    if "study.json" not in freeze["files"]:
        raise ValueError("Protocol is absent from the frozen evidence")
    for name, digest in mapping.items():
        path = hashes._inside(root, name)
        if verify_hashes:
            hashes._check(path, digest, name)
        absolute = str(path)
        if absolute in source_files and source_files[absolute] != digest:
            raise ValueError(f"Evidence identity changed during collection: {name}")
        source_files[absolute] = digest
    inventories.append(_inventory(root, "jobs", completion["job_artifact_hashes"]))
    inventories.append(_inventory(root, "figures", completion["figure_hashes"]))
    # These directories were wholly frozen, unlike evolving root status/reports.
    directories = {name.split("/")[0] for name in freeze["files"] if "/" in name}
    for directory in sorted(directories):
        names = [name for name in freeze["files"] if name.startswith(directory + "/")]
        inventories.append(_inventory(root, directory, names))
    return {"root": str(root), "freeze_sha256": hashes._sha(root / "freeze.json"),
            "completion_sha256": hashes._sha(root / "completion.json"),
            "frozen_files": len(freeze["files"]), "job_files": len(completion["job_artifact_hashes"]),
            "figure_files": len(completion["figure_hashes"]), "recorded_source_files": len(mapping)}


def _validate_row(row, job, result, *, scaling=False):
    keys = ("job_id", "task", "instance", "p") + (("config_id",) if scaling else ("region", "source"))
    if any(row.get(key) != job.get(key) for key in keys):
        raise ValueError(f"Summary job identity differs: {job['job_id']}")
    if any(row.get(key) != job["config"][key] for key in ("C", "rho", "lr")):
        raise ValueError(f"Summary parameter readout differs: {job['job_id']}")
    if result.get("input_sha256") != job["input_sha256"] or result.get("status") != "complete_audited":
        raise ValueError(f"Result input or terminal identity differs: {job['job_id']}")
    evaluation = result["evaluation"]
    recall = evaluation["recall_at_k"]
    lower = evaluation.get("recall_at_k_lower", recall)
    upper = evaluation.get("recall_at_k_upper", recall)
    if (isinstance(recall, bool) or recall not in (0., .5, 1.) or not 0 <= lower <= recall <= upper <= 1
            or row.get("recall_at_2") != recall or row.get("recall_lower") != lower
            or row.get("recall_upper") != upper):
        raise ValueError(f"Summary Top-K readout differs: {job['job_id']}")
    if "boundary_tie" in row and row["boundary_tie"] != bool(evaluation.get("boundary_crossed_by_tie", False)):
        raise ValueError(f"Summary tie readout differs: {job['job_id']}")
    return {**row, "recall_lower": lower, "recall_upper": upper,
            "boundary_tie": bool(evaluation.get("boundary_crossed_by_tie", False))}


def _load_scaling(root, dense_proof, source_files, inventories):
    from experiments.deep_regularization import predictive_report

    hashes._check(root / "freeze.json", SCALING_FREEZE, "scaling freeze")
    hashes._check(root / "completion.json", SCALING_COMPLETION, "scaling completion")
    _closed_state(root, 64, SCALING_FREEZE)
    freeze, completion, protocol, summary = (
        hashes._read(root / name) for name in ("freeze.json", "completion.json", "study.json", "summary.json"))
    if (completion.get("status") != "complete" or completion.get("completed_jobs") != 64
            or completion.get("freeze_sha256") != SCALING_FREEZE
            or completion.get("training_parent_freeze") != DENSE_FREEZE
            or protocol.get("training_parent_freeze") != DENSE_FREEZE
            or protocol.get("training_parent_completion") != dense_proof["completion_sha256"]
            or summary.get("status") != "complete" or summary.get("completed_jobs") != 64
            or summary.get("freeze_sha256") != SCALING_FREEZE):
        raise ValueError("Scaling study completion, parent or summary identity differs")
    counts = _register_study(root, freeze, completion, source_files, inventories, verify_hashes=True)
    expected, models, predictions = predictive_report._load_predictions(root, protocol)
    predictive_report._validate_design(protocol, models, predictions)
    if completion.get("prediction_artifacts") != protocol["prediction_artifacts"]:
        raise ValueError("Completion prediction identities differ from the frozen protocol")
    copied = hashes._read(root / "training_evidence/verification.json")
    for key in ("freeze_sha256", "completion_sha256", "summary_sha256", "result_hashes"):
        if copied.get(key) != dense_proof[key]:
            raise ValueError(f"Copied dense evidence differs: {key}")
    declared = {j["job_id"]: j for j in protocol["jobs"]}
    saved = summary["rows"]
    if len(saved) != 64 or {row["job_id"] for row in saved} != set(declared):
        raise ValueError("Scaling report does not contain all 64 unique jobs")
    rows = []
    for row in saved:
        job = declared[row["job_id"]]
        if job.get("source") != "new" or job.get("stage") != "predictive_scaling":
            raise ValueError("Scaling row is not a declared new fit")
        # All payload bytes, including checkpoint files, have already been hashed.
        result, identity = common.verified_job_result(root, job, verify_payloads=False, expected=expected)
        if row.get("result_identity") != identity:
            raise ValueError(f"Scaling summary acceptance link differs: {job['job_id']}")
        if hashes._read(root / "jobs" / job["job_id"] / "requested_config.json") != job["config"]:
            raise ValueError(f"Executed scaling config differs: {job['job_id']}")
        rows.append({**_validate_row(row, job, result, scaling=True), "region": "larger_scale", "source": "new"})
    counts.update(rows=len(rows), configurations=16, frozen_model_predictions=len(predictions))
    return rows, models, predictions, counts


def recheck_sources(provenance):
    """Recheck the returned evidence identities after analysis, without rewriting."""
    for absolute, expected in provenance["source_files"].items():
        hashes._check(Path(absolute), expected, absolute)
    for inventory in provenance["inventories"]:
        _inventory(Path(inventory["root"]), inventory["directory"], inventory["files"])


def load_evidence(repo_root):
    """Return authenticated dense/scaling rows and original frozen model objects."""
    from experiments.deep_regularization import predictive_design, predictive_report, plot_dense_topk_lines

    repo_root = Path(repo_root).resolve()
    dense = repo_root / "results/studies/dense_grid_20261029_v1"
    scaling = repo_root / "results/studies/predictive_scaling_20261030_v1"
    hashes._check(dense / "freeze.json", DENSE_FREEZE, "dense freeze")
    _closed_state(dense, 428, DENSE_FREEZE)
    dense_rows, proof = predictive_design.verify_training_evidence(dense)
    dense_protocol = hashes._read(dense / "study.json")
    declared = {job["job_id"]: job for job in dense_protocol["all_jobs"]}
    if len(dense_rows) != 536 or len(declared) != 536 or {r["job_id"] for r in dense_rows} != set(declared):
        raise ValueError("Dense evidence must have all 536 unique evaluations")
    normalized_dense = []
    for row in dense_rows:
        job = declared[row["job_id"]]
        folder = "jobs" if row["source"] == "new" else "reused_jobs"
        result = hashes._read(dense / folder / row["job_id"] / "result.json")
        normalized_dense.append(_validate_row(row, job, result))
    if (Counter(r["region"] for r in dense_rows) != {"main": 500, "upper_C": 36}
            or Counter(r["source"] for r in dense_rows) != {"new": 428, "reused": 108}):
        raise ValueError("Dense regional or reuse counts differ")
    source_files, inventories = {}, []
    dense_counts = _register_study(dense, hashes._read(dense / "freeze.json"),
                                   hashes._read(dense / "completion.json"),
                                   source_files, inventories, verify_hashes=False)
    coarse = proof["coarse_parent_verification"]
    coarse_root = Path(coarse["parent_root"]).resolve()
    coarse_counts = _register_study(coarse_root, coarse["freeze"], coarse["completion"],
                                    source_files, inventories, verify_hashes=False)
    scaling_rows, models, predictions, scaling_counts = _load_scaling(scaling, proof, source_files, inventories)
    copied_rows = hashes._read(scaling / "training_evidence/rows.json")
    if copied_rows.get("rows") != dense_rows or copied_rows.get("fit_rows") != 500 or copied_rows.get("fit_region") != "main":
        raise ValueError("Original model-training row copy differs from dense evidence")
    for module in (common, hashes, predictive_design, predictive_report, plot_dense_topk_lines):
        path = Path(module.__file__).resolve()
        source_files[str(path)] = hashes._sha(path)
    source_files[str(Path(__file__).resolve())] = hashes._sha(__file__)
    dense_counts.update(rows=536, main_rows=500, upper_C_rows=36, new_fits=428, reused_evaluations=108)
    provenance = {"schema": 1, "verified_utc": common.utc(), "read_only": True,
                  "checkpoint_deserialization": False, "runtime_equality_required": False,
                  "studies": {"dense": dense_counts, "scaling": scaling_counts, "coarse_parent": coarse_counts},
                  "source_files": source_files, "inventories": inventories,
                  "limits": ["All data instances have already been observed; this is retrospective analysis.",
                             "108 dense evaluations are reused, not new or independent evidence.",
                             "Two independent instances per task; parameter cells are not independent datasets."]}
    return {"dense_rows": normalized_dense, "scaling_rows": scaling_rows, "original_models": models,
            "original_predictions": predictions, "provenance": provenance}
