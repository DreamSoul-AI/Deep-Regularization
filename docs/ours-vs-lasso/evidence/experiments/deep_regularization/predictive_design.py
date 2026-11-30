"""Prepare a prediction-first scale test without starting any scientific worker."""
from __future__ import annotations

import copy
import math
from pathlib import Path
import shutil

from experiments.deep_regularization import study as common
from experiments.deep_regularization.predictive_study import (
    SOURCE_ROOT, STUDY_ID, PROTOCOL, TARGET_SECONDS, source_paths,
)

PARENT_FREEZE = "930881d7d07d308d51969bf69613cb3472137045c1e6479892f7d0cc51ce59dd"
PARENT_COMPLETION = "afea99740cf38de17ab2ec7c9e4806c2ee88c74ce80f617dfd48275724a77a2c"


def configurations():
    points = [
        ("control_C", 1., 1., .001, "C_only", 100.),
        ("control_rho_mid", .01, math.sqrt(1000), .001, "rho_only", math.sqrt(1000)),
        ("control_rho_high", .01, 100., .001, "rho_only", 100.),
        ("control_lr", .01, 1., math.sqrt(.001), "lr_only", math.sqrt(1000)),
    ]
    rows = [dict(config_id=cid, C=c, rho=r, lr=lr, path=path, anchor="A", multiplier=k)
            for cid, c, r, lr, path, k in points]
    for label, k in (("mid", math.sqrt(1000)), ("high", 100.)):
        for anchor, rho in (("A", 1.), ("B", .1)):
            for path, lr in (("joint", .001), ("inverse_lr", .001 / k), ("all_up", .001 * k)):
                rows.append(dict(config_id=f"{anchor}_{label}_{path}", C=.01*k, rho=rho*k,
                                 lr=lr, path=path, anchor=anchor, multiplier=k))
    assert len(rows) == len({(r["C"], r["rho"], r["lr"]) for r in rows}) == 16
    return rows


def build_jobs(parent_protocol, configs):
    jobs = []
    old_triples = {(j["config"]["C"], j["config"]["rho"], j["config"]["lr"])
                   for j in parent_protocol["all_jobs"]}
    for point in configs:
        triple = tuple(point[k] for k in ("C", "rho", "lr"))
        if any(all(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-15) for a,b in zip(triple, old))
               for old in old_triples):
            raise ValueError("Validation triple already observed in the parent")
        for task in ("ring", "xor"):
            for instance in (1, 2):
                ref = next(j for j in parent_protocol["jobs"]
                           if j["task"] == task and j["instance"] == instance)
                job = copy.deepcopy(ref)
                job_id = f"pred_{point['config_id']}_{task}_i{instance}"
                job.update(job_id=job_id, config_id=point["config_id"], point=point["config_id"],
                           stage="predictive_scaling", region="prospective", source="new",
                           reference_initialization=f"training_evidence/initialization/{task}_i{instance}.json")
                job["config"].update({k: point[k] for k in ("C", "rho", "lr")})
                job["config"].update(study_id=STUDY_ID, job_id=job_id, protocol_ref=PROTOCOL)
                jobs.append(job)
    assert len(jobs) == len({j["job_id"] for j in jobs}) == 64
    return jobs


def verify_training_evidence(parent):
    """Authenticate the original parent and all rows used for fitting."""
    from experiments.deep_regularization.plot_dense_topk_lines import load_verified
    from experiments.deep_regularization.dense_parent_evidence import verify_parent
    parent = Path(parent).resolve()
    if common.sha(parent / "freeze.json") != PARENT_FREEZE:
        raise ValueError("Unexpected dense parent freeze")
    if common.sha(parent / "completion.json") != PARENT_COMPLETION:
        raise ValueError("Dense parent completion identity changed")
    frozen = common.read_json(parent / "freeze.json")
    for name, digest in frozen["files"].items():
        if common.sha(common._inside(parent, name)) != digest:
            raise ValueError(f"Parent frozen file changed: {name}")
    protocol = common.read_json(parent / "study.json")
    completion = common.read_json(parent / "completion.json")
    if common.read_json(parent / "run_status.json")["status"] != "complete":
        raise ValueError("Parent is not complete")
    for name, digest in completion["job_artifact_hashes"].items():
        if common.sha(common._inside(parent, name)) != digest:
            raise ValueError(f"Parent artifact changed: {name}")
    for name, digest in completion["figure_hashes"].items():
        if common.sha(common._inside(parent, name)) != digest:
            raise ValueError(f"Parent figure changed: {name}")
    if common.sha(parent / "SUMMARY.md") != completion["summary_markdown_sha256"]:
        raise ValueError("Parent Markdown changed")
    actual = {p.relative_to(parent).as_posix() for p in (parent / "jobs").rglob("*") if p.is_file()}
    if actual != set(completion["job_artifact_hashes"]):
        raise ValueError("Parent artifact inventory changed")
    for job in protocol["jobs"]:
        # Every payload byte was already checked against the pinned completion above.
        # Verify acceptance links without deserializing hundreds of old checkpoints.
        common.verified_job_result(parent, job, verify_payloads=False, expected=PARENT_FREEZE)
    coarse = verify_parent(Path(protocol["parent_root"]))
    rows, hashes = load_verified(parent)
    return rows, {"verified_utc": common.utc(), "parent_root": str(parent),
                  "freeze_sha256": PARENT_FREEZE, "completion_sha256": PARENT_COMPLETION,
                  "summary_sha256": common.sha(parent / "summary.json"),
                  "verified_parent_artifacts": len(actual), "result_hashes": hashes,
                  "coarse_parent_verification": coarse}


def worker_equivalence(parent):
    frozen = common.read_json(parent / "freeze.json")["files"]
    paths = list((SOURCE_ROOT / "src/deep_regularization").rglob("*.py"))
    paths.append(SOURCE_ROOT / "experiments/deep_regularization/current_method.py")
    expected = {name.removeprefix("source_snapshot/") for name in frozen
                if name.startswith("source_snapshot/src/deep_regularization/") and name.endswith(".py")}
    expected.add("experiments/deep_regularization/current_method.py")
    if {p.relative_to(SOURCE_ROOT).as_posix() for p in paths} != expected:
        raise ValueError("Numerical source inventory differs from parent")
    out = {}
    for path in paths:
        name = path.relative_to(SOURCE_ROOT).as_posix()
        if common.sha(path) != frozen["source_snapshot/" + name]:
            raise ValueError(f"Numerical source differs from parent: {name}")
        out[name] = common.sha(path)
    return out


def prepare(root, parent, verification):
    from experiments.deep_regularization.predictive_model import fit_models, predict_models
    from experiments.deep_regularization.predictive_report import summarize
    from experiments.deep_regularization.predictive_study import validate_protocol
    root, parent = Path(root).resolve(), Path(parent).resolve()
    if root.exists():
        raise FileExistsError(f"New study root must not exist: {root}")
    evidence, proofs = common.validate_verification(verification, execution_target="local")
    for path in source_paths():
        if path.suffix == ".py" and evidence["source_hashes"].get(path.relative_to(SOURCE_ROOT).as_posix()) != common.sha(path):
            raise ValueError(f"Source not covered by successful preflight: {path}")
    rows, parent_check = verify_training_evidence(parent)
    equivalence = worker_equivalence(parent)
    parent_protocol = common.read_json(parent / "study.json")
    environment = common.runtime_identity()
    if environment != parent_protocol["environment"]:
        raise ValueError("Runtime differs from paired parent")
    configs = configurations()
    jobs = build_jobs(parent_protocol, configs)
    # The fit is CPU-only analysis of already accepted results, not neural training.
    models = fit_models(rows)
    predictions = predict_models(models, configs)
    if len(predictions) != 160 or {(p["task"], p["config_id"], p["model_id"]) for p in predictions} != {
            (task,c["config_id"],family) for task in ("ring","xor") for c in configs
            for family in ("constant","alpha","alpha_beta","learned_index","full3d")}:
        raise ValueError("Frozen prediction coverage differs from validation design")
    root.mkdir(parents=True)
    for name in ("source_snapshot", "jobs", "controller_logs", "software_verification", "training_evidence"):
        (root / name).mkdir()
    common.write_json(root / "training_evidence/verification.json", parent_check)
    common.write_json(root / "training_evidence/worker_equivalence.json", equivalence)
    common.write_json(root / "training_evidence/rows.json", {"rows": rows, "fit_region": "main", "fit_rows": 500})
    for name in ("freeze.json", "completion.json", "study.json"):
        shutil.copy2(parent / name, root / "training_evidence" / name)
    for task in ("ring", "xor"):
        for instance in (1,2):
            ref = next(j for j in parent_protocol["jobs"] if j["task"] == task and j["instance"] == instance)
            dst = root / "inputs" / ref["input"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(parent / "inputs" / ref["input"], dst)
            if common.sha(dst) != ref["input_sha256"]:
                raise ValueError("Copied input identity changed")
            dest = root / f"training_evidence/initialization/{task}_i{instance}.json"
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(parent / "jobs" / ref["job_id"] / "initialization.json", dest)
    common.write_json(root / "models.json", models)
    common.write_json(root / "predictions.json", {"created_utc": common.utc(), "metric": "mean_recall_at_2",
                                               "before_new_training": True, "rows": predictions})
    common.write_json(root / "validation_design.json", {"configurations": configs})
    snapshot = root / "source_snapshot"
    for path in source_paths():
        target = snapshot / path.relative_to(SOURCE_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    shutil.copy2(verification, root / "software_verification.json")
    for key, name in (("junit", "junit.xml"), ("log", "pytest.log")):
        shutil.copy2(proofs[key], root / "software_verification" / name)
    prediction_artifacts = {name: common.sha(root / name)
                            for name in ("models.json", "predictions.json", "validation_design.json")}
    protocol = {"study_id": STUDY_ID, "created_utc": common.utc(), "execution_target": "local", "lease": None,
                "environment": environment, "jobs": jobs, "configurations": configs, "total_jobs": 64,
                "training_parent_root": str(parent), "training_parent_freeze": PARENT_FREEZE,
                "training_parent_completion": PARENT_COMPLETION, "prediction_artifacts": prediction_artifacts,
                "budget": {"new_trainings": 64, "wall_time_target_seconds": TARGET_SECONDS},
                "assessment": {"practical_mae": .15, "baseline_improvement": .05, "full3d_gap": .025},
                "input_policy": "Same four observed datasets and original initialization; parameter extrapolation only",
                "selection_policy": "Freeze compact nominee by development plane CV; never refit after new outcomes",
                "failure_policy": "Stop on first failure or between-job budget; no retry, resume or extension"}
    common.write_json(root / "study.json", protocol)
    files = [p for p in root.rglob("*") if p.is_file()]
    frozen = {p.relative_to(root).as_posix(): common.sha(p) for p in sorted(files)}
    validate_protocol(root, protocol, frozen)
    common.write_json(root / "freeze.json", {"created_utc": common.utc(), "files": frozen})
    freeze = common.sha(root / "freeze.json")
    common.write_json(root / "run_status.json", {"study_id": STUDY_ID, "status": "prepared", "total_jobs": 64,
                                               "completed_jobs": 0, "freeze_sha256": freeze})
    (root / "README.md").write_text("# Predictive scaling validation\n\nRead SUMMARY.md and run_status.json. "
        "Predictions in predictions.json and models.json were frozen before these 64 new fits. "
        "Same four observed datasets; Top-K Recall@2 only. No automatic retry/resume.\n", encoding="utf-8")
    summarize(root, protocol, "prepared")
    return {"status": "prepared", "root": str(root), "new_trainings": 64, "freeze_sha256": freeze}
