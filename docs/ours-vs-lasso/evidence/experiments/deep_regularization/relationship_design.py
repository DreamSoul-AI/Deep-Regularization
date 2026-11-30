"""Freeze a separate relationship study; preparation never trains a selector."""
from __future__ import annotations

import copy
import hashlib
from itertools import product
import math
from pathlib import Path
import shutil

import numpy as np

from experiments.deep_regularization import study as common
from experiments.deep_regularization.predictive_design import worker_equivalence
from experiments.deep_regularization.round2_data import make_arrays, _seed_values
from experiments.deep_regularization.study_data import generate_dataset, array_sha256, PROVENANCE

STUDY_ID = "relationship_20261101_v1"
PROTOCOL = "docs/plans/PLAN_20261101_RELATIONSHIP_V1.md"
ANALYSIS = "results/analyses/relationship_exploration_20261101_v1"
LEVELS = {"C": [.02, .08], "rho": [1., 4.], "lr": [.0002, .001, .005]}
PRIOR_FREEZES = {
    "parameter_lassonet_20261028_v1": "f42154cad2969bfd6fc11b90f81d26ae133c4dfeb628bd72c032a3ddbb89d3a5",
    "grid_skip_20261029_v1": "414fa4a6745daeca1442c42c5856ace2e09a0e7a1b54f5bff957e76cd475e2b4",
}


def configurations():
    return [{"config_id": f"rel_c{ci}_r{ri}_l{li}", "C": c, "rho": r, "lr": lr,
             "C_index": ci, "rho_index": ri, "lr_index": li}
            for (ci, c), (ri, r), (li, lr) in product(*[list(enumerate(LEVELS[k]))
                                                      for k in ("C", "rho", "lr")])]


def fresh_specs():
    for ti, task in enumerate(("ring", "xor")):
        for instance in (3, 4):
            offset = ti * 1000 + instance * 10
            yield {"task": task, "p": 128, "instance": instance, "cohort": "fresh",
                   "data_seed": 2026110100 + offset, "init_seed": 2126110100 + offset,
                   "permutation_seed": 2226110100 + offset, "split_seed": 2426110100 + offset}


def reject_existing_triples(configs, rows):
    prior = {tuple(row[k] for k in ("C", "rho", "lr")) for row in rows}
    for point in configs:
        new = tuple(point[k] for k in ("C", "rho", "lr"))
        if any(all(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-15) for a, b in zip(new, old))
               for old in prior):
            raise ValueError("A proposed triple has already been observed")


def verified_prior_manifests(repo):
    priors, paths = [], []
    for name, expected in PRIOR_FREEZES.items():
        folder = repo / "results/studies" / name
        if common.sha(folder / "freeze.json") != expected:
            raise ValueError(f"Prior input freeze changed: {name}")
        frozen = common.read_json(folder / "freeze.json")["files"]
        path = folder / "inputs/manifest.json"
        if common.sha(path) != frozen.get("inputs/manifest.json"):
            raise ValueError(f"Prior input manifest changed: {name}")
        priors.append(common.read_json(path))
        paths.append(path)
    return priors, paths


def generator_equivalence(repo):
    folder = repo / "results/studies/grid_skip_20261029_v1"
    if common.sha(folder / "freeze.json") != PRIOR_FREEZES[folder.name]:
        raise ValueError("Original generator source freeze changed")
    frozen = common.read_json(folder / "freeze.json")["files"]
    proof = {}
    for name in ("study_data.py", "round2_data.py"):
        relative = "experiments/deep_regularization/" + name
        digest = common.sha(repo / relative)
        if digest != frozen.get("source_snapshot/" + relative):
            raise ValueError(f"Fresh generator or split implementation differs: {name}")
        proof[relative] = digest
    return proof


def check_fresh_seed_namespaces(specs, priors):
    previous_seeds = set(_seed_values(priors))
    new_seeds = list(_seed_values(specs))
    if not new_seeds or len(set(new_seeds)) != len(new_seeds) or previous_seeds.intersection(new_seeds):
        raise ValueError("Fresh seed namespace overlaps a prior input or itself")
    if not all(type(seed) is int and 0 <= seed < 2**32 for seed in new_seeds):
        raise ValueError("Fresh seeds must be unsigned 32-bit values")
    return previous_seeds, new_seeds


def validate_forecasts(configs, models, predictions, models_sha256):
    from experiments.deep_regularization.relationship_report import MODEL_IDS, TASKS
    if (predictions.get("before_new_training") is not True
            or predictions.get("metric") != "mean_recall_at_2"
            or predictions.get("training_scope") != "all_development"
            or predictions.get("models_sha256") != models_sha256):
        raise ValueError("Forecast target, fitting scope or model identity differs")
    configuration = {point["config_id"]: point for point in configs}
    expected = {(task, cid, model) for task in TASKS for cid in configuration for model in MODEL_IDS}
    observed = {}
    for row in predictions["rows"]:
        identity = (row["task"], row["config_id"], row["model_id"])
        if identity not in expected or identity in observed:
            raise ValueError("Duplicate or undeclared forecast identity")
        if (row.get("training_scope") != "all_development"
                or any(row[key] != configuration[row["config_id"]][key] for key in ("C", "rho", "lr"))):
            raise ValueError("Forecast parameters or fitting scope differ")
        value = row["predicted_recall_at_2"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Forecast must be finite Recall@2 in [0,1]")
        observed[identity] = value
    if len(configuration) != 12 or len(observed) != 168 or set(observed) != expected:
        raise ValueError("All 168 distinct task/configuration/model forecasts are required")
    for task in TASKS:
        fit = models["tasks"][task]["all_development"]
        if fit["nominated_model"] not in MODEL_IDS[:5] or set(fit["models"]) != set(MODEL_IDS[:5]):
            raise ValueError("Frozen model family nomination differs")
        targets = fit["training_mean_recall_at_2"]
        if len(targets) != 150:
            raise ValueError("All-development models must use 150 paired cells per task")
        mean = sum(targets) / len(targets)
        for cid in configuration:
            if observed[task, cid, "zero"] != 0 or abs(observed[task, cid, "constant"] - mean) > 1e-12:
                raise ValueError("Frozen baseline differs from zero or all-development training mean")
    return observed


def frozen_contrasts(configs, models, predictions, models_sha256, predictions_sha256):
    from experiments.deep_regularization.relationship_report import _definitions, MODEL_IDS, TASKS
    values = validate_forecasts(configs, models, predictions, models_sha256)
    definitions = _definitions(configs)
    rows = []
    for definition in definitions:
        for task in TASKS:
            for model in MODEL_IDS:
                value = sum(term["weight"] * values[task, term["config_id"], model] for term in definition["terms"])
                if definition["kind"] == "fixed_product" and model in ("product", "product_lr") and abs(value) > 1e-10:
                    raise ValueError("Product-coordinate forecast violates its fixed-product contrast")
                rows.append({"contrast_id": definition["contrast_id"], "task": task,
                             "model_id": model, "predicted_contrast": value})
    return {"schema": "relationship_contrasts_v1", "before_new_training": True,
            "metric": "contrast of mean Recall@2", "models_sha256": models_sha256,
            "predictions_sha256": predictions_sha256, "shared_by_cohorts": ["old", "fresh"],
            "definitions": definitions, "rows": rows}


def bind_source_identity(proof, path):
    absolute, digest = str(path.resolve()), common.sha(path)
    previous = proof["source_files"].get(absolute)
    if previous is not None and previous != digest:
        raise ValueError(f"Previously verified source changed before freeze: {path}")
    proof["source_files"][absolute] = digest


def create_inputs(root, parent, parent_protocol, repo):
    """Copy old arrays and create four fresh datasets once, without outcomes."""
    inputs = root / "inputs"
    if inputs.exists():
        raise FileExistsError("Refusing to regenerate relationship inputs")
    priors, prior_paths = verified_prior_manifests(repo)
    specs = list(fresh_specs())
    previous_seeds, new_seeds = check_fresh_seed_namespaces(specs, priors)
    prior_raw = {row["raw_sha256"] for manifest in priors for row in manifest["datasets"]}
    records, datasets, row_hashes_seen = [], [], set()
    inputs.mkdir(parents=True)
    coarse = priors[1]
    for task in ("ring", "xor"):
        for instance in (1, 2):
            ref = next(j for j in parent_protocol["jobs"] if j["task"] == task and j["instance"] == instance)
            old = next(r for r in coarse["records"]
                       if r["stage"] == "grid" and r["task"] == task and r["instance"] == instance)
            target = inputs / ref["input"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(parent / "inputs" / ref["input"], target)
            if common.sha(target) != ref["input_sha256"] or ref["input_sha256"] != old["sha256"]:
                raise ValueError("Old input no longer matches its original manifest")
            record = copy.deepcopy(old)
            record.update(cohort="old", relative_path=ref["input"], sha256=ref["input_sha256"])
            records.append(record)
            reference = root / f"training_evidence/initialization/{task}_i{instance}.json"
            reference.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(parent / "jobs" / ref["job_id"] / "initialization.json", reference)
    for spec in specs:
        raw, labels = generate_dataset(spec["task"], spec["data_seed"], 1000, 128)
        raw_hash = array_sha256(raw)
        hashes = [hashlib.sha256(row.tobytes()).hexdigest() for row in raw]
        if raw_hash in prior_raw or len(set(hashes)) != len(raw) or row_hashes_seen.intersection(hashes):
            raise ValueError("Fresh generated data repeats previous data or rows")
        prior_raw.add(raw_hash)
        row_hashes_seen.update(hashes)
        arrays = make_arrays(raw, labels, stage="grid", split_seed=spec["split_seed"],
                             permutation_seed=spec["permutation_seed"], validation_seed=None)
        dataset_id = f"relationship_{spec['task']}_p128_i{spec['instance']}"
        path = inputs / f"fresh/{dataset_id}_f1.npz"
        path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path, **arrays)
        datasets.append({**spec, "dataset_id": dataset_id, "n_samples": 1000,
                         "raw_sha256": raw_hash, "labels_sha256": array_sha256(labels),
                         "row_identity_sha256": hashlib.sha256("\n".join(hashes).encode()).hexdigest()})
        records.append({**spec, "dataset_id": dataset_id, "stage": "relationship", "fold": 1, "k": 2,
                        "relative_path": path.relative_to(inputs).as_posix(), "sha256": common.sha(path),
                        "array_sha256": {k: array_sha256(v) for k, v in arrays.items()},
                        "indices": {k: arrays[k].tolist() for k in ("train", "val", "test", "outer_train")},
                        "feature_permutation": arrays["permutation"].tolist(),
                        "n_train": 800, "n_val": 0, "n_test": 200})
    manifest = {"study_id": STUDY_ID, "generator_provenance": PROVENANCE, "records": records,
                "datasets": datasets, "old_dataset_policy": "Four copied original NPZs, not new draws",
                "fresh_dataset_policy": "Four independent new draws, one split and initialization per draw",
                "prior_identity_check": {"manifests": {str(p): common.sha(p) for p in prior_paths},
                                          "prior_seed_count": len(previous_seeds),
                                          "new_seed_count": len(new_seeds), "seed_intersection": []},
                "support_policy": "Read-only outcome evaluation; no split, epoch or optimizer selection"}
    common.write_json(inputs / "manifest.json", manifest)
    return manifest


def build_jobs(parent_protocol, manifest, configs):
    jobs = []
    for point in configs:
        for task in ("ring", "xor"):
            for instance in (1, 2, 3, 4):
                record = next(r for r in manifest["records"] if r["task"] == task and r["instance"] == instance)
                old_instance = instance if instance < 3 else 1
                reference = next(j for j in parent_protocol["jobs"]
                                 if j["task"] == task and j["instance"] == old_instance)
                job = copy.deepcopy(reference)
                jid = f"{point['config_id']}_{task}_i{instance}"
                job.pop("parent_job_id", None)
                job.pop("reference_initialization", None)
                job.update(job_id=jid, config_id=point["config_id"], point=point["config_id"],
                           stage="relationship", region="prospective", source="new", method="current",
                           cohort=record["cohort"], instance=instance, input=record["relative_path"],
                           input_sha256=record["sha256"])
                job["config"].update({k: point[k] for k in ("C", "rho", "lr")})
                job["config"].update(seed=record["init_seed"], study_id=STUDY_ID, job_id=jid,
                                     protocol_ref=PROTOCOL)
                if record["cohort"] == "old":
                    job["reference_initialization"] = f"training_evidence/initialization/{task}_i{instance}.json"
                jobs.append(job)
    if len(jobs) != 96 or len({j["job_id"] for j in jobs}) != 96:
        raise ValueError("Expected 96 unique jobs")
    return jobs


def prepare(root, parent, verification):
    from experiments.deep_regularization.relationship_study import SOURCE_ROOT, source_paths, validate_protocol
    from experiments.deep_regularization.relationship_report import summarize
    root, parent = Path(root).resolve(), Path(parent).resolve()
    if root.exists():
        raise FileExistsError("New relationship study root must not already exist")
    checked, proofs = common.validate_verification(verification, execution_target="local")
    for path in source_paths():
        if path.suffix == ".py" and checked["source_hashes"].get(path.relative_to(SOURCE_ROOT).as_posix()) != common.sha(path):
            raise ValueError(f"Unverified study source: {path}")
    analysis = SOURCE_ROOT / ANALYSIS
    complete = common.read_json(analysis / "completion.json")
    provenance = common.read_json(analysis / "provenance.json")
    if complete["status"] != "complete" or complete["provenance_sha256"] != common.sha(analysis / "provenance.json"):
        raise ValueError("Development analysis is not complete and authenticated")
    for name, digest in provenance["output_hashes"].items():
        if common.sha(common._inside(analysis, name)) != digest:
            raise ValueError(f"Development analysis artifact changed: {name}")
    evidence = common.read_json(analysis / "evidence.json")
    rows = common.read_json(analysis / "rows.json")["rows"]
    equivalence = worker_equivalence(parent)
    generator_proof = generator_equivalence(SOURCE_ROOT)
    environment = common.runtime_identity()
    parent_protocol = common.read_json(parent / "study.json")
    if environment != parent_protocol["environment"]:
        raise ValueError("Runtime differs from the paired parent")
    configs = configurations()
    reject_existing_triples(configs, rows)
    predictions = common.read_json(analysis / "predictions.json")
    models = common.read_json(analysis / "models.json")
    contrasts = frozen_contrasts(configs, models, predictions, common.sha(analysis / "models.json"),
                                 common.sha(analysis / "predictions.json"))
    root.mkdir(parents=True)
    for name in ("source_snapshot", "jobs", "controller_logs", "software_verification", "training_evidence"):
        (root / name).mkdir()
    manifest = create_inputs(root, parent, parent_protocol, SOURCE_ROOT)
    jobs = build_jobs(parent_protocol, manifest, configs)
    training_proof = copy.deepcopy(evidence["provenance"])
    for name in ("completion.json", "provenance.json", *provenance["output_hashes"]):
        path = analysis / name
        bind_source_identity(training_proof, path)
    for name in PRIOR_FREEZES:
        folder = SOURCE_ROOT / "results/studies" / name
        for relative in ("freeze.json", "inputs/manifest.json"):
            path = folder / relative
            bind_source_identity(training_proof, path)
    common.write_json(root / "training_evidence/provenance.json", training_proof)
    common.write_json(root / "training_evidence/worker_equivalence.json", equivalence)
    common.write_json(root / "training_evidence/generator_equivalence.json", generator_proof)
    shutil.copy2(analysis / "rows.json", root / "training_evidence/rows.json")
    for name in ("models.json", "predictions.json"):
        shutil.copy2(analysis / name, root / name)
    common.write_json(root / "contrasts.json", contrasts)
    common.write_json(root / "validation_design.json", {"configurations": configs,
                      "cohorts": {"old": [1, 2], "fresh": [3, 4]}, "protocol": PROTOCOL})
    for path in source_paths():
        target = root / "source_snapshot" / path.relative_to(SOURCE_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    shutil.copy2(verification, root / "software_verification.json")
    for key, name in (("junit", "junit.xml"), ("log", "pytest.log")):
        shutil.copy2(proofs[key], root / "software_verification" / name)
    artifacts = {name: common.sha(root / name) for name in ("models.json", "predictions.json", "contrasts.json", "validation_design.json")}
    protocol = {"study_id": STUDY_ID, "created_utc": common.utc(), "execution_target": "local", "lease": None,
                "environment": environment, "jobs": jobs, "configurations": configs, "total_jobs": 96,
                "input_manifest": "inputs/manifest.json", "training_evidence": "training_evidence/provenance.json",
                "training_parent_root": str(parent), "analysis_root": str(analysis),
                "prediction_artifacts": artifacts, "budget": {"new_trainings": 96, "wall_time_target_seconds": 7200},
                "input_policy": "Two old and two fresh datasets per task; score cohorts separately",
                "selection_policy": "Frozen family nomination by development CV; no new-outcome refitting",
                "failure_policy": "First failure or between-job budget stops; no retry/resume/extension"}
    common.write_json(root / "study.json", protocol)
    frozen = {p.relative_to(root).as_posix(): common.sha(p) for p in sorted(root.rglob("*")) if p.is_file()}
    validate_protocol(root, protocol, frozen)
    common.write_json(root / "freeze.json", {"created_utc": common.utc(), "files": frozen})
    freeze = common.sha(root / "freeze.json")
    common.write_json(root / "run_status.json", {"study_id": STUDY_ID, "status": "prepared", "total_jobs": 96,
                                               "completed_jobs": 0, "freeze_sha256": freeze})
    (root / "README.md").write_text("# Relationship validation\n\nRead SUMMARY.md and run_status.json. "
        "96 new current-method fits; old and fresh datasets are separate cohorts. "
        "All models and forecasts were frozen before new outcomes. Top-K Recall@2 only.\n", encoding="utf-8")
    summarize(root, protocol, "prepared")
    return {"status": "prepared", "root": str(root), "new_trainings": 96, "freeze_sha256": freeze}
