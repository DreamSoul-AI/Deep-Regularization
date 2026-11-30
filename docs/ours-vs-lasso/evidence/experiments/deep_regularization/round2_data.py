"""Immutable fresh inputs for the October 29 grid and skip-attribution study.

This module prepares data only. It imports the previously verified Ring/XOR
generator, preserves its provenance, and never imports a training entry point.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from experiments.deep_regularization.study_data import (
    PROVENANCE, array_sha256, file_sha256, generate_dataset,
)


STUDY_ID = "grid_skip_20261029_v1"
N_SAMPLES = 1000
GRID_VALUES = {"C": (0.001, 0.01, 0.1), "rho": (0.1, 1.0, 10.0),
               "lr": (0.0001, 0.001, 0.01)}
DATA_SEED_BASE = 2626102900
INIT_SEED_BASE = 2726102900
PERMUTATION_SEED_BASE = 2826102900
SPLIT_SEED_BASE = 2926102900
VALIDATION_SEED_BASE = 3026102900
PRIOR_MANIFEST = (Path(__file__).resolve().parents[2]
                  / "results/studies/parameter_lassonet_20261028_v1/inputs/manifest.json")


def parameter_grid():
    """The complete 3 x 3 x 3 grid, in fixed C/rho/learning-rate order."""
    for (ci, c), (ri, rho), (li, lr) in itertools.product(
            enumerate(GRID_VALUES["C"]), enumerate(GRID_VALUES["rho"]),
            enumerate(GRID_VALUES["lr"])):
        yield {"point": f"grid_c{ci}_r{ri}_l{li}", "C": c, "rho": rho, "lr": lr}


def dataset_specs():
    """Four p128 grid datasets and four separate XOR skip datasets."""
    for stage_index, (stage, tasks, sizes) in enumerate((
            ("grid", ("ring", "xor"), (128,)),
            ("skip", ("xor",), (128, 512)))):
        for task in tasks:
            task_index = ("ring", "xor").index(task)
            for size_index, p in enumerate(sizes):
                for instance in (1, 2):
                    offset = stage_index * 10000 + task_index * 1000 + size_index * 100 + instance * 10
                    yield {"stage": stage, "task": task, "p": p, "instance": instance,
                           "fold": 1, "data_seed": DATA_SEED_BASE + offset,
                           "init_seed": INIT_SEED_BASE + offset,
                           "permutation_seed": PERMUTATION_SEED_BASE + offset,
                           "split_seed": SPLIT_SEED_BASE + offset,
                           "validation_seed": VALIDATION_SEED_BASE + offset if stage == "skip" else None}


def _seed_values(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if key.endswith("_seed") and isinstance(child, int):
                yield child
            else:
                yield from _seed_values(child)
    elif isinstance(value, list):
        for child in value:
            yield from _seed_values(child)


def check_prior_manifest(specs, prior_manifest_path):
    """Reject overlap with the prior study's recorded RNG identities."""
    prior_path = Path(prior_manifest_path)
    expected = prior_path.with_suffix(".sha256").read_text(encoding="ascii").strip()
    actual = file_sha256(prior_path)
    if expected != actual:
        raise ValueError("Prior input manifest SHA256 mismatch")
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    prior_seeds = set(_seed_values(prior))
    new_seeds = list(_seed_values(specs))
    if len(set(new_seeds)) != len(new_seeds):
        raise ValueError("Round-two seed namespaces overlap")
    if not new_seeds or not all(0 <= seed < 2 ** 32 for seed in new_seeds):
        raise ValueError("Round-two seeds must be unsigned 32-bit values")
    overlap = prior_seeds.intersection(new_seeds)
    if overlap:
        raise ValueError(f"Round-two seeds overlap prior inputs: {sorted(overlap)}")
    return prior, {"study_id": prior["study_id"], "manifest_sha256": actual,
                   "recorded_seed_count": len(prior_seeds),
                   "new_seed_count": len(new_seeds), "seed_intersection": []}


def make_arrays(raw, labels, *, stage, split_seed, permutation_seed, validation_seed=None):
    """Split by labels only, then permute features; keep all saved inputs raw."""
    raw = np.asarray(raw, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if (stage not in ("grid", "skip") or raw.ndim != 2 or raw.shape[1] < 2
            or labels.shape != (len(raw),) or not np.isfinite(raw).all()
            or np.any(raw < 0) or np.any(raw > 1) or not np.isin(labels, (0, 1)).all()):
        raise ValueError("Expected a declared stage and finite raw binary-classification data")
    if (stage == "skip") != (validation_seed is not None):
        raise ValueError("Only the skip stage requires an explicit validation seed")
    rows = np.arange(len(raw), dtype=np.int64)
    outer_train, test = train_test_split(rows, test_size=0.2, shuffle=True,
                                        stratify=labels, random_state=split_seed)
    outer_train, test = np.sort(outer_train), np.sort(test)
    if stage == "skip":
        train, val = train_test_split(outer_train, test_size=0.1, shuffle=True,
                                     stratify=labels[outer_train], random_state=validation_seed)
        train, val = np.sort(train), np.sort(val)
    else:
        train, val = outer_train.copy(), np.empty(0, dtype=np.int64)
    permutation = np.random.RandomState(permutation_seed).permutation(raw.shape[1]).astype(np.int64)
    arrays = {"Xraw": raw, "y": labels, "train": train, "val": val, "test": test,
              "outer_train": outer_train, "sample_ids": rows, "permutation": permutation,
              "original_feature_ids": permutation.copy(), "support": np.array([0, 1], dtype=np.int64)}
    for split, indices in (("train", train), ("val", val), ("test", test)):
        arrays[f"X_{split}"] = np.ascontiguousarray(raw[indices][:, permutation])
        arrays[f"y_{split}"] = labels[indices].copy()
    return arrays


def build_inputs(inputs_dir, *, prior_manifest_path=None):
    """Create eight input files exactly once and return their sealed manifest.

    ``relative_path`` is relative to ``inputs_dir``. Each input is shared by all
    paired configurations of its stage; there is one split per independent
    dataset. A partially created directory is preserved and cannot be retried.
    """
    inputs_dir = Path(inputs_dir)
    if inputs_dir.exists():
        raise FileExistsError(f"Refusing to overwrite round-two inputs: {inputs_dir}")
    specs = list(dataset_specs())
    identities = {(s["stage"], s["task"], s["p"], s["instance"]) for s in specs}
    if len(identities) != len(specs):
        raise ValueError("Duplicate round-two dataset identities")
    prior_path = Path(prior_manifest_path) if prior_manifest_path is not None else PRIOR_MANIFEST
    prior, prior_check = check_prior_manifest(specs, prior_path)
    prior_raw_hashes = {dataset["raw_sha256"] for dataset in prior["datasets"]}
    inputs_dir.mkdir(parents=True, exist_ok=False)
    datasets, records, seen_row_hashes = [], [], set()
    for spec in specs:
        raw, labels = generate_dataset(spec["task"], spec["data_seed"], N_SAMPLES, spec["p"])
        raw_hash = array_sha256(raw)
        if raw_hash in prior_raw_hashes:
            raise ValueError("A new dataset repeats a prior raw dataset")
        row_hashes = [hashlib.sha256(row.tobytes()).hexdigest() for row in raw]
        if len(set(row_hashes)) != len(raw) or seen_row_hashes.intersection(row_hashes):
            raise ValueError("Duplicate raw rows within round two")
        seen_row_hashes.update(row_hashes)
        arrays = make_arrays(raw, labels, **{key: spec[key] for key in
                             ("stage", "split_seed", "permutation_seed", "validation_seed")})
        dataset_id = f"{spec['stage']}_{spec['task']}_p{spec['p']}_i{spec['instance']}"
        stage_dir = inputs_dir / spec["stage"]
        stage_dir.mkdir(exist_ok=True)
        path = stage_dir / f"{dataset_id}_f1.npz"
        np.savez_compressed(path, **arrays)
        datasets.append({**spec, "dataset_id": dataset_id, "n_samples": len(raw),
                         "raw_sha256": raw_hash, "labels_sha256": array_sha256(labels),
                         "row_identity_sha256": hashlib.sha256("\n".join(row_hashes).encode()).hexdigest(),
                         "positive_count": int(labels.sum())})
        records.append({**spec, "k": 2, "dataset_id": dataset_id,
                        "relative_path": path.relative_to(inputs_dir).as_posix(),
                        "sha256": file_sha256(path),
                        "array_sha256": {key: array_sha256(value) for key, value in arrays.items()},
                        "indices": {key: arrays[key].tolist() for key in ("train", "val", "test", "outer_train")},
                        "feature_permutation": arrays["permutation"].tolist(),
                        "n_train": len(arrays["train"]), "n_val": len(arrays["val"]),
                        "n_test": len(arrays["test"])})
    manifest = {"schema_version": 1, "study_id": STUDY_ID, "generator_provenance": PROVENANCE,
                "generator_rng": "numpy.random.RandomState.rand", "n_samples_per_dataset": N_SAMPLES,
                "outer_split": {"kind": "stratified_holdout", "test_fraction": 0.2,
                                "splits_per_independent_dataset": 1, "saved_row_order": "ascending original ID"},
                "inner_split": {"grid": "none", "skip": "stratified10% of outer-training rows"},
                "training_transform": {"grid": "worker affine2x-1 followed by local square",
                                       "skip": "worker train-fit standardization; saved arrays remain raw"},
                "support_usage": "read-only diagnostics only; no support-driven split, epoch or model selection",
                "paired_identity": "All configurations/arms use the same input, feature permutation and initialization seed per dataset",
                "prior_identity_check": prior_check, "grid": list(parameter_grid()),
                "datasets": datasets, "records": records}
    path = inputs_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    path.with_suffix(".sha256").write_text(file_sha256(path) + "\n", encoding="ascii")
    return manifest
