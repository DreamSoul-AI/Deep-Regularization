"""Portable, immutable inputs for the authorized October 28 A1/B1 study.

Ring/XOR equations are adapted from Feature-Selection-Benchmark data.py,
Copyright 2022 Antoine Passemiers, GPL-2.0-or-later. Frozen reference:
results/ablation/fixed_square_broad_20261003_v1/reference/upstream/src/data.py
SHA256 d50d1c19b73fba0626cce66a56a4de0a84c45ad65b4407a933cee2427bb01022.
No historical module is imported, and no training occurs in this module.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold, train_test_split

N_SAMPLES = 1000
N_FOLDS = 6
DATA_SEED_BASE = 2026102800
INIT_SEED_BASE = 2126102800
PERMUTATION_SEED_BASE = 2226102800
VALIDATION_SEED_BASE = 2326102800
PROVENANCE = {
    "source": "results/ablation/fixed_square_broad_20261003_v1/reference/upstream/src/data.py",
    "sha256": "d50d1c19b73fba0626cce66a56a4de0a84c45ad65b4407a933cee2427bb01022",
    "author": "Antoine Passemiers, 2022",
    "license": "GPL-2.0-or-later",
    "adaptation": "Same equations and RandomState draws; isolated RNG instead of global RNG",
}


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(array):
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def generate_dataset(task, seed, n_samples=N_SAMPLES, p=128):
    """Exactly reproduce seeded legacy floating inputs, without global RNG use."""
    if task not in ("ring", "xor") or n_samples < N_FOLDS or p < 2:
        raise ValueError("Expected Ring/XOR, at least six samples and two features")
    raw = np.random.RandomState(seed).rand(n_samples, p)
    if task == "ring":
        radius = np.sqrt((raw[:, 0] - 0.5) ** 2 + (raw[:, 1] - 0.5) ** 2)
        labels = np.abs(radius - 0.35) <= 0.1151
    else:
        labels = (raw[:, 0] - 0.5) * (0.5 - raw[:, 1]) >= 0
    return raw, labels.astype(np.int64)


def dataset_specs():
    """Twelve independent datasets; seeds do not depend on experimental outcomes."""
    for stage_index, (stage, sizes) in enumerate((("A1", (128,)), ("B1", (128, 512)))):
        for task_index, task in enumerate(("ring", "xor")):
            for size_index, p in enumerate(sizes):
                for instance in (1, 2):
                    # Reserve ten integer seeds for the six folds of each dataset.
                    offset = stage_index * 10000 + task_index * 1000 + size_index * 100 + instance * 10
                    yield {"stage": stage, "task": task, "p": p, "instance": instance,
                           "data_seed": DATA_SEED_BASE + offset, "seed_offset": offset}


def make_fold_arrays(raw, labels, outer_train, test, *, permutation_seed,
                     validation_seed=None):
    """Both methods receive identical already-permuted raw train/val/test arrays."""
    raw = np.asarray(raw, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    outer_train, test = np.asarray(outer_train, dtype=np.int64), np.asarray(test, dtype=np.int64)
    if (raw.ndim != 2 or labels.shape != (len(raw),) or not np.isfinite(raw).all()
            or not np.isin(labels, (0, 1)).all()):
        raise ValueError("Invalid raw arrays or labels")
    combined = np.concatenate((outer_train, test))
    if sorted(combined.tolist()) != list(range(len(raw))):
        raise ValueError("Outer train/test must partition all sample IDs exactly once")
    if validation_seed is None:
        train, val = outer_train.copy(), np.empty(0, dtype=np.int64)
    else:
        train, val = train_test_split(outer_train, test_size=0.2, random_state=validation_seed,
                                     shuffle=True, stratify=labels[outer_train])
        # Stable original row order; the training RNG alone determines minibatch order.
        train, val = np.sort(train), np.sort(val)
    permutation = np.random.RandomState(permutation_seed).permutation(raw.shape[1]).astype(np.int64)
    arrays = {"Xraw": raw, "y": labels, "train": train, "val": val,
              "test": test, "outer_train": outer_train, "permutation": permutation,
              "original_feature_ids": permutation.copy(), "support": np.array([0, 1], dtype=np.int64),
              "sample_ids": np.arange(len(raw), dtype=np.int64)}
    for name, rows in (("train", train), ("val", val), ("test", test)):
        arrays[f"X_{name}"] = np.ascontiguousarray(raw[rows][:, permutation])
        arrays[f"y_{name}"] = labels[rows].copy()
    return arrays


def prepare_data(inputs_dir):
    """Create input files exactly once; all returned paths are relative to inputs_dir.

    Preparation refuses an existing directory, including partial preparations.
    Reusing inputs requires checking the existing manifest, never regeneration.
    """
    inputs_dir = Path(inputs_dir)
    inputs_dir.mkdir(parents=True, exist_ok=False)
    records, datasets, seen_rows = [], [], set()
    for spec in dataset_specs():
        raw, labels = generate_dataset(spec["task"], spec["data_seed"], N_SAMPLES, spec["p"])
        row_hashes = [hashlib.sha256(row.tobytes()).hexdigest() for row in raw]
        if len(set(row_hashes)) != len(raw) or seen_rows.intersection(row_hashes):
            raise ValueError("Duplicate generated rows within the new study")
        seen_rows.update(row_hashes)
        dataset_id = f'{spec["stage"]}_{spec["task"]}_p{spec["p"]}_i{spec["instance"]}'
        datasets.append({**spec, "dataset_id": dataset_id, "n_samples": len(raw),
                         "raw_sha256": array_sha256(raw), "labels_sha256": array_sha256(labels),
                         "row_identity_sha256": hashlib.sha256("\n".join(row_hashes).encode()).hexdigest(),
                         "positive_count": int(labels.sum())})
        stage_dir = inputs_dir / spec["stage"]
        stage_dir.mkdir(exist_ok=True)
        for fold, (outer_train, test) in enumerate(KFold(N_FOLDS, shuffle=False).split(raw), 1):
            offset = spec["seed_offset"] + fold
            permutation_seed = PERMUTATION_SEED_BASE + offset
            validation_seed = VALIDATION_SEED_BASE + offset if spec["stage"] == "B1" else None
            arrays = make_fold_arrays(raw, labels, outer_train, test,
                                      permutation_seed=permutation_seed, validation_seed=validation_seed)
            path = stage_dir / f"{dataset_id}_f{fold}.npz"
            np.savez_compressed(path, **arrays)
            records.append({**{k: spec[k] for k in ("stage", "task", "p", "instance", "data_seed")},
                            "k": 2, "fold": fold, "dataset_id": dataset_id,
                            "input_path": path.relative_to(inputs_dir).as_posix(),
                            "init_seed": INIT_SEED_BASE + offset,
                            "permutation_seed": permutation_seed, "validation_seed": validation_seed,
                            "sha256": file_sha256(path),
                            "array_sha256": {k: array_sha256(v) for k, v in arrays.items()},
                            "n_train": len(arrays["train"]), "n_val": len(arrays["val"]),
                            "n_test": len(arrays["test"])})
    manifest = {"schema_version": 1, "study_id": "parameter_lassonet_20261028_v1",
                "generator_provenance": PROVENANCE, "generator_rng": "numpy.random.RandomState.rand",
                "outer_split": {"kind": "KFold", "n_splits": N_FOLDS, "shuffle": False},
                "inner_split": {"A1": "none; full outer training", "B1": "stratified20%; sorted row IDs"},
                "feature_identity": "original_feature_ids maps each model column to its original ID",
                "raw_dtype": "float64", "training_transform": "worker-specific; arrays remain raw U[0,1]",
                "support_usage": "evaluation only; no support-driven split, model or epoch selection",
                "datasets": datasets, "records": records}
    path = inputs_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (inputs_dir / "manifest.sha256").write_text(file_sha256(path) + "\n", encoding="ascii")
    return manifest
