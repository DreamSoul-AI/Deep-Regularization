"""Read a declared input once; training receives no evaluation metadata."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Mapping

import numpy as np
import torch


@dataclass(frozen=True)
class TrainData:
    x: torch.Tensor
    y: torch.Tensor


@dataclass(frozen=True)
class EvaluationData:
    x: torch.Tensor
    y: torch.Tensor
    original_feature_ids: tuple[int, ...]
    support: tuple[int, ...] | None


@dataclass(frozen=True)
class InputBundle:
    train: TrainData
    evaluation: EvaluationData
    identity: dict


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_hash(*arrays) -> str:
    digest = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        digest.update(str(a.dtype).encode())
        digest.update(str(a.shape).encode())
        digest.update(a.tobytes())
    return digest.hexdigest()


def _indices(value, upper: int, name: str, *, nonempty=True):
    a = np.asarray(value)
    if (a.ndim != 1 or a.dtype.kind not in "iu" or (nonempty and not len(a))
            or len(np.unique(a)) != len(a) or np.any(a < 0) or np.any(a >= upper)):
        raise ValueError(f"{name} must contain unique in-range integer indices")
    return a.astype(np.int64)


def load_input(config: Mapping, *, input_mode: str, base_dir: str | Path = ".",
               support_ref: str | None = None) -> InputBundle:
    source = config["source"]
    if source["kind"] != "manifest" or config["transform"] != "affine_2x_minus_1":
        raise ValueError("this version reads an existing manifest/NPZ with affine_2x_minus_1")
    path = (Path(base_dir) / source["path"]).resolve()
    declared_hash = file_sha256(path)
    if source.get("expected_sha256") and declared_hash != source["expected_sha256"]:
        raise ValueError("declared input hash does not match")
    manifest_identity = None
    if path.suffix.lower() == ".json":
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if set(manifest) != {"schema_version", "npz", "sha256"} or manifest["schema_version"] != 1:
            raise ValueError("manifest requires schema_version=1, npz and sha256 only")
        manifest_identity = {"path": str(path), "sha256": declared_hash}
        path = (path.parent / manifest["npz"]).resolve()
        if file_sha256(path) != manifest["sha256"]:
            raise ValueError("manifest NPZ hash does not match")
    input_hash = file_sha256(path)
    with np.load(path, allow_pickle=False) as archive:
        required = {"Xraw", "y", "train", "test", "permutation"}
        if not required <= set(archive.files):
            raise ValueError(f"missing input arrays: {sorted(required - set(archive.files))}")
        raw, y = archive["Xraw"], archive["y"]
        if (raw.ndim != 2 or raw.dtype.kind not in "fiu" or not np.isfinite(raw).all()
                or min(raw.shape) < 1):
            raise ValueError("Xraw must be a finite nonempty numeric matrix")
        n, p = raw.shape
        if y.shape != (n,) or not np.isin(y, [0, 1]).all():
            raise ValueError("y must be a binary vector matching the rows")
        train = _indices(archive["train"], n, "train")
        test = _indices(archive["test"], n, "test", nonempty=False)
        perm = _indices(archive["permutation"], p, "permutation")
        if len(perm) != p or np.intersect1d(train, test).size:
            raise ValueError("permutation must cover every feature and train/test must be disjoint")
        support = archive["support"].copy() if "support" in archive.files else None
    support_hash = None
    if support_ref is not None:
        support_path = (Path(base_dir) / support_ref).resolve()
        external_support = json.loads(support_path.read_text(encoding="utf-8"))
        if support is not None and not np.array_equal(np.sort(support), np.sort(external_support)):
            raise ValueError("NPZ and explicit support disagree")
        support = external_support
        support_hash = file_sha256(support_path)
    if support is not None:
        support = tuple(map(int, _indices(support, p, "support")))
    # Cast BEFORE constructing x*x, exactly as the frozen square implementation.
    # Integer containers must not perform unsigned wraparound or signed overflow.
    # Historical floating inputs keep their original arithmetic precision.
    transform_raw = raw.astype(np.float64) if raw.dtype.kind in "iu" else raw
    x = (2 * transform_raw[:, perm] - 1).astype(np.float32)
    if input_mode == "square":
        x = np.stack((x, np.square(x)), axis=2).astype(np.float32)
    elif input_mode != "raw":
        raise ValueError("unsupported input mode")
    if not np.isfinite(x).all():
        raise ValueError("transformed input contains nonfinite values")
    y = y.astype(np.int64)
    identity = {"path": str(path), "input_sha256": input_hash,
                "manifest": manifest_identity, "support_sha256": support_hash,
                "n_features": p, "n_rows": n, "n_train": len(train), "n_test": len(test),
                "train_sha256": _array_hash(train, x[train], y[train]),
                "test_sha256": _array_hash(test, x[test], y[test]),
                "original_feature_ids": perm.tolist(),
                "feature_layout": {"mode": input_mode, "channels": ["x", "x_squared"] if input_mode == "square" else ["x"]}}
    return InputBundle(TrainData(torch.from_numpy(x[train].copy()), torch.from_numpy(y[train].copy())),
                       EvaluationData(torch.from_numpy(x[test].copy()), torch.from_numpy(y[test].copy()),
                                      tuple(map(int, perm)), support), identity)
