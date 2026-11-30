"""Frozen-study adapter around the current package, without changing its updates.

All splits are already in model-column order. Known support and held-out labels
are consumed only by read-only diagnostics, never by the training algorithm.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
from scipy.special import expit
import sklearn
from sklearn.metrics import roc_auc_score
import torch
from torch.nn import functional as F

from deep_regularization.artifacts import CheckpointStore, capture_rng
from deep_regularization.audit import audit_training
from deep_regularization.config import resolve_config, seal_config
from deep_regularization.data import file_sha256
from deep_regularization.evaluation import evaluate_features
from deep_regularization.models import build_initialized_model
from deep_regularization.readouts import abs_effective_gate
from deep_regularization.regularizers import ratio_norm_value
from deep_regularization.runner import configure_runtime, implementation_identity, write_json
from deep_regularization.training import build_algorithm
from deep_regularization.training.common import clone_tree


def _array_hash(*arrays):
    digest = hashlib.sha256()
    for value in arrays:
        value = np.ascontiguousarray(value)
        digest.update(str(value.dtype).encode())
        digest.update(str(value.shape).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def load_study_input(path, *, expected_support_size=2):
    """Validate and transform shared raw split arrays using package arithmetic."""
    path = Path(path).resolve()
    with np.load(path, allow_pickle=False) as saved:
        keys = {f"{kind}_{split}" for kind in ("X", "y") for split in ("train", "val", "test")}
        keys |= {"original_feature_ids", "support"}
        if not keys <= set(saved.files):
            raise ValueError(f"missing study arrays: {sorted(keys - set(saved.files))}")
        raw = {key: saved[key].copy() for key in keys}
    ids, support = raw["original_feature_ids"], raw["support"]
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or len(ids) < 2
            or np.any(ids < 0) or len(np.unique(ids)) != len(ids)):
        raise ValueError("original_feature_ids must be unique nonnegative integer IDs")
    if (type(expected_support_size) is not int or not 1 <= expected_support_size <= len(ids)
            or support.ndim != 1 or support.dtype.kind not in "iu" or len(support) != expected_support_size
            or len(np.unique(support)) != expected_support_size or not set(support) <= set(ids)):
        raise ValueError("study support differs from its declared number of distinct original IDs")
    tensors, split_hashes = {}, {}
    for split in ("train", "val", "test"):
        x, y = raw[f"X_{split}"], raw[f"y_{split}"]
        if (x.ndim != 2 or x.shape[1] != len(ids) or x.dtype.kind not in "fiu"
                or not np.isfinite(x).all() or np.any(x < 0) or np.any(x > 1)
                or (split != "val" and not len(x))):
            raise ValueError(f"invalid raw {split} inputs")
        if y.shape != (len(x),) or not np.isin(y, [0, 1]).all():
            raise ValueError(f"invalid binary {split} labels")
        # Historical arithmetic: affine transform in the raw float dtype, cast
        # to float32, then square. The shared data already permutes columns.
        affine_raw = x.astype(np.float64) if x.dtype.kind in "iu" else x
        transformed = (2 * affine_raw - 1).astype(np.float32)
        transformed = np.stack((transformed, transformed ** 2), axis=2)
        if not np.isfinite(transformed).all():
            raise ValueError(f"nonfinite transformed {split} inputs")
        labels = y.astype(np.int64)
        tensors[split] = (torch.from_numpy(transformed.copy()), torch.from_numpy(labels.copy()))
        split_hashes[f"{split}_sha256"] = _array_hash(transformed, labels)
    identity = {"path": str(path), "input_sha256": file_sha256(path),
                "input_format": "study_split_arrays_v1", "n_features": len(ids),
                "n_rows": sum(len(tensors[s][1]) for s in tensors),
                "n_train": len(tensors["train"][1]), "n_val": len(tensors["val"][1]),
                "n_test": len(tensors["test"][1]), "original_feature_ids": ids.tolist(),
                "support": support.tolist(), **split_hashes}
    return tensors, tuple(map(int, ids)), tuple(map(int, support)), identity


def _resolved_config(input_path, output, values):
    required = {"C", "rho", "lr", "seed", "device"}
    optional = {"epochs", "batch_size", "hidden_dims", "checkpoint_every", "study_id", "job_id", "protocol_ref"}
    if not required <= set(values) or set(values) - required - optional:
        raise ValueError("worker config requires C/rho/lr/seed/device and only declared optional fields")
    device = values["device"]
    return resolve_config({
        "schema_version": 1, "study_id": values.get("study_id", "parameter-lassonet-20261028"),
        "question": "Authorized A1/B1 fixed-budget parameter or matched-pipeline comparison",
        "phase": "diagnostic", "protocol_ref": values.get("protocol_ref", "PROTOCOL.md"),
        "data": {"source": {"kind": "manifest", "path": str(input_path),
                            "expected_sha256": file_sha256(input_path)},
                 "transform": "affine_2x_minus_1"},
        "model": {"id": "gated_mlp", "version": 1,
                  "params": {"input_mode": "square", "hidden_dims": values.get("hidden_dims", [32, 32]),
                             "activation": "relu", "dropout": 0},
                  "init": {"id": "legacy_default_v1", "seed": values["seed"]}},
        "target": {"id": "effective_gate", "version": 1, "params": {}},
        "regularizer": {"id": "ratio_norm", "version": 1, "params": {}},
        "algorithm": {"id": "admm_ratio_norm", "version": 1,
                      "params": {"C": values["C"], "rho_init": values["rho"]},
                      "solver": {"id": "canonical_signed", "version": 1,
                                 "numerical_profile": "canonical_current_v1"}},
        "training": {"epochs": values.get("epochs", 120), "batch_size": values.get("batch_size", 64),
                     "optimizers": {"neural": {"id": "adam", "version": 1, "lr": values["lr"]}}},
        "evaluation": {"epoch_rule": "final", "metrics": ["recall_at_k", "binary_accuracy"],
                       "k": 2, "readout": {"id": "abs_effective_gate", "version": 1, "params": {}}},
        "runtime": {"device": device, "profile": "cpu_reference_v1" if device == "cpu" else "cuda_reference_v1"},
        "recording": {"output_dir": str(output), "checkpoint": {"every_epochs": values.get("checkpoint_every", 20)}}})


def _tie_diagnostics(scores, support, k=2):
    """Exact-score tie bounds without changing the declared ID tie breaker."""
    values = np.asarray(scores.values)
    ids = np.asarray(scores.original_feature_ids)
    positive = values[values > 0]
    if len(positive) < k:
        recall = len(set(ids[values > 0]).intersection(support)) / len(support)
        return {"boundary_tie": {"ambiguous": False, "score": None, "tied_count": 0,
                                  "available_slots": 0, "rule": "exact_score_nonzero_only"},
                "boundary_crossed_by_tie": False,
                "recall_at_k_lower": recall, "recall_at_k_upper": recall}
    cutoff = float(np.sort(positive)[-k])
    above = values > cutoff
    tied = values == cutoff
    slots = k - int(above.sum())
    truth = np.isin(ids, support)
    above_true, tied_true = int((above & truth).sum()), int((tied & truth).sum())
    tied_false = int(tied.sum()) - tied_true
    return {"boundary_tie": {"ambiguous": bool(tied.sum() > slots), "score": cutoff,
                              "tied_count": int(tied.sum()), "available_slots": slots,
                              "rule": "exact_score_nonzero_only"},
            "boundary_crossed_by_tie": bool(tied.sum() > slots),
            "recall_at_k_lower": (above_true + max(0, slots - tied_false)) / len(support),
            "recall_at_k_upper": (above_true + min(slots, tied_true)) / len(support)}


@torch.no_grad()
def _diagnose(model, tensors, ids, support, C):
    """Read-only evaluation: no data loader, randomness, update or selection."""
    was_training = model.training
    model.eval()
    try:
        scores = abs_effective_gate(model, ids)
        feature = evaluate_features(scores, 2, support)
        feature.update(_tie_diagnostics(scores, support))
        order = np.lexsort((np.asarray(ids), -scores.values))
        ranks = {int(ids[index]): rank + 1 for rank, index in enumerate(order)}
        feature["support_ranks"] = {str(feature_id): ranks[feature_id] for feature_id in support}
        native, predictions = {}, {}
        device = next(model.parameters()).device
        for split, (x, y) in tensors.items():
            if not len(y):
                native[split] = {"n": 0, "bce": None, "accuracy": None, "auc": None}
                predictions[f"{split}_logits"] = np.empty(0, dtype=np.float32)
                predictions[f"{split}_probability"] = np.empty(0, dtype=np.float32)
                continue
            logits = model(x.to(device)).squeeze(-1)
            if logits.shape != y.shape or not torch.isfinite(logits).all():
                raise FloatingPointError(f"nonfinite or malformed {split} logits")
            values = logits.cpu().numpy()
            labels = y.numpy()
            native[split] = {"n": len(y), "bce": float(F.binary_cross_entropy_with_logits(logits, y.to(device).float())),
                             "accuracy": float(np.mean((values >= 0) == labels)),
                             "auc": float(roc_auc_score(labels, values)) if len(np.unique(labels)) == 2 else None}
            predictions[f"{split}_logits"] = values
            predictions[f"{split}_probability"] = expit(values)
        ratio = float(ratio_norm_value(model.effective_gates()))
        return {"evaluation": feature, "native_prediction": native,
                "ratio_norm": ratio, "full_train_objective": native["train"]["bce"] + C * ratio}, predictions
    finally:
        model.train(was_training)


def run_current_job(input_path, output_dir, config: dict) -> dict:
    """Run a new fixed-budget job once. Existing output is never retried."""
    started = time.perf_counter()
    input_path, output = Path(input_path).resolve(), Path(output_dir).resolve()
    validated = _resolved_config(input_path, output, config)
    cfg = validated.to_dict()
    tensors, ids, support, input_identity = load_study_input(input_path)
    output.mkdir(parents=True, exist_ok=False)
    lock = output / "run.lock"
    lock.write_text(json.dumps({"pid": os.getpid(), "job_id": config.get("job_id"), "automatic_retry": False}), encoding="utf-8")
    model = algorithm = epoch_start_u = None
    try:
        write_json(output / "requested_config.json", config)
        environment = configure_runtime(cfg["runtime"])
        environment["scikit_learn"] = sklearn.__version__
        implementation = implementation_identity()
        implementation["study_adapter_sha256"] = file_sha256(__file__)
        sealed = seal_config(validated, input_identity, environment, implementation_identity=implementation,
                             job_identity={"study_job_id": config.get("job_id", output.name)})
        envelope = sealed.to_dict()
        write_json(output / "resolved_config.json", envelope)
        identity = {"training_hash": sealed.training_hash, "job_id": sealed.job_id,
                    "resolved_config_sha256": file_sha256(output / "resolved_config.json")}
        store = CheckpointStore(output, identity, keep_last=2)
        model, initialization = build_initialized_model(cfg["model"], len(ids), device=cfg["runtime"]["device"])
        algorithm = build_algorithm(model, cfg["algorithm"], cfg["training"])
        write_json(output / "initialization.json", initialization)
        initial = algorithm.snapshot()
        store.save(initial, 0, kind="initial")
        diagnostics, _ = _diagnose(model, tensors, ids, support, config["C"])
        write_json(output / "initial_diagnostics.json", diagnostics)
        total = cfg["training"]["epochs"]
        def progress(status):
            return {"status": status, "method": "current_square_admm", "pid": os.getpid(),
                    "completed_epochs": algorithm.completed_epochs, "total_epochs": total,
                    "global_step": algorithm.global_step, "elapsed_seconds": time.perf_counter() - started}
        write_json(output / "run_status.json", progress("running"))
        while algorithm.completed_epochs < total:
            epoch_start_u = algorithm.u.detach().clone()
            row = algorithm.run_epoch(*tensors["train"])
            diagnostics, predictions = _diagnose(model, tensors, ids, support, config["C"])
            row.update(diagnostics)
            store.append_log(row)
            epoch = algorithm.completed_epochs
            if epoch == total:
                store.save(algorithm.snapshot(), epoch, kind="final")
            elif epoch % cfg["recording"]["checkpoint"]["every_epochs"] == 0:
                store.save(algorithm.snapshot(), epoch)
            write_json(output / "run_status.json", progress("running"))
        final = store.load("final")
        audit = audit_training(initial, final, store.history("final"), cfg["training"],
                               n_train=len(tensors["train"][1]), algorithm_config=cfg["algorithm"],
                               runtime_device=cfg["runtime"]["device"])
        np.savez_compressed(output / "native_predictions.npz", **predictions,
                            **{f"{split}_y": y.numpy() for split, (_, y) in tensors.items()})
        result = {**progress("complete_audited"), "training_hash": sealed.training_hash,
                  "input_sha256": input_identity["input_sha256"], "evaluation": diagnostics["evaluation"],
                  "native_prediction": {"policy": "fixed_final_epoch", **diagnostics["native_prediction"]},
                  "ratio_norm": diagnostics["ratio_norm"], "full_train_objective": diagnostics["full_train_objective"],
                  "scores_in_model_order": abs_effective_gate(model, ids).values.tolist(),
                  "original_feature_ids": list(ids), "audit": audit}
        write_json(output / "audit.json", audit)
        write_json(output / "result.json", result)
        pointer = json.loads((output / "checkpoints/latest.json").read_text(encoding="utf-8"))
        write_json(output / "completion.json", {"final_checkpoint_id": pointer["final"]["checkpoint_id"],
                                                "result_sha256": file_sha256(output / "result.json"),
                                                "audit_sha256": file_sha256(output / "audit.json"),
                                                "predictions_sha256": file_sha256(output / "native_predictions.npz")})
        write_json(output / "run_status.json", result)
        return result
    except BaseException as error:
        # This is a diagnostic failure dump, deliberately not a resumable
        # epoch-boundary checkpoint. Nonfinite values must remain visible.
        failure = {"status": "failed", "method": "current_square_admm", "error_type": type(error).__name__,
                   "error": str(error), "automatic_retry": False, "elapsed_seconds": time.perf_counter() - started,
                   "completed_epochs": algorithm.completed_epochs if algorithm else 0,
                   "input_path": str(input_path), "input_sha256": input_identity["input_sha256"]}
        write_json(output / "run_status.json", failure)
        (output / "failure_traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        if model is not None and algorithm is not None:
            try:
                with torch.no_grad():
                    numeric = {"model": clone_tree(model.state_dict()), "optimizer": clone_tree(algorithm.optimizer.state_dict()),
                               "g": clone_tree(model.effective_gates()), "z": clone_tree(algorithm.z), "u": clone_tree(algorithm.u),
                               "prox_center": clone_tree(model.effective_gates() + (epoch_start_u if epoch_start_u is not None else algorithm.u)),
                               "epoch_start_u": clone_tree(epoch_start_u),
                               "C": algorithm.C, "rho": algorithm.rho, "in_epoch": algorithm.in_epoch,
                               "global_step": algorithm.global_step, "randomness": capture_rng(), "failure": failure}
                torch.save(numeric, output / "failure_numeric_state.pt")
            except Exception as dump_error:
                failure["numeric_dump_error"] = f"{type(dump_error).__name__}: {dump_error}"
                write_json(output / "run_status.json", failure)
        raise
    finally:
        lock.unlink(missing_ok=True)
