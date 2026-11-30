"""Frozen original LassoNet reference for the authorized A1/B1 study.

The wrapper observes the installed 0.0.20 implementation; it does not replace
its objective, hierarchy, optimizers, proximal update, or warm-started path.
True support is used only for saved diagnostic readouts after each path point.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from functools import partial
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
import traceback

import numpy as np
import torch
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

from deep_regularization.runner import configure_runtime


BENCHMARK_PROFILE = {
    "package_version": "0.0.20",
    "hidden_dims": [32, 32],
    "n_iters": [30, 30],
    "batch_size": 64,
    "dropout": 0.0,
    "patience": [10, 10],
    "lambda_start": 3.2768,
    "lambda_seq": None,
    "path_multiplier": 1.02,
    "M": 10.0,
    "gamma": 0.0,
    "gamma_skip": 0.0,
    "groups": None,
    "backtrack": False,
    "val_size": 0.1,
    "tol": 0.9999,
    "class_weight": None,
    "dense_optimizer": {"name": "Adam", "lr": 0.001},
    "path_optimizer": {"name": "SGD", "lr": 0.001, "momentum": 0.9},
    "verbose": 0,
}


class PathBudgetExceeded(RuntimeError):
    """The declared number of sparse path points was used without completion."""


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _now():
    return datetime.now(timezone.utc).isoformat()


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_cpu_tree(item) for item in value)
    return value


def rank_features(scores, original_feature_ids):
    """Descending removal lambda, with ascending original ID for exact ties."""
    scores = np.asarray(scores)
    ids = np.asarray(original_feature_ids)
    if scores.shape != ids.shape or scores.ndim != 1 or np.isnan(scores).any():
        raise ValueError("scores and original feature IDs must be matching vectors without NaN")
    return np.lexsort((ids, -scores))


def boundary_tie_diagnostics(scores, ids, support, k=2):
    """Expose support sensitivity to a tie crossing the Top-K boundary."""
    scores, ids = np.asarray(scores), np.asarray(ids)
    support = set(support)
    boundary = float(scores[rank_features(scores, ids)[k - 1]])
    above, tied = scores > boundary, scores == boundary
    n_above, n_tied = int(above.sum()), int(tied.sum())
    support_above = len(set(ids[above].tolist()) & support)
    support_tied = len(set(ids[tied].tolist()) & support)
    slots = k - n_above
    return {
        "boundary_score": boundary, "boundary_tie_count": n_tied,
        "slots_from_boundary_tie": slots, "boundary_crossed_by_tie": n_tied > slots,
        "boundary_support_count": support_tied,
        "recall_at_k_lower": (support_above + max(0, slots - (n_tied - support_tied))) / len(support),
        "recall_at_k_upper": (support_above + min(slots, support_tied)) / len(support),
    }


def _prediction_metrics(y, probabilities):
    probabilities = np.asarray(probabilities)
    if probabilities.shape != (len(y), 2) or not np.isfinite(probabilities).all():
        raise FloatingPointError("native probabilities must be finite binary class probabilities")
    return {
        "n": len(y), "bce": float(log_loss(y, probabilities, labels=[0, 1])),
        "auc": float(roc_auc_score(y, probabilities[:, 1])) if len(np.unique(y)) == 2 else None,
        "accuracy": float(accuracy_score(y, probabilities.argmax(axis=1))),
    }


def _load_input(path):
    required = ["X_train", "y_train", "X_val", "y_val", "X_test", "y_test",
                "original_feature_ids", "support"]
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key].copy() for key in required}
    ids = data["original_feature_ids"]
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("original_feature_ids must be an integer permutation")
    if sorted(ids.tolist()) != list(range(len(ids))):
        raise ValueError("original_feature_ids must permute 0..p-1")
    support = data["support"]
    if (support.shape != (2,) or not np.issubdtype(support.dtype, np.integer)
            or len(set(support.tolist())) != 2 or not set(support.tolist()) <= set(ids.tolist())):
        raise ValueError("this protocol requires two distinct original support IDs")
    for split in ("train", "val", "test"):
        X, y = data["X_" + split], data["y_" + split]
        if X.ndim != 2 or X.shape != (len(y), len(ids)) or y.ndim != 1 or len(y) == 0:
            raise ValueError(f"invalid {split} array shape")
        if not np.isfinite(X).all() or np.any(X < 0) or np.any(X > 1):
            raise ValueError("LassoNet inputs must be finite raw values in [0,1]")
        if not np.isin(y, [0, 1]).all():
            raise ValueError("labels must be binary 0/1")
    if len(np.unique(data["y_train"])) != 2:
        raise ValueError("training input must contain both classes")
    return data


def package_provenance():
    """Hash all installed implementation files, not just the version label."""
    import lassonet

    package = Path(lassonet.__file__).resolve().parent
    return {
        "version": importlib.metadata.version("lassonet"),
        "package_directory": str(package),
        "sources": {p.relative_to(package).as_posix(): _sha256(p)
                    for p in sorted(package.rglob("*.py"))},
    }


def run_lassonet_job(input_path, output_dir, config: dict):
    """Run once; existing outputs and closed failures are never overwritten.

    ``profile`` must equal BENCHMARK_PROFILE. CPU is frozen for this reference:
    the unmodified 0.0.20 CUDA prox uses cumsum, unsupported under strict
    deterministic algorithms by the installed PyTorch 2.5.1 CUDA implementation.
    Status is completed, failed, or budget_exhausted. Incomplete jobs have no
    final support-recovery score and must not be treated as zero recovery.
    """
    import lassonet

    expected = {"seed", "device", "runtime_profile", "max_sparse_points", "profile"}
    if set(config) != expected or config["profile"] != BENCHMARK_PROFILE:
        raise ValueError("explicit frozen LassoNet configuration required")
    if type(config["seed"]) is not int or not 0 <= config["seed"] < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    if type(config["max_sparse_points"]) is not int or config["max_sparse_points"] < 1:
        raise ValueError("max_sparse_points must be positive")
    if config["device"] != "cpu" or config["runtime_profile"] != "cpu_reference_v1":
        raise ValueError("original LassoNet reference requires the frozen deterministic CPU profile")
    provenance = package_provenance()
    if provenance["version"] != BENCHMARK_PROFILE["package_version"]:
        raise ValueError("installed LassoNet version differs from the frozen profile")
    input_path, output = Path(input_path).resolve(), Path(output_dir).resolve()
    data = _load_input(input_path)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite an existing LassoNet job: {output}")
    with (output / "run.lock").open("x", encoding="utf-8") as stream:
        stream.write(json.dumps({"pid": os.getpid(), "started_at": _now()}))

    started = time.perf_counter()
    result = {
        "method": "lassonet_original", "status": "running", "started_at": _now(),
        "input_path": str(input_path), "input_sha256": _sha256(input_path),
        "config": deepcopy(config), "package": provenance,
        "readout": "official first-removal-lambda feature_importances_; original-ID tie break",
        "native_model_selection": "earliest minimum validation loss across dense and sparse path points",
        "evaluation_scope": "native predictor; no selected-feature RF refit",
        "path_points": 0, "sparse_points": 0, "total_epochs": 0, "optimizer_steps": 0,
    }
    _write_json(output / "resolved_config.json", result)
    model = None
    best = {"val_loss": math.inf, "path_index": None, "state": None}
    ids, support = data["original_feature_ids"], set(data["support"].tolist())
    removals = torch.full((len(ids),), float("inf"))
    current = None
    records = []

    class ObservedClassifier(lassonet.LassoNetClassifier):
        def _train(self, X_train, y_train, X_val, y_val, **kwargs):
            # The installed implementation executes every update. On an error,
            # preserve the active tensors and optimizer rather than retrying.
            phase = "dense" if kwargs["lambda_"] == 0 else "sparse"
            result.setdefault("resolved_optimizers", {})[phase] = {
                "class": type(kwargs["optimizer"]).__name__,
                "defaults": deepcopy(kwargs["optimizer"].defaults),
            }
            _write_json(output / "resolved_config.json", result)
            if phase == "dense":
                numpy_rng = np.random.get_state()
                torch.save({
                    "model": _cpu_tree(self.model.state_dict()),
                    "optimizer": _cpu_tree(kwargs["optimizer"].state_dict()),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if config["device"].startswith("cuda") else [],
                    "python_rng": random.getstate(),
                    "numpy_rng": {"algorithm": numpy_rng[0], "keys": numpy_rng[1].tolist(),
                                  "position": numpy_rng[2], "has_gauss": numpy_rng[3],
                                  "cached_gaussian": numpy_rng[4]},
                }, output / "initial_state.pt")
            try:
                return super()._train(X_train, y_train, X_val, y_val, **kwargs)
            except Exception:
                torch.save({
                    "model": _cpu_tree(self.model.state_dict()),
                    "optimizer": _cpu_tree(kwargs["optimizer"].state_dict()),
                    "X_train": X_train.detach().cpu(), "y_train": y_train.detach().cpu(),
                    "X_val": X_val.detach().cpu(), "y_val": y_val.detach().cpu(),
                    "lambda": kwargs["lambda_"], "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if config["device"].startswith("cuda") else [],
                }, output / "failure_training_state.pt")
                raise

    def observe(estimator, history):
        nonlocal current
        item = history[-1]
        index = len(history) - 1
        numeric = {key: float(getattr(item, key)) for key in (
            "lambda_", "objective", "loss", "val_objective", "val_loss", "regularization",
            "l2_regularization", "l2_regularization_skip")}
        if not all(math.isfinite(value) for value in numeric.values()):
            raise FloatingPointError(f"nonfinite LassoNet path record at {index}")
        if not all(torch.isfinite(parameter).all().item() for parameter in estimator.model.parameters()):
            raise FloatingPointError(f"nonfinite LassoNet parameters at {index}")
        selected = item.selected.detach().cpu()
        if current is None:
            current = selected.clone()
        else:
            removals[current & ~selected] = item.lambda_
            current &= selected
        count = int(selected.sum())
        n_train = len(data["y_train"])
        steps_per_epoch = n_train // min(BENCHMARK_PROFILE["batch_size"], n_train)
        ranking = rank_features(removals.numpy(), ids)
        ranks = {str(feature): int(np.flatnonzero(ids[ranking] == feature)[0] + 1)
                 for feature in sorted(support)}
        record = {
            "path_index": index, **numeric, "epochs": int(item.n_iters),
            "optimizer_steps": int(item.n_iters) * steps_per_epoch,
            "selected_count": count, "selected_original_ids": ids[selected.numpy()].tolist(),
            "first_removal_lambda": [float(value) if torch.isfinite(value) else None for value in removals],
            "unremoved_score_encoding": "null means +infinity; scores are provisional until path completion",
            "support_ranks_provisional": ranks,
            "train_prediction": _prediction_metrics(data["y_train"], estimator.predict_proba(data["X_train"])),
            "validation_prediction": _prediction_metrics(data["y_val"], estimator.predict_proba(data["X_val"])),
            "test_prediction": _prediction_metrics(data["y_test"], estimator.predict_proba(data["X_test"])),
            "prediction_diagnostic_policy": "test metrics are recorded only; path and model selection use validation loss",
            "elapsed_seconds": time.perf_counter() - started,
        }
        if index == 0:
            torch.save(_cpu_tree(estimator.model.state_dict()), output / "dense_state.pt")
        if numeric["val_loss"] < best["val_loss"]:
            best.update(val_loss=numeric["val_loss"], path_index=index,
                        state=_cpu_tree(estimator.model.state_dict()))
            torch.save(best["state"], output / "best_validation_state.pt")
        records.append(record)
        with (output / "path.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
        result.update(path_points=len(records), sparse_points=index,
                      total_epochs=sum(row["epochs"] for row in records),
                      optimizer_steps=sum(row["optimizer_steps"] for row in records),
                      last_lambda=numeric["lambda_"], last_selected_count=count,
                      best_validation_path_index=best["path_index"],
                      elapsed_seconds=time.perf_counter() - started, updated_at=_now())
        _write_json(output / "status.json", result)
        if index >= config["max_sparse_points"] and count > 0:
            raise PathBudgetExceeded(f"{index} sparse points exhausted with {count} remaining features")

    try:
        environment = configure_runtime({"device": config["device"], "profile": config["runtime_profile"]})
        result["environment"] = environment
        random.seed(config["seed"])
        np.random.seed(config["seed"])
        torch.manual_seed(config["seed"])
        if config["device"].startswith("cuda"):
            torch.cuda.manual_seed_all(config["seed"])
        kwargs = {key: deepcopy(value) for key, value in BENCHMARK_PROFILE.items()
                  if key not in {"package_version", "dense_optimizer", "path_optimizer"}}
        kwargs["hidden_dims"] = tuple(kwargs["hidden_dims"])
        kwargs["n_iters"] = tuple(kwargs["n_iters"])
        kwargs["patience"] = tuple(kwargs["patience"])
        kwargs.update(device=config["device"], random_state=config["seed"], torch_seed=config["seed"],
                      optim=(partial(torch.optim.Adam, lr=0.001),
                             partial(torch.optim.SGD, lr=0.001, momentum=0.9)))
        model = ObservedClassifier(**kwargs)
        history = model.path(data["X_train"], data["y_train"], X_val=data["X_val"], y_val=data["y_val"],
                             return_state_dicts=False, callback=observe)
        scores = model.feature_importances_.detach().cpu().numpy()
        if history[-1].selected.any() or not np.isfinite(scores).all():
            raise FloatingPointError("path did not finish with finite first-removal scores")
        if not np.array_equal(scores, removals.numpy()):
            raise AssertionError("saved path scores differ from installed official feature_importances_")
        torch.save(_cpu_tree(model.model.state_dict()), output / "final_path_state.pt")
        ranking = rank_features(scores, ids)
        top2 = ids[ranking[:2]].tolist()
        ties = boundary_tie_diagnostics(scores, ids, support)
        model.load(best["state"])
        predictions = {split: model.predict_proba(data["X_" + split]) for split in ("train", "val", "test")}
        np.savez_compressed(output / "predictions.npz", **predictions)
        np.savez_compressed(output / "scores.npz", scores=scores, original_feature_ids=ids,
                            ranked_original_feature_ids=ids[ranking])
        result.update(
            status="completed", top2_original_ids=top2,
            recall_at_2=len(set(top2) & support) / 2,
            exact_support=set(top2) == support,
            evaluation={"recall_at_k": len(set(top2) & support) / 2, "k": 2,
                        "selected_original_ids": top2, "exact_support": set(top2) == support,
                        **ties},
            support_ranks={str(feature): int(np.flatnonzero(ids[ranking] == feature)[0] + 1)
                           for feature in sorted(support)},
            best_validation_loss=best["val_loss"],
            native_prediction={split: _prediction_metrics(data["y_" + split], predictions[split])
                               for split in predictions},
        )
    except Exception as exc:
        result.update(status="budget_exhausted" if isinstance(exc, PathBudgetExceeded) else "failed",
                      error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
        shutil.copy2(input_path, output / "failure_input.npz")
        if model is not None and model.model is not None:
            torch.save({"model": _cpu_tree(model.model.state_dict()), "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state_all() if config["device"].startswith("cuda") else []},
                       output / "failure_state.pt")
    finally:
        result.update(finished_at=_now(), elapsed_seconds=time.perf_counter() - started)
        _write_json(output / "result.json", result)
        _write_json(output / "status.json", result)
        (output / "run.lock").unlink()
        if result["status"] == "completed":
            artifacts = {path.relative_to(output).as_posix(): _sha256(path)
                         for path in sorted(output.iterdir()) if path.is_file()}
            _write_json(output / "completion.json", {
                "schema": 1, "status": "completed", "input_sha256": result["input_sha256"],
                "result_sha256": artifacts["result.json"], "artifact_hashes": artifacts,
            })
    return result
