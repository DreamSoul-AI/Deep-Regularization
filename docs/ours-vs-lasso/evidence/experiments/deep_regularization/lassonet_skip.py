"""Original LassoNet skip-prediction ablation on train-standardized inputs.

Only the additive skip prediction is disabled in the off arm. Both arms use a
documented exact radial fallback for zero or underflowed selector norms; ordinary
columns execute the original proximal routine. Selector weights,
hierarchical prox, objective penalty, path, optimizers and readout are retained.
A model-local forward hook avoids altering any installed class or global module.
The recording loop follows lassonet_reference; its read-only helpers are reused.
"""
from __future__ import annotations

from copy import deepcopy
from functools import partial
import hashlib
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

from deep_regularization.runner import configure_runtime
from experiments.deep_regularization import lassonet_reference as reference
from experiments.deep_regularization.lassonet_reference import (
    BENCHMARK_PROFILE, PathBudgetExceeded, _cpu_tree, _load_input, _now,
    _prediction_metrics, _sha256, _write_json, boundary_tie_diagnostics,
    package_provenance, rank_features,
)


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _tensor_hash(value):
    array = value.detach().cpu().contiguous().numpy()
    descriptor = f"{array.dtype}:{array.shape}:".encode()
    return hashlib.sha256(descriptor + array.tobytes()).hexdigest()


def parameter_hashes(state):
    """Include parameter names, shape/dtype, and bytes in a stable pairing record."""
    return {name: _tensor_hash(value) for name, value in sorted(state.items())}


def standardize_input(path):
    """Validate raw U[0,1] splits, fit train moments, transform every split.

    The input archive already owns the explicit validation split; no second
    split occurs here. Float64 moments and std + 1e-8 are fixed, then float32.
    """
    data = _load_input(path)
    train = data["X_train"].astype(np.float64)
    mean = train.mean(axis=0)
    std = train.std(axis=0, ddof=0)
    denominator = std + 1e-8
    transformed_hashes = {}
    for split in ("train", "val", "test"):
        data["X_" + split] = ((data["X_" + split].astype(np.float64) - mean) / denominator).astype(np.float32)
        if not np.isfinite(data["X_" + split]).all():
            raise FloatingPointError(f"Nonfinite standardized {split} input")
        transformed_hashes[split] = _tensor_hash(torch.from_numpy(data["X_" + split]))
    return data, {
        "id": "train_zscore_float64_to_float32_v1", "fit_split": "train",
        "n_fit": len(train), "std_ddof": 0, "epsilon_added_to_std": 1e-8,
        "mean": mean.tolist(), "std": std.tolist(),
        "denominator": denominator.tolist(), "transformed_sha256": transformed_hashes,
        "validation_policy": "explicit input arrays; no further split",
    }


def _zero_skip_prediction(module, inputs, output):
    # Keep a zero gradient tensor on theta: optimizer/prox ownership is unchanged.
    return output * 0.0


def skip_classifier_type(skip_prediction):
    """Build a scoped classifier type; the installed LassoNet classes stay intact."""
    import lassonet

    if type(skip_prediction) is not bool:
        raise ValueError("skip_prediction must be boolean")

    class SkipClassifier(lassonet.LassoNetClassifier):
        def _init_model(self, X, y):
            super()._init_model(X, y)
            from experiments.deep_regularization.lassonet_zero_norm import install_guard
            self.zero_norm_guard = install_guard(self.model)
            if not skip_prediction:
                self.model.skip.register_forward_hook(_zero_skip_prediction)

    return SkipClassifier


def run_lassonet_skip_job(input_path, output_dir, config: dict):
    """Run once; existing outputs and closed failures are never overwritten.

    ``profile`` must equal BENCHMARK_PROFILE. CPU is frozen for this reference:
    the unmodified 0.0.20 CUDA prox uses cumsum, unsupported under strict
    deterministic algorithms by the installed PyTorch 2.5.1 CUDA implementation.
    Status is completed, failed, or budget_exhausted. Incomplete jobs have no
    final support-recovery score and must not be treated as zero recovery.
    """
    import lassonet

    expected = {"seed", "device", "runtime_profile", "max_sparse_points", "profile", "skip_prediction"}
    if set(config) != expected or config["profile"] != BENCHMARK_PROFILE:
        raise ValueError("explicit frozen LassoNet configuration required")
    if type(config["skip_prediction"]) is not bool:
        raise ValueError("skip_prediction must be an explicit boolean")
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
    data, scaler = standardize_input(input_path)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite an existing LassoNet job: {output}")
    with (output / "run.lock").open("x", encoding="utf-8") as stream:
        stream.write(json.dumps({"pid": os.getpid(), "started_at": _now()}))

    started = time.perf_counter()
    result = {
        "method": "lassonet_skip_ablation_zero_norm_guard", "status": "running", "started_at": _now(), "pid": os.getpid(),
        "input_path": str(input_path), "input_sha256": _sha256(input_path),
        "config": deepcopy(config), "package": provenance,
        "adapter_sha256": _sha256(__file__), "helper_sha256": _sha256(reference.__file__),
        "numerical_adapter": "zero_norm_radial_v1; same guard in both arms; ordinary columns retain original prox",
        "preprocessing": scaler,
        "intervention": {"skip_prediction": config["skip_prediction"],
                         "selector_hierarchy_prox_retained": True,
                         "implementation": "model-local skip-module forward hook only when disabled"},
        "readout": "official first-removal-lambda feature_importances_; original-ID tie break",
        "native_model_selection": "earliest minimum validation loss across dense and sparse path points",
        "evaluation_scope": "native predictor; no selected-feature RF refit",
        "path_points": 0, "sparse_points": 0, "total_epochs": 0, "optimizer_steps": 0,
    }
    _write_json(output / "scaler.json", scaler)
    _write_json(output / "resolved_config.json", result)
    model = None
    best = {"val_loss": math.inf, "path_index": None, "state": None}
    ids, support = data["original_feature_ids"], set(data["support"].tolist())
    removals = torch.full((len(ids),), float("inf"))
    current = None
    records = []

    class ObservedClassifier(skip_classifier_type(config["skip_prediction"])):
        def _train(self, X_train, y_train, X_val, y_val, **kwargs):
            # The installed implementation executes every update. On an error,
            # preserve the active tensors and optimizer rather than retrying.
            phase = "dense" if kwargs["lambda_"] == 0 else "sparse"
            self.zero_norm_guard.update(current_phase=phase, current_path_index=result["path_points"],
                                        current_path_lambda=float(kwargs["lambda_"]))
            result["prox_boundary_guard"] = self.zero_norm_guard
            result.setdefault("resolved_optimizers", {})[phase] = {
                "class": type(kwargs["optimizer"]).__name__,
                "defaults": deepcopy(kwargs["optimizer"].defaults),
            }
            _write_json(output / "resolved_config.json", result)
            if phase == "dense":
                numpy_rng = np.random.get_state()
                result["initial_parameter_hashes"] = parameter_hashes(self.model.state_dict())
                result["initial_parameters_sha256"] = _json_hash(result["initial_parameter_hashes"])
                result["initial_torch_rng_sha256"] = _tensor_hash(torch.get_rng_state())
                _write_json(output / "resolved_config.json", result)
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
        if model is not None and model.model is not None:
            result["saved_model_parameter_hashes"] = parameter_hashes(model.model.state_dict())
        _write_json(output / "resolved_config.json", result)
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
