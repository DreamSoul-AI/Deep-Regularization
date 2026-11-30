"""Compact predictive models of saved Top-K recovery, never selector training.

The caller verifies provenance before providing rows. Model selection is development
analysis on the same observed grid, not an unbiased validation estimate. Forecasts
are frozen before the separate, larger-scale selector evaluations.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import product
import math

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

PARAMETERS = ("C", "rho", "lr")
TASKS = ("ring", "xor")
MODEL_IDS = ("constant", "alpha", "alpha_beta", "learned_index", "full3d")
COMPACT_TIE_ORDER = ("alpha", "alpha_beta", "learned_index")
BANDWIDTHS = (.5, 1., 2.)
RIDGES = (.01, .1, 1.)
VERSION = "topk_scaling_kernel_v1"


def index_directions():
    """Primitive integer exponent vectors, with unique sign and unit norm."""
    vectors = []
    for integers in product(range(-2, 3), repeat=3):
        nonzero = [v for v in integers if v]
        if not nonzero or nonzero[0] < 0:
            continue
        if math.gcd(*[abs(v) for v in integers]) != 1:
            continue
        vectors.append(integers)
    return sorted(vectors, key=lambda v: (sum(abs(x) for x in v), v))


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite scalar")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite scalar")
    return value


def _training_table(rows):
    """Aggregate both instances before folds, preventing same-cell leakage."""
    groups = defaultdict(dict)
    for row in rows:
        if row.get("region") != "main":
            if row.get("region") == "upper_C":
                continue
            raise ValueError("Only declared main or excluded upper_C rows are allowed")
        task, instance = row.get("task"), row.get("instance")
        if task not in TASKS or instance not in (1, 2) or row.get("p") != 128:
            raise ValueError("Training rows must be Ring/XOR p128 instances 1 and 2")
        triple = tuple(_positive(row[name], name) for name in PARAMETERS)
        score = row.get("recall_at_2")
        if isinstance(score, bool) or score not in (0, .5, 1):
            raise ValueError("Each saved training outcome must be Recall@2 in {0,.5,1}")
        key = (task, triple)
        if instance in groups[key]:
            raise ValueError("Duplicate task/configuration/instance")
        groups[key][instance] = (float(score), row.get("job_id"))
    tables = {}
    for task in TASKS:
        triples = sorted(triple for t, triple in groups if t == task)
        if len(triples) != 125:
            raise ValueError("Each task requires the full 125-cell main grid")
        levels = [sorted({triple[i] for triple in triples}) for i in range(3)]
        if any(len(level) != 5 for level in levels) or set(triples) != set(product(*levels)):
            raise ValueError("Training configurations must be a complete 5x5x5 grid")
        cells = []
        for index, triple in enumerate(triples):
            instances = groups[task, triple]
            if set(instances) != {1, 2}:
                raise ValueError("Every training cell needs both observed instances")
            cells.append({"cell_id": f"{task}_cell_{index:03d}",
                          **dict(zip(PARAMETERS, triple)),
                          "instance_recalls": [instances[i][0] for i in (1, 2)],
                          "source_job_ids": [instances[i][1] for i in (1, 2)],
                          "mean_recall_at_2": sum(instances[i][0] for i in (1, 2))/2})
        tables[task] = cells
    task_grids = [[tuple(cell[k] for k in PARAMETERS) for cell in tables[t]] for t in TASKS]
    if task_grids[0] != task_grids[1]:
        raise ValueError("Both tasks must share the same hyperparameter grid")
    return tables


def blocked_folds(log_parameters):
    """Fifteen level-held-out folds; no target is used to construct a fold."""
    x = np.asarray(log_parameters, dtype=np.float64)
    if x.shape != (125, 3) or not np.isfinite(x).all():
        raise ValueError("Expected 125 finite three-coordinate training cells")
    folds = []
    for axis, parameter in enumerate(PARAMETERS):
        levels = sorted(set(x[:, axis].tolist()))
        if len(levels) != 5:
            raise ValueError("Expected five levels per axis")
        for level in levels:
            test = np.flatnonzero(x[:, axis] == level)
            train = np.flatnonzero(x[:, axis] != level)
            if len(test) != 25 or len(train) != 100:
                raise ValueError("A blocked fold must have 100 training and 25 test cells")
            folds.append({"fold_id": f"{parameter}_level_{levels.index(level)}",
                          "parameter": parameter, "held_out_log10_level": level,
                          "boundary_level": level in (levels[0], levels[-1]),
                          "train_indices": train.tolist(), "test_indices": test.tolist()})
    return folds


def _kernel(a, b, bandwidth):
    distance2 = np.sum((a[:, None, :] - b[None, :, :])**2, axis=2)
    return np.exp(-.5*distance2/(bandwidth*bandwidth))


def _solve(kernel, targets, ridge):
    centered = targets - np.mean(targets)
    regularized = kernel + ridge*np.eye(len(targets))
    return cho_solve(cho_factor(regularized, lower=True, check_finite=False), centered,
                     check_finite=False)


def _fold_predictions(kernel, targets, fold, ridge):
    """Only training targets determine centering and the fitted dual weights."""
    train, test = np.asarray(fold["train_indices"]), np.asarray(fold["test_indices"])
    weights = _solve(kernel[np.ix_(train, train)], targets[train], ridge)
    raw = np.mean(targets[train]) + kernel[np.ix_(test, train)] @ weights
    return np.clip(raw, 0., 1.)


def _candidate_cv(kernel, targets, folds, ridge):
    errors = []
    for fold in folds:
        prediction = _fold_predictions(kernel, targets, fold, ridge)
        errors.append(float(np.mean(np.abs(prediction-targets[fold["test_indices"]]))))
    return float(np.mean(errors)), errors


def _projection_candidates(model_id, directions):
    if model_id == "alpha":
        return [([[1/math.sqrt(2), -1/math.sqrt(2), 0]], [1, -1, 0])]
    if model_id == "alpha_beta":
        # Unit-normalized physical coordinates, not a learned rotation or whitening.
        return [([[1/math.sqrt(2), -1/math.sqrt(2), 0],
                  [0, 1/math.sqrt(2), 1/math.sqrt(2)]], None)]
    if model_id == "full3d":
        return [(np.eye(3).tolist(), None)]
    if model_id == "learned_index":
        return [([[v/math.sqrt(sum(k*k for k in integers)) for v in integers]], list(integers))
                for integers in directions]
    raise ValueError(f"Unknown nonconstant model: {model_id}")


def fit_models(rows, *, bandwidths=BANDWIDTHS, ridges=RIDGES, directions=None):
    """Fit serializable models; custom search sets exist for software tests only.

    Production preparation records and checks the default search specification.
    Per-task outcomes are two-instance means. Ridge regularization is K+λI,
    centered on each fold's training mean, with predictions clipped to [0,1].
    """
    rows = list(rows)
    tables = _training_table(rows)
    bandwidths = tuple(_positive(x, "bandwidth") for x in bandwidths)
    ridges = tuple(_positive(x, "ridge") for x in ridges)
    directions = list(index_directions() if directions is None else directions)
    if not bandwidths or not ridges or not directions:
        raise ValueError("Search sets cannot be empty")
    if len(set(bandwidths)) != len(bandwidths) or len(set(ridges)) != len(ridges):
        raise ValueError("Duplicate search values")
    for direction in directions:
        if (len(direction) != 3 or any(type(x) is not int for x in direction)
                or direction == [0, 0, 0] or not any(direction)):
            raise ValueError("Index directions must be nonzero integer triples")
    artifact = {
        "schema": VERSION,
        "metric": "mean Recall@2 across the two observed instances of each task/configuration",
        "training_region": "main only; 36 upper_C evaluations are excluded, not fresh validation",
        "training_raw_rows": sum(row["region"] == "main" for row in rows),
        "excluded_upper_C_rows": sum(row["region"] == "upper_C" for row in rows),
        "families": list(MODEL_IDS), "parameter_order": list(PARAMETERS),
        "search_specification": {"bandwidths": list(bandwidths), "ridges": list(ridges),
                                 "learned_integer_directions": [list(v) for v in directions],
                                 "direction_count": len(directions)},
        "cv_policy": "15 whole-level blocked folds per task, held-out C/rho/lr levels; aggregate instances before splitting; equally weight fold MAE",
        "cv_scope": "development selection on previously observed data; neither nested nor independent confirmation",
        "selection_ties": "round MAE to 12 decimal places, then candidate order; compact family order alpha, alpha_beta, learned_index",
        "kernel": "exp(-squared projected Euclidean distance/(2*bandwidth^2)); K+ridge*I; center on training-target mean",
        "extrapolation_policy": "Gaussian models revert toward their training target mean far from projected support; full3d is a transparent local reference, not a structural extrapolation oracle",
        "support_policy": "Distances and bounding boxes are descriptive support diagnostics, not confidence intervals or convex-hull certificates",
        "prediction_range": [0., 1.],
        "tasks": {},
    }
    with threadpool_limits(limits=1):
        for task, cells in tables.items():
            x = np.log10(np.asarray([[cell[k] for k in PARAMETERS] for cell in cells]))
            targets = np.asarray([cell["mean_recall_at_2"] for cell in cells])
            folds = blocked_folds(x)
            target_mean = float(np.mean(targets))
            constant_errors = [float(np.mean(np.abs(np.mean(targets[fold["train_indices"]])
                                                   - targets[fold["test_indices"]]))) for fold in folds]
            models = {"constant": {"projection": [], "integer_exponents": None,
                                   "bandwidth": None, "ridge": None, "target_mean": target_mean,
                                   "dual_weights": [], "cv_mae": float(np.mean(constant_errors)),
                                   "cv_fold_mae": constant_errors, "candidate_count": 1}}
            for family in MODEL_IDS[1:]:
                best, candidate_summaries, order = None, [], 0
                for projection, integers in _projection_candidates(family, directions):
                    z = x @ np.asarray(projection).T
                    for bandwidth in bandwidths:
                        kernel = _kernel(z, z, bandwidth)
                        for ridge in ridges:
                            cv_mae, errors = _candidate_cv(kernel, targets, folds, ridge)
                            candidate = {"candidate_order": order, "projection": projection,
                                         "integer_exponents": integers, "bandwidth": bandwidth,
                                         "ridge": ridge, "cv_mae": cv_mae, "cv_fold_mae": errors}
                            candidate_summaries.append({k: v for k, v in candidate.items() if k != "projection"})
                            key = (round(cv_mae, 12), order)
                            if best is None or key < best[0]:
                                best = (key, candidate, kernel)
                            order += 1
                _, chosen, kernel = best
                models[family] = {k: v for k, v in chosen.items() if k != "candidate_order"}
                models[family].update(target_mean=target_mean,
                                      dual_weights=_solve(kernel, targets, chosen["ridge"]).tolist(),
                                      candidate_count=order, candidate_cv=candidate_summaries)
            nominated = min(COMPACT_TIE_ORDER, key=lambda family:
                            (round(models[family]["cv_mae"], 12), COMPACT_TIE_ORDER.index(family)))
            artifact["tasks"][task] = {
                "training_cells": cells, "training_log10_parameters": x.tolist(),
                "training_mean_recall_at_2": targets.tolist(), "cv_folds": folds,
                "models": models, "nominated_compact": nominated,
                "nomination_cv_mae": models[nominated]["cv_mae"],
            }
    return artifact


def _bounds_distance(query, training):
    below = np.maximum(np.min(training, axis=0)-query, 0.)
    above = np.maximum(query-np.max(training, axis=0), 0.)
    return float(np.linalg.norm(below+above))


def predict_models(artifact, configs):
    """Forecast all five frozen models without fitting or touching outcomes.

    Each config needs config_id and positive finite C/rho/lr. A task field is
    optional; omitting it forecasts both tasks. Returned rows are flat, one per
    config/task/model, convenient for immutable predictions.json and reporting.
    """
    if artifact.get("schema") != VERSION or tuple(artifact.get("families", ())) != MODEL_IDS:
        raise ValueError("Unknown model artifact schema or family set")
    outputs, seen = [], set()
    with threadpool_limits(limits=1):
        for config in configs:
            config_id = config.get("config_id")
            if not isinstance(config_id, str) or not config_id:
                raise ValueError("Each forecast requires a nonempty config_id")
            values = [_positive(config[name], name) for name in PARAMETERS]
            xquery = np.log10(values)
            tasks = (config["task"],) if "task" in config else TASKS
            for task in tasks:
                if task not in TASKS or (task, config_id) in seen:
                    raise ValueError("Unexpected task or duplicate config/task identity")
                seen.add((task, config_id))
                task_fit = artifact["tasks"][task]
                x = np.asarray(task_fit["training_log10_parameters"], dtype=np.float64)
                raw_distance = _bounds_distance(xquery, x)
                for family in MODEL_IDS:
                    fitted = task_fit["models"][family]
                    if family == "constant":
                        raw_prediction = fitted["target_mean"]
                        projected_distance = nearest_distance = None
                        projected_inside = None
                    else:
                        projection = np.asarray(fitted["projection"], dtype=np.float64)
                        z, zquery = x @ projection.T, xquery @ projection.T
                        weights = np.asarray(fitted["dual_weights"], dtype=np.float64)
                        if len(weights) != len(x) or not np.isfinite(weights).all():
                            raise ValueError("Malformed frozen dual weights")
                        raw_prediction = float(fitted["target_mean"] +
                                               _kernel(zquery[None, :], z, fitted["bandwidth"])[0] @ weights)
                        projected_distance = _bounds_distance(zquery, z)
                        nearest_distance = float(np.min(np.linalg.norm(z-zquery, axis=1)))
                        projected_inside = projected_distance <= 1e-12
                    if not math.isfinite(raw_prediction):
                        raise ValueError("Nonfinite frozen model prediction")
                    outputs.append({"config_id": config_id, "task": task, "model_id": family,
                                    **dict(zip(PARAMETERS, values)),
                                    "predicted_recall_at_2": float(np.clip(raw_prediction, 0., 1.)),
                                    "unclipped_prediction": float(raw_prediction),
                                    "support": {"raw_log_bbox_distance": raw_distance,
                                                "raw_within_bbox": raw_distance <= 1e-12,
                                                "projected_bbox_distance": projected_distance,
                                                "projected_within_bbox": projected_inside,
                                                "nearest_projected_distance": nearest_distance}})
    return outputs
