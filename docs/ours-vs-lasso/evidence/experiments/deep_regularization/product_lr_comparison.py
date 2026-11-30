"""Retrospective product versus product-plus-learning-rate response models.

This fits small response models to saved Recall@2 outcomes. It never trains a
feature selector. The caller authenticates saved evidence and records this new
analysis separately from the original frozen prospective study.
"""
from __future__ import annotations

from itertools import product
import math

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.deep_regularization import predictive_model as core

PARAMETERS = core.PARAMETERS
TASKS = core.TASKS
MODEL_IDS = ("product", "product_lr")
BANDWIDTHS = (.5, 1., 2.)
RIDGES = (.01, .1, 1.)
VERSION = "retrospective_product_lr_v1"
PROJECTIONS = {
    "product": [[1/math.sqrt(2), 1/math.sqrt(2), 0.]],
    "product_lr": [[1/math.sqrt(2), 1/math.sqrt(2), 0.], [0., 0., 1.]],
}


def subset_level_folds(log_parameters):
    """Whole-level folds within one 100-cell outer training grid.

    Indices are local to the outer training set. Its held-out axis has four
    remaining levels, while the other two axes have five. No target is read.
    """
    x = np.asarray(log_parameters, dtype=np.float64)
    if x.shape != (100, 3) or not np.isfinite(x).all():
        raise ValueError("Inner folds require 100 finite three-coordinate cells")
    levels = [sorted(set(x[:, axis].tolist())) for axis in range(3)]
    if (sorted(map(len, levels)) != [4, 5, 5]
            or set(map(tuple, x)) != set(product(*levels))):
        raise ValueError("Inner training cells must form the complete 4x5x5 grid")
    folds = []
    for axis, parameter in enumerate(PARAMETERS):
        for level_index, level in enumerate(levels[axis]):
            folds.append({"fold_id": f"{parameter}_level_{level_index}",
                          "parameter": parameter, "held_out_log10_level": level,
                          "boundary_level": level in (levels[axis][0], levels[axis][-1]),
                          "train_indices": np.flatnonzero(x[:, axis] != level).tolist(),
                          "test_indices": np.flatnonzero(x[:, axis] == level).tolist()})
    return folds


def _fit_representation(x, targets, projection, folds, bandwidths, ridges,
                        *, weight_folds_by_count=False):
    """Search one fixed representation using only the supplied training data."""
    z = x @ np.asarray(projection).T
    best, candidates = None, []
    test_counts = [len(fold["test_indices"]) for fold in folds]
    for bandwidth in bandwidths:
        kernel = core._kernel(z, z, bandwidth)
        for ridge in ridges:
            cv_mae, errors = core._candidate_cv(kernel, targets, folds, ridge)
            if weight_folds_by_count:
                # Inner planes contain either 20 or 25 cells. Each cell is
                # tested three times, so count weighting gives equal cell weight.
                cv_mae = float(np.average(errors, weights=test_counts))
            candidate = {"candidate_order": len(candidates), "bandwidth": bandwidth,
                         "ridge": ridge, "cv_mae": cv_mae, "cv_fold_mae": errors}
            candidates.append(candidate)
            key = (round(cv_mae, 12), candidate["candidate_order"])
            if best is None or key < best[0]:
                best = (key, candidate, kernel)
    _, selected, kernel = best
    oof = [{"fold_id": fold["fold_id"], "test_indices": fold["test_indices"],
            "predictions": core._fold_predictions(kernel, targets, fold, selected["ridge"]).tolist()}
           for fold in folds]
    return {"projection": projection, **selected,
            "target_mean": float(np.mean(targets)),
            "dual_weights": core._solve(kernel, targets, selected["ridge"]).tolist(),
            "candidate_count": len(candidates), "candidate_cv": candidates,
            "cv_oof": oof, "cv_fold_test_counts": test_counts,
            "cv_aggregation": ("held-out-cell-count-weighted fold MAE"
                               if weight_folds_by_count else "equal fold MAE")}


def _predict_fit(fitted, x_train, x_query):
    projection = np.asarray(fitted["projection"], dtype=np.float64)
    z, zquery = x_train @ projection.T, x_query @ projection.T
    weights = np.asarray(fitted["dual_weights"], dtype=np.float64)
    if weights.shape != (len(x_train),) or not np.isfinite(weights).all():
        raise ValueError("Malformed frozen dual weights")
    raw = fitted["target_mean"] + core._kernel(zquery, z, fitted["bandwidth"]) @ weights
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite frozen model prediction")
    return raw, np.clip(raw, 0., 1.)


def _fit_outer_fold(x_train, y_train, x_test, projection, bandwidths, ridges):
    """Tune and fit without accepting any outer-held-out target argument."""
    inner_folds = subset_level_folds(x_train)
    fitted = _fit_representation(x_train, y_train, projection, inner_folds, bandwidths, ridges,
                                 weight_folds_by_count=True)
    _, predicted = _predict_fit(fitted, x_train, x_test)
    return fitted, inner_folds, predicted


def _nested_evaluation(x, targets, projection, outer_folds, bandwidths, ridges):
    results = []
    for fold in outer_folds:
        train, test = np.asarray(fold["train_indices"]), np.asarray(fold["test_indices"])
        fitted, inner_folds, prediction = _fit_outer_fold(
            x[train], targets[train], x[test], projection, bandwidths, ridges)
        # Outer targets enter only this assessment, after fitting and tuning.
        error = float(np.mean(np.abs(prediction-targets[test])))
        results.append({"fold_id": fold["fold_id"], "train_indices": train.tolist(),
                        "test_indices": test.tolist(), "predictions": prediction.tolist(),
                        "mae": error, "inner_folds": inner_folds,
                        "inner_index_space": "local indices into this outer fold's train_indices",
                        "fitted": fitted})
    errors = [result["mae"] for result in results]
    return {"mae": float(np.mean(errors)), "fold_mae": errors, "folds": results,
            "scope": "retrospective nested whole-level assessment; representations chosen after seeing outcomes; not independent or blind validation"}


def fit_comparison(rows, *, bandwidths=BANDWIDTHS, ridges=RIDGES, nested=True):
    """Compare two fixed representations on main-grid two-instance means.

    Default nested evaluation tunes nine candidates independently inside each
    outer training set. Custom search sets and nested=False support software
    checks; production reports must record the supplied specification.
    """
    rows = list(rows)
    tables = core._training_table(rows)
    bandwidths = tuple(core._positive(value, "bandwidth") for value in bandwidths)
    ridges = tuple(core._positive(value, "ridge") for value in ridges)
    if not bandwidths or not ridges:
        raise ValueError("Search sets cannot be empty")
    if len(set(bandwidths)) != len(bandwidths) or len(set(ridges)) != len(ridges):
        raise ValueError("Duplicate search values")
    if not isinstance(nested, bool):
        raise ValueError("nested must be a boolean")
    artifact = {
        "schema": VERSION, "families": list(MODEL_IDS), "parameter_order": list(PARAMETERS),
        "metric": "mean Recall@2 across the two previously observed instances per task/configuration",
        "analysis_scope": "retrospective matched representation ablation after all outcomes were seen; no prospective validation claim",
        "training_region": "main only; upper_C rows excluded from fitting and tuning",
        "training_raw_rows": sum(row["region"] == "main" for row in rows),
        "excluded_upper_C_rows": sum(row["region"] == "upper_C" for row in rows),
        "search_specification": {"bandwidths": list(bandwidths), "ridges": list(ridges),
                                 "projections": PROJECTIONS, "nested": nested},
        "selection_ties": "round MAE to 12 decimal places, then bandwidth-major/ridge-minor candidate order",
        "kernel": "same centered Gaussian KRR as predictive_model; K+ridge*I; clip predictions to [0,1]",
        "cv_policy": "15 whole-level blocked folds; aggregate two instances before splitting; equal fold MAE",
        "cv_oof_scope": "selected-model development predictions; hyperparameters selected using these same folds, not unbiased evaluation",
        "nested_policy": "15 outer held-out planes; 14 inner whole-level folds on each 100-cell 4x5x5 outer training grid only; inner fold MAEs weighted by held-out cell count (300 errors, each cell tested three times); outer 25-cell fold MAEs equally weighted",
        "extrapolation_policy": "Gaussian response models revert to training-target mean far from projected support",
        "support_policy": "bounding boxes and distances describe support, not predictive uncertainty",
        "tasks": {},
    }
    with threadpool_limits(limits=1):
        for task, cells in tables.items():
            x = np.log10(np.asarray([[cell[name] for name in PARAMETERS] for cell in cells]))
            targets = np.asarray([cell["mean_recall_at_2"] for cell in cells])
            folds = core.blocked_folds(x)
            models = {}
            for family in MODEL_IDS:
                projection = PROJECTIONS[family]
                fitted = _fit_representation(x, targets, projection, folds, bandwidths, ridges)
                if nested:
                    fitted["nested_cv"] = _nested_evaluation(x, targets, projection, folds, bandwidths, ridges)
                models[family] = fitted
            artifact["tasks"][task] = {"training_cells": cells,
                                      "training_log10_parameters": x.tolist(),
                                      "training_mean_recall_at_2": targets.tolist(),
                                      "cv_folds": folds, "models": models}
    return artifact


def predict_comparison(artifact, configs):
    """Evaluate saved response models without fitting; all use is retrospective."""
    if artifact.get("schema") != VERSION or tuple(artifact.get("families", ())) != MODEL_IDS:
        raise ValueError("Unknown comparison artifact schema or family set")
    outputs, seen = [], set()
    with threadpool_limits(limits=1):
        for config in configs:
            config_id = config.get("config_id")
            if not isinstance(config_id, str) or not config_id:
                raise ValueError("Each prediction requires a nonempty config_id")
            values = [core._positive(config[name], name) for name in PARAMETERS]
            xquery = np.log10(values)
            tasks = (config["task"],) if "task" in config else TASKS
            for task in tasks:
                if task not in TASKS or (task, config_id) in seen:
                    raise ValueError("Unexpected task or duplicate config/task identity")
                seen.add((task, config_id))
                task_fit = artifact["tasks"][task]
                x = np.asarray(task_fit["training_log10_parameters"], dtype=np.float64)
                if x.shape != (125, 3) or not np.isfinite(x).all():
                    raise ValueError("Malformed frozen training coordinates")
                raw_distance = core._bounds_distance(xquery, x)
                for family in MODEL_IDS:
                    fitted = task_fit["models"][family]
                    raw, prediction = _predict_fit(fitted, x, xquery[None, :])
                    projection = np.asarray(fitted["projection"])
                    z, zquery = x @ projection.T, xquery @ projection.T
                    projected_distance = core._bounds_distance(zquery, z)
                    nearest_distance = float(np.min(np.linalg.norm(z-zquery, axis=1)))
                    outputs.append({"config_id": config_id, "task": task, "model_id": family,
                                    **dict(zip(PARAMETERS, values)),
                                    "predicted_recall_at_2": float(prediction[0]),
                                    "unclipped_prediction": float(raw[0]),
                                    "support": {"raw_log_bbox_distance": raw_distance,
                                                "raw_within_bbox": raw_distance <= 1e-12,
                                                "projected_bbox_distance": projected_distance,
                                                "projected_within_bbox": projected_distance <= 1e-12,
                                                "nearest_projected_distance": nearest_distance}})
    return outputs
