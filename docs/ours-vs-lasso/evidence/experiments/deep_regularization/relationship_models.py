"""Small, auditable response models for post-outcome Top-K exploration.

All 600 saved rows are development evidence. This module fits response models,
never neural selectors. Main-grid nested assessment and all-data development
fits remain separate. The caller authenticates every input row.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import product
import math

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

from experiments.deep_regularization import predictive_model as core

VERSION = "post_outcome_relationship_models_v1"
TASKS = core.TASKS
PARAMETERS = core.PARAMETERS
MODEL_IDS = ("product", "product_lr", "full3d", "quadratic_additive", "quadratic_full")
BANDWIDTHS = (.5, 1., 2.)
KERNEL_RIDGES = (.01, .1, 1.)
POLYNOMIAL_RIDGES = (.01, .1, 1., 10., 100.)
PROJECTIONS = {"product": [[1/math.sqrt(2), 1/math.sqrt(2), 0.]],
               "product_lr": [[1/math.sqrt(2), 1/math.sqrt(2), 0.], [0., 0., 1.]],
               "full3d": np.eye(3).tolist()}
FEATURE_NAMES = ["log10_C", "log10_rho", "log10_lr", "log10_C_squared",
                 "log10_rho_squared", "log10_lr_squared", "log10_C_times_log10_rho",
                 "log10_C_times_log10_lr", "log10_rho_times_log10_lr"]


def candidate_specifications(family):
    """Finite grids; None denotes an infinite bandwidth (ignored coordinate)."""
    if family == "product":
        bands = [(v,) for v in BANDWIDTHS]
    elif family == "product_lr":
        bands = list(product(BANDWIDTHS, (None, *BANDWIDTHS)))
    elif family == "full3d":
        bands = list(product(BANDWIDTHS, repeat=3))
    elif family in ("quadratic_additive", "quadratic_full"):
        return [{"kind": "polynomial", "ridge": ridge,
                 "feature_count": 6 if family == "quadratic_additive" else 9}
                for ridge in POLYNOMIAL_RIDGES]
    else:
        raise ValueError("Unknown response-model family")
    return [{"kind": "kernel", "bandwidths": list(band), "ridge": ridge,
             "projection": PROJECTIONS[family]} for band in bands for ridge in KERNEL_RIDGES]


def _tables(rows):
    if len(rows) != 600:
        raise ValueError("Expected exactly 600 authenticated saved development rows")
    main = core._training_table([r for r in rows if r.get("region") == "main"])
    groups, identities = defaultdict(dict), set()
    for row in rows:
        if row.get("region") not in ("main", "upper_C", "scaling"):
            raise ValueError("Expected explicit main/upper_C/scaling region")
        task, instance = row.get("task"), row.get("instance")
        if task not in TASKS or type(instance) is not int or instance not in (1, 2) or row.get("p") != 128:
            raise ValueError("Expected paired Ring/XOR p128 instances 1 and 2")
        triple = tuple(core._positive(row[k], k) for k in PARAMETERS)
        score = row.get("recall_at_2")
        if isinstance(score, bool) or score not in (0., .5, 1.):
            raise ValueError("Expected saved Recall@2 in {0,.5,1}")
        job_id = row.get("job_id")
        if not isinstance(job_id, str) or not job_id or job_id in identities:
            raise ValueError("Missing or duplicate source job identity")
        identities.add(job_id)
        key = (task, triple)
        if instance in groups[key]:
            raise ValueError("Duplicate task/configuration/instance")
        groups[key][instance] = row
    output = {}
    for task in TASKS:
        cells = []
        for _, triple in sorted(k for k in groups if k[0] == task):
            pair = groups[task, triple]
            if set(pair) != {1, 2} or pair[1]["region"] != pair[2]["region"]:
                raise ValueError("Each configuration needs two instances from one region")
            cells.append({"cell_id": f"{task}_all_{len(cells):03d}", "region": pair[1]["region"],
                          **dict(zip(PARAMETERS, triple)),
                          "instance_recalls": [float(pair[i]["recall_at_2"]) for i in (1, 2)],
                          "source_job_ids": [pair[i]["job_id"] for i in (1, 2)],
                          "mean_recall_at_2": sum(pair[i]["recall_at_2"] for i in (1, 2))/2})
        if Counter(c["region"] for c in cells) != {"main": 125, "upper_C": 9, "scaling": 16}:
            raise ValueError("Expected 125 main, 9 upper_C and 16 scaling cells per task")
        output[task] = {"main": [dict(cell, region="main") for cell in main[task]],
                        "all_development": cells}
    if [tuple(c[k] for k in PARAMETERS) for c in output[TASKS[0]]["all_development"]] != [
            tuple(c[k] for k in PARAMETERS) for c in output[TASKS[1]]["all_development"]]:
        raise ValueError("Tasks must share the same saved parameter configurations")
    return output


def level_folds(log_parameters):
    """Hold out every observed level on each axis, retaining whole paired cells.

    Rounded coordinates identify numerically equal log levels, but model inputs
    are unrounded. This also supports the irregular 150-cell development set.
    Every cell is held out three times and errors are pooled by cell count.
    """
    x = np.asarray(log_parameters, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Expected finite three-coordinate cells")
    grouped = np.round(x, 12)
    folds = []
    for axis, parameter in enumerate(PARAMETERS):
        levels = sorted(set(grouped[:, axis].tolist()))
        if len(levels) < 2:
            raise ValueError("Every axis needs at least two observed levels")
        for index, level in enumerate(levels):
            folds.append({"fold_id": f"{parameter}_level_{index}", "parameter": parameter,
                          "held_out_log10_level": level,
                          "train_indices": np.flatnonzero(grouped[:, axis] != level).tolist(),
                          "test_indices": np.flatnonzero(grouped[:, axis] == level).tolist()})
    return folds


def _kernel(x, candidate):
    z = x @ np.asarray(candidate["projection"]).T
    distance2 = np.zeros((len(z), len(z)))
    for axis, bandwidth in enumerate(candidate["bandwidths"]):
        if bandwidth is not None:
            distance2 += ((z[:, None, axis]-z[None, :, axis])/bandwidth)**2
    return np.exp(-.5*distance2)


def _features(x, count):
    base = np.column_stack((x, x*x))
    if count == 6:
        return base
    if count == 9:
        return np.column_stack((base, x[:, 0]*x[:, 1], x[:, 0]*x[:, 2], x[:, 1]*x[:, 2]))
    raise ValueError("Polynomial requires six or nine terms")


def _fit_polynomial(features, targets, ridge):
    feature_mean = np.mean(features, axis=0)
    target_mean = float(np.mean(targets))
    centered = features-feature_mean
    matrix = centered.T @ centered + ridge*np.eye(features.shape[1])
    coefficients = cho_solve(cho_factor(matrix, lower=True, check_finite=False),
                             centered.T @ (targets-target_mean), check_finite=False)
    return {"feature_mean": feature_mean.tolist(), "target_mean": target_mean,
            "coefficients": coefficients.tolist(),
            "intercept": float(target_mean-feature_mean @ coefficients)}


def _fit_family(x, targets, family, folds):
    candidates, best, kernel_cache = [], None, {}
    test_counts = [len(f["test_indices"]) for f in folds]
    for order, candidate in enumerate(candidate_specifications(family)):
        errors, oof = [], []
        if candidate["kind"] == "kernel":
            cache_key = tuple(candidate["bandwidths"])
            if cache_key not in kernel_cache:
                kernel_cache[cache_key] = _kernel(x, candidate)
            kernel = kernel_cache[cache_key]
        else:
            features = _features(x, candidate["feature_count"])
        for fold in folds:
            train, test = np.asarray(fold["train_indices"]), np.asarray(fold["test_indices"])
            if candidate["kind"] == "kernel":
                prediction = core._fold_predictions(kernel, targets, fold, candidate["ridge"])
            else:
                fitted = _fit_polynomial(features[train], targets[train], candidate["ridge"])
                prediction = np.clip(fitted["intercept"]+features[test] @ fitted["coefficients"], 0., 1.)
            errors.append(float(np.mean(np.abs(prediction-targets[test]))))
            oof.append({"fold_id": fold["fold_id"], "test_indices": test.tolist(),
                        "predictions": prediction.tolist()})
        score = float(np.average(errors, weights=test_counts))
        summary = {"candidate_order": order, **candidate, "cv_mae": score, "cv_fold_mae": errors}
        candidates.append(summary)
        key = (round(score, 12), order)
        if best is None or key < best[0]:
            best = (key, summary, oof)
    _, selected, oof = best
    specification = {k: v for k, v in selected.items() if k not in ("cv_mae", "cv_fold_mae", "candidate_order")}
    if specification["kind"] == "kernel":
        kernel = kernel_cache[tuple(specification["bandwidths"])]
        fitted = {**specification, "target_mean": float(np.mean(targets)),
                  "dual_weights": core._solve(kernel, targets, specification["ridge"]).tolist()}
    else:
        fitted = {**specification, **_fit_polynomial(_features(x, specification["feature_count"]),
                                                    targets, specification["ridge"]),
                  "feature_names": FEATURE_NAMES[:specification["feature_count"]]}
    return {"fitted": fitted, "cv_mae": selected["cv_mae"],
            "cv_fold_mae": selected["cv_fold_mae"], "cv_oof": oof,
            "candidate_count": len(candidates), "candidate_cv": candidates,
            "cv_fold_test_counts": test_counts,
            "cv_aggregation": "held-out-cell-count-weighted MAE; each paired cell contributes three times"}


def _predict_fitted(fitted, x_train, x_query):
    if fitted["kind"] == "kernel":
        projection = np.asarray(fitted["projection"])
        z, q = x_train @ projection.T, x_query @ projection.T
        distance2 = np.zeros((len(q), len(z)))
        for axis, bandwidth in enumerate(fitted["bandwidths"]):
            if bandwidth is not None:
                distance2 += ((q[:, None, axis]-z[None, :, axis])/bandwidth)**2
        weights = np.asarray(fitted["dual_weights"])
        if weights.shape != (len(x_train),) or not np.isfinite(weights).all():
            raise ValueError("Malformed fitted kernel weights")
        raw = fitted["target_mean"]+np.exp(-.5*distance2) @ weights
    else:
        features = _features(x_query, fitted["feature_count"])
        raw = fitted["intercept"] + features @ fitted["coefficients"]
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite fitted model prediction")
    return raw, np.clip(raw, 0., 1.)


def _nested_family(x, targets, family, outer_folds):
    results = []
    for outer in outer_folds:
        train, test = np.asarray(outer["train_indices"]), np.asarray(outer["test_indices"])
        inner = level_folds(x[train])
        model = _fit_family(x[train], targets[train], family, inner)
        _, predictions = _predict_fitted(model["fitted"], x[train], x[test])
        results.append({"fold_id": outer["fold_id"], "train_indices": train.tolist(),
                        "test_indices": test.tolist(), "predictions": predictions.tolist(),
                        "mae": float(np.mean(np.abs(predictions-targets[test]))),
                        "inner_folds": inner, "inner_index_space": "local into train_indices",
                        "fitted": model})
    errors = [r["mae"] for r in results]
    return {"mae": float(np.average(errors, weights=[len(r["test_indices"]) for r in results])),
            "fold_mae": errors, "folds": results,
            "scope": "retrospective nested smoothing assessment; model families chosen after observing prior outcomes"}


def fit_relationships(rows, *, nested=True):
    """Fit separate main and all-development scopes; never pool their scores."""
    rows = list(rows)
    tables = _tables(rows)
    if not isinstance(nested, bool):
        raise ValueError("nested must be boolean")
    artifact = {"schema": VERSION, "families": list(MODEL_IDS), "parameter_order": list(PARAMETERS),
                "metric": "paired mean Recall@2; two already observed instances per task/configuration",
                "evidence_scope": "all 600 saved outcomes have already been seen; all analyses are post-outcome development, not blind or fresh-data validation",
                "training_scopes": {"main": "500 rows / 125 paired cells per task; nested CV and retrospective extra-cohort scoring",
                                    "all_development": "600 rows / 150 paired cells per task; development selection for future frozen predictions"},
                "search_specification": {family: candidate_specifications(family) for family in MODEL_IDS},
                "candidate_counts": {family: len(candidate_specifications(family)) for family in MODEL_IDS},
                "selection_policy": "count-weighted whole-level CV MAE; ties rounded to 12 decimals then candidate order; family ties follow families order",
                "cv_scope": "selected-model OOF scores are development scores; nested main CV assesses smoothing only and cannot undo historical family selection",
                "nested": nested, "nested_scope": "main only; 15 outer planes, 14 inner planes; every cell is tested three times; no instance split",
                "bandwidth_convention": "decadic coordinate units; null is infinite bandwidth, exactly ignores that coordinate; product_lr can recover product-only",
                "polynomial_convention": "unscaled raw log10 features; nine or six terms, centered using training features only; unpenalized intercept, ridge on coefficients, clipped [0,1]",
                "limitations": ["Unequal candidate counts: nested tuning reduces but does not erase model-selection optimism",
                                "Only two observed datasets per task; repeated configuration rows are not independent datasets",
                                "Kernels revert toward training mean beyond support; polynomials can extrapolate aggressively and are clipped",
                                "Support distances are descriptive, not confidence intervals; a fitted response is not an actual law"],
                "tasks": {}}
    with threadpool_limits(limits=1):
        for task, scopes in tables.items():
            artifact["tasks"][task] = {}
            for scope, cells in scopes.items():
                x = np.log10([[cell[name] for name in PARAMETERS] for cell in cells])
                targets = np.asarray([cell["mean_recall_at_2"] for cell in cells])
                folds = level_folds(x)
                models = {}
                for family in MODEL_IDS:
                    model = _fit_family(x, targets, family, folds)
                    if nested and scope == "main":
                        model["nested_cv"] = _nested_family(x, targets, family, folds)
                    models[family] = model
                nominated = min(MODEL_IDS, key=lambda family: (round(models[family]["cv_mae"], 12), MODEL_IDS.index(family)))
                artifact["tasks"][task][scope] = {"training_cells": cells,
                                                  "training_log10_parameters": x.tolist(),
                                                  "training_mean_recall_at_2": targets.tolist(),
                                                  "cv_folds": folds, "models": models,
                                                  "nominated_model": nominated}
    return artifact


def predict_relationships(artifact, configs, *, training_scope="all_development"):
    """Predict with stored numeric parameters only; no estimator pickle/refit."""
    if artifact.get("schema") != VERSION or tuple(artifact.get("families", ())) != MODEL_IDS:
        raise ValueError("Unknown relationship model artifact")
    if training_scope not in ("main", "all_development"):
        raise ValueError("Unknown training scope")
    outputs, seen = [], set()
    with threadpool_limits(limits=1):
        for config in configs:
            config_id = config.get("config_id")
            if not isinstance(config_id, str) or not config_id:
                raise ValueError("Each prediction requires a nonempty config_id")
            values = [core._positive(config[name], name) for name in PARAMETERS]
            xquery = np.log10(values)
            for task in ((config["task"],) if "task" in config else TASKS):
                if task not in TASKS or (task, config_id) in seen:
                    raise ValueError("Unexpected task or duplicate config/task identity")
                seen.add((task, config_id))
                task_fit = artifact["tasks"][task][training_scope]
                x = np.asarray(task_fit["training_log10_parameters"])
                raw_distance = core._bounds_distance(xquery, x)
                for family in MODEL_IDS:
                    fitted = task_fit["models"][family]["fitted"]
                    raw, clipped = _predict_fitted(fitted, x, xquery[None, :])
                    if fitted["kind"] == "kernel":
                        axes = [i for i, value in enumerate(fitted["bandwidths"]) if value is not None]
                        projection = np.asarray(fitted["projection"])[axes]
                        z, q = x @ projection.T, xquery @ projection.T
                    else:
                        z, q = x, xquery
                    projected_distance = core._bounds_distance(q, z)
                    outputs.append({"config_id": config_id, "task": task, "model_id": family,
                                    "training_scope": training_scope, **dict(zip(PARAMETERS, values)),
                                    "predicted_recall_at_2": float(clipped[0]), "unclipped_prediction": float(raw[0]),
                                    "support": {"raw_log_bbox_distance": raw_distance,
                                                "raw_within_bbox": raw_distance <= 1e-12,
                                                "projected_bbox_distance": projected_distance,
                                                "projected_within_bbox": projected_distance <= 1e-12,
                                                "nearest_projected_distance": float(np.min(np.linalg.norm(z-q, axis=1))),
                                                "projection_basis": "active finite-bandwidth coordinates for kernels; raw log coordinates for polynomials"}})
    return outputs
