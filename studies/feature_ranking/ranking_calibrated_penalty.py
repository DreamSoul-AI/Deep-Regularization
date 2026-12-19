"""Calibrate a C grid on one development fold and run the original ranking fit."""

import argparse
from dataclasses import asdict, replace
import hashlib
from itertools import islice
import json
from pathlib import Path
from time import perf_counter

import torch
import numpy as np

from src.deep_regularization.feature_selection import SOFT_PENALTY_BOUNDS, fit_ranking

from .ranking_fixed_threshold import save_readout
from .ranking_seed_sweep import CONFIG, MODEL_SEED, SEEDS, TASKS, digest, generate_cases
from .summarize_ranking_penalty_sweep import readout
from .train_ranking_penalty_sweep import DIMENSION, write_json


GATE_SCORE = "column_norm_gate"


def calibrated_grid(prox_inputs):
    scale = prox_inputs["scale"].numpy().astype(np.float64)
    scaled_center = np.abs(prox_inputs["v"].numpy().astype(np.float64)) * prox_inputs["rho"]
    if not np.isfinite(scaled_center).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Calibration requires finite proximal inputs and positive threshold scales")
    lower, upper = SOFT_PENALTY_BOUNDS
    below_floor = scaled_center <= lower
    above_cap = scaled_center > upper
    eligible = ~(below_floor | above_cap)
    critical = scale[eligible] * scaled_center[eligible]

    quantiles = np.quantile(critical, (0.1, 0.9)) if critical.size >= 5 else None
    source = "critical_values"
    if quantiles is None or quantiles[0] == quantiles[1] or 2 * above_cap.sum() > scale.size:
        quantiles = np.quantile(upper * scale, (0.1, 0.9))
        source = "threshold_cap"
    return dict(
        range_source=source,
        below_floor=int(below_floor.sum()),
        above_cap=int(above_cap.sum()),
        finite_positive_critical_values=int(critical.size),
        quantiles=quantiles.tolist(),
        grid=np.geomspace(0.5 * quantiles[0], 2 * quantiles[1], 5).tolist(),
    )


def summarize_score(values, support):
    scores = np.asarray(values)
    if scores.shape != (DIMENSION,) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per original feature")
    return dict(**readout(scores, support), scores=scores.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--fold", type=int, choices=range(6), required=True)
    parser.add_argument("--output", type=Path, required=True, help="Output directory for this fold")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    case = next(islice(generate_cases(args.seed, args.task, DIMENSION), args.fold, None))
    train = case["train"]
    x = torch.from_numpy(case["x"][train][:, case["permutation"]])
    y = torch.from_numpy(case["y"][train])
    support = case["support"]
    root = Path(__file__).resolve().parents[2]
    sources = (
        "studies/feature_ranking/ranking_calibrated_penalty.py",
        "studies/feature_ranking/ranking_seed_sweep.py",
        "studies/feature_ranking/ranking_fixed_threshold.py",
        "studies/feature_ranking/summarize_ranking_penalty_sweep.py",
        "src/deep_regularization/feature_selection.py",
        "src/deep_regularization/feature_selection_data.py",
        "src/deep_regularization/feature_scores.py",
    )
    identity = dict(
        seed=args.seed, task=args.task, fold=args.fold, dimension=DIMENSION, model_seed=MODEL_SEED,
        config=asdict(CONFIG), data_sha256=digest(case), support=support.tolist(),
        torch=torch.__version__, numpy=np.__version__, device="cpu",
        source_sha256={name: hashlib.sha256((root / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                       for name in sources},
    )
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != identity:
            raise ValueError("Resume requires identical data, configuration and sources")
    else:
        write_json(manifest, identity)

    calibration_path = args.output / "calibration.json"
    if calibration_path.exists():
        calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    else:
        started = perf_counter()
        dense, inputs = fit_ranking(x, y, mode="column_norm", seed=MODEL_SEED, config=CONFIG, calibration_only=True)
        calibration = dict(
            **calibrated_grid(inputs), rho=inputs["rho"], v=inputs["v"].tolist(), scale=inputs["scale"].tolist(),
            dense=summarize_score(dense["ranking"].numpy(), support), seconds=perf_counter() - started,
        )
        write_json(calibration_path, calibration)
    print(args.task, args.seed, args.fold, calibration["range_source"], calibration["grid"], flush=True)

    for index, penalty in enumerate(sorted(set([CONFIG.penalty, *calibration["grid"]]))):
        path = args.output / f"point-{index:02d}.json"
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8"))["penalty"] != penalty:
                raise ValueError(f"Unexpected C for {path}")
            continue
        started = perf_counter()
        config = replace(CONFIG, penalty=penalty)
        _, state = fit_ranking(x, y, mode="column_norm", seed=MODEL_SEED, config=config)
        raw = save_readout(state, GATE_SCORE, case, apply_soft=False)
        soft = save_readout(state, GATE_SCORE, case, apply_soft=True)
        result = dict(
            penalty=penalty, active_z=int(state["z"].count_nonzero()), rho=state["rho"],
            raw=summarize_score(raw["scores"], support), soft=summarize_score(soft["scores"], support),
            seconds=perf_counter() - started,
        )
        write_json(path, result)
        print(args.task, args.seed, args.fold, f"C={penalty:.6g}", result["soft"]["recall"],
              "nonzero Z", result["active_z"], flush=True)


if __name__ == "__main__":
    main()
