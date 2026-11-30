"""Read-only consistency audit of saved training evidence.

Prox replay invokes the same local canonical implementation. It detects saved
state/certificate drift and is not an independent proof of solver optimality.
Primary arithmetic is checked on the original training device. CPU float64 Q
reconstruction is diagnostic and never replaces primary scores.
"""
from __future__ import annotations

from collections.abc import Mapping
import math
from numbers import Real

import torch

from .solvers import canonical_signed_ratio_prox


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite(value, path):
    if torch.is_tensor(value):
        _require(bool(torch.isfinite(value).all()), f"nonfinite {path}")
    elif isinstance(value, Mapping):
        for key, item in value.items():
            _finite(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _finite(item, f"{path}[{index}]")
    elif isinstance(value, Real):
        _require(math.isfinite(float(value)), f"nonfinite {path}")


def _vector(value, reference, path):
    result = torch.as_tensor(value, dtype=reference.dtype, device=reference.device)
    _require(result.shape == reference.shape and bool(torch.isfinite(result).all()), f"invalid vector {path}")
    return result


def _exact(actual, expected, path):
    _require(actual.dtype == expected.dtype and actual.shape == expected.shape
             and torch.equal(actual.cpu(), expected.cpu()), f"inconsistent {path}")


def _geometry(model_state, *, required, runtime_device):
    spec, weights = model_state["spec"], model_state["state_dict"]
    _finite(weights, "model")
    if spec.get("id") != "gated_mlp":
        _require(not required, "ADMM geometry requires the declared gated_mlp model")
        return None, {"available": False}
    derived = spec["derived"]
    p = derived["n_features"]
    mode = spec["params"]["input_mode"]
    _require(type(p) is int and p > 0 and mode in ("raw", "square"), "invalid model geometry spec")
    expected_shape = [None, p, 2] if mode == "square" else [None, p]
    _require(derived["input_shape"] == expected_shape and derived["output_shape"] == [None, 1],
             "model layout disagrees with input mode")
    axes = ["batch", "feature", "channel"] if mode == "square" else ["batch", "feature"]
    _require(derived["input_axes"] == axes and derived["output_axes"] == ["batch", "logit"], "model axes disagree with input mode")
    layout = derived["parameter_layout"]
    _require(len({entry["name"] for entry in layout}) == len(layout), "duplicate parameter layout")
    _require({entry["name"] for entry in layout} == set(weights), "model parameter layout does not match state")
    for entry in layout:
        tensor = weights[entry["name"]]
        _require(torch.is_tensor(tensor) and list(tensor.shape) == entry["shape"]
                 and str(tensor.dtype) == entry["dtype"], "model parameter shape/dtype disagrees with spec")
    weight = weights["first_raw_weight"].detach().to(device=runtime_device)
    gate = weights["gate"].detach().to(device=runtime_device)
    shape = (spec["params"]["hidden_dims"][0], p, 2) if mode == "square" else (spec["params"]["hidden_dims"][0], p)
    _require(tuple(weight.shape) == shape and tuple(gate.shape) == (p,), "invalid gate/weight shape")
    _require(weight.dtype == gate.dtype and weight.dtype in (torch.float32, torch.float64), "invalid gate/weight dtype")
    axes = (0, 2) if mode == "square" else 0
    # Reconstruct the signed primary target in its original arithmetic.
    primary_g = torch.linalg.vector_norm(weight, ord=2, dim=axes) * gate
    _finite(primary_g, "reconstructed primary g")
    # Promote both factors before multiplication, avoiding float32 underflow.
    weight64, gate64 = weight.cpu().double(), gate.cpu().double()
    q = weight64 * (gate64[None, :, None] if mode == "square" else gate64[None, :])
    q_norm = torch.linalg.vector_norm(q, ord=2, dim=axes)
    _finite(q_norm, "float64 Q norm")
    primary_cpu = primary_g.detach().cpu()
    error = (q_norm - primary_cpu.abs().double()).abs()
    return primary_g, {
        "available": True, "n_features": p, "input_mode": mode,
        "primary_dtype": str(weight.dtype), "q_dtype": "torch.float64",
        "primary_nonzero_count": int(torch.count_nonzero(primary_g)),
        "q64_nonzero_count": int(torch.count_nonzero(q_norm)),
        "primary_zero_q_nonzero": int(((primary_cpu == 0) & (q_norm > 0)).sum()),
        "max_abs_q64_vs_primary_error": float(error.max()),
        "primary_scores_replaced": False,
    }


def _optimizer(state, expected_steps, training):
    _require(set(state["optimizers"]) == {"neural"}, "unexpected optimizer ownership")
    optimizer = state["optimizers"]["neural"]
    _require(optimizer["type"] == "Adam", "unexpected optimizer type")
    saved, layout = optimizer["state_dict"], optimizer["parameter_groups"]
    _finite(saved, "optimizer")
    cfg = training["optimizers"]["neural"]
    _require(len(saved["param_groups"]) == len(layout), "optimizer group layout mismatch")
    parameters = {}
    for group, group_layout in zip(saved["param_groups"], layout):
        members = group_layout["parameters"]
        _require(len(group["params"]) == len(members), "optimizer parameter count mismatch")
        _require(group["weight_decay"] == cfg["weight_decay_by_role"][group_layout["role"]], "optimizer weight decay mismatch")
        for key in ("lr", "eps", "amsgrad", "maximize", "foreach", "capturable", "differentiable", "fused"):
            _require(group[key] == cfg[key], f"optimizer {key} mismatch")
        _require(tuple(group["betas"]) == tuple(cfg["betas"]), "optimizer betas mismatch")
        for index, member in zip(group["params"], members):
            _require(index not in parameters, "duplicate optimizer parameter")
            parameter = state["model"]["state_dict"][member["name"]]
            _require(list(parameter.shape) == member["shape"] and str(parameter.dtype) == member["dtype"], "optimizer parameter metadata mismatch")
            parameters[index] = parameter
    slots = saved["state"]
    _require(set(slots) == (set(parameters) if expected_steps else set()), "optimizer state slots mismatch")
    for index, slot in slots.items():
        _require(float(slot["step"]) == expected_steps, "optimizer step count mismatch")
        for name in ("exp_avg", "exp_avg_sq") + (("max_exp_avg_sq",) if cfg["amsgrad"] else ()):
            tensor = slot[name]
            _require(tensor.shape == parameters[index].shape and tensor.dtype == parameters[index].dtype,
                     "optimizer moment shape/dtype mismatch")
            if name != "exp_avg":
                _require(bool((tensor >= 0).all()), "negative Adam second moment")


def _progress(state, epochs, steps, algorithm):
    progress = state["progress"]
    expected = {"neural": steps}
    if algorithm == "admm_ratio_norm":
        expected.update(prox=epochs, dual=epochs)
    _require(type(progress["completed_epochs"]) is int and progress["completed_epochs"] == epochs,
             "completed epoch count mismatch")
    _require(progress["update_counts"] == expected
             and all(type(value) is int for value in progress["update_counts"].values()), "algorithm update step counts mismatch")
    boundary = "before_training" if epochs == 0 else "epoch_end_after_all_updates"
    _require(progress["boundary"] == boundary, "checkpoint is not at the declared epoch boundary")


def _admm(initial, final, rows, initial_g, final_g, algorithm_config):
    first, last = initial["algorithm_state"]["payload"], final["algorithm_state"]["payload"]
    _require(set(first) == set(last) == {"z", "u", "rho"}, "invalid ADMM payload")
    for payload in (first, last):
        for key in ("z", "u"):
            tensor = payload[key]
            _require(torch.is_tensor(tensor) and tensor.dtype == initial_g.dtype and tensor.shape == initial_g.shape,
                     "ADMM payload shape/dtype mismatch")
        _finite(payload, "ADMM payload")
    rho = first["rho"]
    C = rows[0]["C"] if algorithm_config is None else algorithm_config["params"]["C"]
    _require(math.isfinite(C) and C > 0 and math.isfinite(rho) and rho > 0, "invalid C/rho")
    _require(last["rho"] == rho, "final rho differs from initial rho")
    if algorithm_config is not None:
        _require(algorithm_config["params"]["rho_init"] == rho, "rho differs from declared configuration")
        solver = algorithm_config["solver"]
        expected = {"id": "canonical_signed", "version": 1, "numerical_profile": "canonical_current_v1"}
        _require(set(solver) <= set(expected) | {"resolved_profile"}
                 and all(solver.get(key) == value for key, value in expected.items()), "unsupported solver configuration")
        if "resolved_profile" in solver:
            _require(solver["resolved_profile"] == {"root_tol": 1e-7, "certification_tol": 5e-6,
                                                    "candidate_dtype": "float64"}, "unsupported resolved solver numerical profile")
    _exact(first["z"], initial_g, "initial z=g")
    _exact(first["u"], torch.zeros_like(initial_g), "initial dual")
    previous_z, previous_u = first["z"].to(initial_g.device), first["u"].to(initial_g.device)
    for index, row in enumerate(rows):
        label = f"epoch {index}"
        _require(row["C"] == C and row["rho"] == rho, f"{label} fixed C/rho mismatch")
        g, z, u = (_vector(row[key], initial_g, f"{label}.{key}") for key in ("g", "z", "u"))
        center = _vector(row["prox"]["center"], initial_g, f"{label}.center")
        _exact(center, g + previous_u, f"{label} prox center")
        _exact(u, previous_u + g - z, f"{label} dual update")
        _require(row["prox"]["lambda"] == C / rho, f"{label} prox lambda mismatch")
        _require(row["prox"]["diagnostics"]["certified"] is True, f"{label} uncertified prox")
        replay_z, replay_diagnostics = canonical_signed_ratio_prox(center, C / rho)
        _exact(z, replay_z, f"{label} prox replay")
        _require(row["prox"]["diagnostics"] == replay_diagnostics, f"{label} prox diagnostics mismatch")
        expected_primal = torch.norm(g - z).item()
        expected_dual = rho * torch.norm(z - previous_z).item()
        _require(row["residual"]["primal"] == expected_primal and row["residual"]["dual"] == expected_dual,
                 f"{label} residual mismatch")
        previous_z, previous_u = z, u
    _exact(g, final_g, "final row g versus model-derived signed target")
    _exact(last["z"], previous_z, "final z")
    _exact(last["u"], previous_u, "final u")
    return {"C": float(C), "rho": float(rho),
            "C_reference": "declared_algorithm_config" if algorithm_config is not None else "first_epoch"}


def audit_training(initial_state, final_state, rows: list[dict], training_config: dict,
                   *, n_train: int, algorithm_config=None, runtime_device="cpu") -> dict:
    """Validate a complete initial-to-final trace, without modifying inputs.

    ``n_train`` is required so step counts are checked against input identity.
    Pass the resolved ``algorithm_config`` to verify C against its declaration;
    otherwise only its constancy across recorded epochs can be established.
    ``runtime_device`` must be the original training device: primary g and
    residuals are recomputed there, with no cross-device tolerance relaxation.
    """
    try:
        epochs, batch_size = training_config["epochs"], training_config["batch_size"]
        _require(type(epochs) is int and epochs > 0 and type(batch_size) is int and batch_size > 0
                 and type(n_train) is int and n_train > 0, "invalid epoch/batch/data count")
        _require(isinstance(rows, list) and len(rows) == epochs, "epoch row count mismatch")
        algorithm = initial_state["algorithm_state"]["algorithm_id"]
        _require(algorithm in ("admm_ratio_norm", "supervised_bce"), "unsupported audited algorithm")
        initial_identity = {key: value for key, value in initial_state["algorithm_state"].items() if key != "payload"}
        final_identity = {key: value for key, value in final_state["algorithm_state"].items() if key != "payload"}
        _require(initial_identity == final_identity, "algorithm identity changed")
        expected_identity = {
            "algorithm_id": algorithm, "implementation_version": 1, "state_schema_version": 1,
            "target": "effective_gate_v1" if algorithm == "admm_ratio_norm" else None,
            "regularizer": "ratio_norm_v1" if algorithm == "admm_ratio_norm" else None,
            "solver": "canonical_signed_v1" if algorithm == "admm_ratio_norm" else None,
        }
        _require(initial_identity == expected_identity, "unsupported algorithm state identity")
        if algorithm_config is not None:
            _require(algorithm_config["id"] == algorithm and algorithm_config["version"] == 1, "algorithm declaration mismatch")
        _require(initial_state["model"]["spec"] == final_state["model"]["spec"], "model spec changed")
        required = algorithm == "admm_ratio_norm"
        runtime_device = torch.device(runtime_device)
        _require(runtime_device.type in ("cpu", "cuda"), "unsupported runtime device")
        initial_g, _ = _geometry(initial_state["model"], required=required, runtime_device=runtime_device)
        final_g, geometry = _geometry(final_state["model"], required=required, runtime_device=runtime_device)
        steps_per_epoch = math.ceil(n_train / batch_size)
        steps = epochs * steps_per_epoch
        _progress(initial_state, 0, 0, algorithm)
        _progress(final_state, epochs, steps, algorithm)
        _optimizer(initial_state, 0, training_config)
        _optimizer(final_state, steps, training_config)
        _require(initial_state["optimizers"]["neural"]["parameter_groups"]
                 == final_state["optimizers"]["neural"]["parameter_groups"], "optimizer parameter layout changed")
        for epoch, row in enumerate(rows):
            _finite(row, f"epoch {epoch}")
            _require(type(row["epoch"]) is int and row["epoch"] == epoch
                     and type(row["completed_epochs"]) is int and row["completed_epochs"] == epoch + 1, "non-contiguous epoch rows")
            _require(type(row["global_step"]) is int and row["global_step"] == (epoch + 1) * steps_per_epoch,
                     "epoch neural step count mismatch")
            _require(isinstance(row["supervised_loss"], Real) and row["supervised_loss"] >= 0, "invalid supervised loss")
        constants = None
        if required:
            constants = _admm(initial_state, final_state, rows, initial_g, final_g, algorithm_config)
        else:
            _require(initial_state["algorithm_state"]["payload"] == final_state["algorithm_state"]["payload"] == {},
                     "supervised payload must be empty")
            forbidden = {"g", "z", "u", "C", "rho", "prox", "residual"}
            _require(all(not forbidden.intersection(row) for row in rows), "supervised rows contain ADMM state")
        return {"status": "pass", "algorithm_id": algorithm, "completed_epochs": epochs,
                "n_train": n_train, "steps_per_epoch": steps_per_epoch, "neural_steps": steps,
                "prox_replays": epochs if required else 0, "fixed_parameters": constants,
                "geometry": geometry, "runtime_device": str(runtime_device),
                "scope": "Saved-state consistency on the original device; local prox replay is not an independent solver proof"}
    except (KeyError, TypeError, IndexError, AttributeError, RuntimeError) as exc:
        raise ValueError(f"invalid training audit evidence: {exc}") from exc
