"""Matched fixed-C/adaptive-alpha worker. Only final Recall@K is evaluated."""
from pathlib import Path
import hashlib
import json
import math
import os
import time
import traceback

import numpy as np
import torch

from deep_regularization import audit as audit_tools
from deep_regularization.artifacts import capture_rng
from deep_regularization.data import file_sha256
from deep_regularization.models import build_initialized_model
from deep_regularization.readouts import abs_effective_gate
from deep_regularization.evaluation import evaluate_features
from deep_regularization.runner import configure_runtime, write_json
from deep_regularization.solvers import canonical_signed_ratio_prox
from deep_regularization.training.admm import ADMMRatioNorm
from deep_regularization.training.common import clone_tree
from experiments.deep_regularization.current_method import _resolved_config, load_study_input, _tie_diagnostics
from experiments.deep_regularization.adaptive_alpha import AdaptiveAlphaADMM


def tensor_hash(value):
    return hashlib.sha256(value.detach().cpu().numpy().tobytes()).hexdigest()


def audit_run(initial, final, rows, cfg, job, *, expected_cs=None, expected_algorithm_id=None):
    """Check neural progress, gate geometry, dual recurrence and each chosen prox."""
    epochs = cfg["training"]["epochs"]
    steps = epochs * math.ceil(job["n_train"] / cfg["training"]["batch_size"])
    if len(rows) != epochs:
        raise ValueError("Incomplete epoch history")
    for state, ne, ns in ((initial, 0, 0), (final, epochs, steps)):
        audit_tools._finite(state, "state")
        audit_tools._progress(state, ne, ns, "admm_ratio_norm")
        audit_tools._optimizer(state, ns, cfg["training"])
    initial_g, _ = audit_tools._geometry(initial["model"], required=True, runtime_device=cfg["runtime"]["device"])
    final_g, _ = audit_tools._geometry(final["model"], required=True, runtime_device=cfg["runtime"]["device"])
    previous_u = initial["algorithm_state"]["payload"]["u"]
    torch.testing.assert_close(previous_u, torch.zeros_like(previous_u), rtol=0, atol=0)
    torch.testing.assert_close(initial["algorithm_state"]["payload"]["z"], initial_g.cpu(), rtol=0, atol=0)
    wanted_id = "admm_ratio_norm" if job["multiplier"] == 0 else "adaptive_alpha_admm_v1"
    wanted_id = expected_algorithm_id or wanted_id
    if expected_cs is not None and len(expected_cs) != epochs:
        raise ValueError("Declared C schedule length differs")
    for state in (initial, final):
        if state["algorithm_state"]["algorithm_id"] != wanted_id:
            raise ValueError("Algorithm identity mismatch")
    for epoch, row in enumerate(rows):
        audit_tools._finite(row, "row")
        if (row["epoch"] != epoch or row["completed_epochs"] != epoch+1
                or row["global_step"] != (epoch+1)*math.ceil(job["n_train"]/cfg["training"]["batch_size"])
                or row["rho"] != job["rho"]):
            raise ValueError("Epoch, step or fixed-rho mismatch")
        g, z, u, v = (torch.tensor(row[key], dtype=torch.float32) for key in ("g", "z", "u", "center"))
        torch.testing.assert_close(v, g+previous_u, rtol=0, atol=0)
        torch.testing.assert_close(u, previous_u+g-z, rtol=0, atol=0)
        alpha = row["prox"]["lambda"]
        if row["C"] != job["rho"]*alpha:
            raise ValueError("C/rho differs from actual penalty")
        replay, diagnostic = canonical_signed_ratio_prox(v, alpha)
        torch.testing.assert_close(z, replay, rtol=0, atol=0)
        if not diagnostic["certified"]:
            raise ValueError("Uncertified replay")
        if job["multiplier"]:
            selection = row["alpha_selection"]
            target = min(job["p"], job["k"]*job["multiplier"])
            count = int((z.abs()>selection["support_tolerance"]).sum())
            if selection["support_target"] != target or selection["alpha"] != alpha or selection["achieved_support"] != count:
                raise ValueError("Adaptive target/count/alpha mismatch")
            if count < target and int((v.abs()>1e-7).sum()) > target:
                raise ValueError("Adaptive selection undershot its target")
        elif row["C"] != (job["C"] if expected_cs is None else expected_cs[epoch]) or "alpha_selection" in row:
            raise ValueError("Fixed-C baseline changed")
        previous_u = u
    torch.testing.assert_close(final_g.cpu(), torch.tensor(rows[-1]["g"]), rtol=0, atol=0)
    for key in ("z", "u"):
        torch.testing.assert_close(final["algorithm_state"]["payload"][key], torch.tensor(rows[-1][key]), rtol=0, atol=0)
    return {"status": "pass", "epochs": epochs, "neural_steps": steps, "chosen_prox_replays": epochs,
            "scope": "Saved-state consistency and chosen-penalty replay; no independent global optimality proof"}


def run_job(input_path, output, job, deadline):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    shared = {key: job[key] for key in
        ("C", "rho", "lr", "seed", "device", "epochs", "batch_size", "hidden_dims", "checkpoint_every", "job_id")}
    shared.update({key: job[key] for key in ("study_id", "protocol_ref") if key in job})
    if job["C"] == 0:
        if job.get("arm") != "alpha_zero" or job["multiplier"] != 0:
            raise ValueError("Zero C is reserved for the explicit experimental alpha-zero control")
        shared["C"] = .01  # Resolve shared neural settings under the public positive-C schema.
    cfg = _resolved_config(input_path, output, shared).to_dict()
    cfg["algorithm"]["params"]["C"] = job["C"]  # Actual experiment-local zero-C identity, if declared.
    # The resolved base config supplies only shared model/neural settings. This
    # explicit experimental envelope is the actual algorithm identity.
    actual_algorithm = {"id": "adaptive_alpha_admm_v1" if job["multiplier"] else "admm_ratio_norm",
                        "rho": job["rho"], "fixed_C": job["C"] if not job["multiplier"] else None,
                        "k": job["k"], "multiplier": job["multiplier"], "refinement_steps": 12}
    cfg["evaluation"]["metrics"] = ["recall_at_k"]
    cfg["evaluation"]["k"] = job["k"]
    tensors, ids, support, input_identity = load_study_input(input_path, expected_support_size=job["k"])
    if len(tensors["train"][1]) != job["n_train"] or len(ids) != job["p"]:
        raise ValueError("Input shape differs from declared job")
    model = algorithm = None
    epoch_start_u = None
    rows = []
    def status(name, **extra):
        return {"status": name, "pid": os.getpid(), "job_id": job["job_id"],
                "completed_epochs": algorithm.completed_epochs if algorithm else 0,
                "elapsed_seconds": time.time()-started, **extra}
    try:
        environment = configure_runtime(cfg["runtime"])
        write_json(output/"worker_config.json", {"job": job, "shared_config": cfg,
            "actual_algorithm": actual_algorithm, "environment": environment, "input_identity": input_identity})
        model, initialization = build_initialized_model(cfg["model"], len(ids), device=cfg["runtime"]["device"])
        if job["multiplier"]:
            algorithm = AdaptiveAlphaADMM(model, cfg["algorithm"], cfg["training"], k=job["k"], multiplier=job["multiplier"])
        else:
            algorithm = ADMMRatioNorm(model, cfg["algorithm"], cfg["training"])
        write_json(output/"initialization.json", initialization)
        initial = algorithm.snapshot()
        torch.save(initial, output/"initial.pt")
        for _ in range(job["epochs"]):
            if time.time() >= deadline:
                raise TimeoutError("Frozen study runtime budget reached")
            epoch_start_u = algorithm.u.detach().clone()
            sampler_rng = tensor_hash(torch.get_rng_state())
            row = algorithm.run_epoch(*tensors["train"])
            row["center"] = row["prox"]["center"]
            row["sampler_rng_sha256"] = sampler_rng
            rows.append(row)
            with (output/"history.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, allow_nan=False)+"\n")
            write_json(output/"run_status.json", status("running"))
        final = algorithm.snapshot()
        torch.save(final, output/"final.pt")
        audit = audit_run(initial, final, rows, cfg, job)
        scores = abs_effective_gate(model, ids)
        evaluation = evaluate_features(scores, job["k"], support)
        evaluation.update(_tie_diagnostics(scores, support, job["k"]))
        result = status("complete_audited", input_sha256=input_identity["input_sha256"],
            evaluation=evaluation, scores_in_model_order=scores.values.tolist(), original_feature_ids=list(ids),
            audit=audit, actual_algorithm=actual_algorithm)
        write_json(output/"result.json", result)
        write_json(output/"completion.json", {"job_id": job["job_id"], "files": {
            p.name: file_sha256(p) for p in output.iterdir() if p.is_file() and p.name != "run_status.json"}})
        write_json(output/"run_status.json", result)
        return result
    except BaseException as error:
        write_json(output/"run_status.json", status("failed", error=str(error), error_type=type(error).__name__, automatic_retry=False))
        (output/"failure_traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        if algorithm is not None:
            torch.save({"model": clone_tree(model.state_dict()), "optimizer": clone_tree(algorithm.optimizer.state_dict()),
                        "g": clone_tree(model.effective_gates()), "z": clone_tree(algorithm.z), "u": clone_tree(algorithm.u),
                        "epoch_start_u": clone_tree(epoch_start_u), "rng": capture_rng(), "job": job}, output/"failure_numeric_state.pt")
        raise
