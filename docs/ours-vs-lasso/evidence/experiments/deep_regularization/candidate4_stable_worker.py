"""Candidate4 stability follow-up: remove primal momentum, retain the split."""
from pathlib import Path
import hashlib
import json
import random
import time
import traceback

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from deep_regularization.artifacts import capture_rng
from deep_regularization.runner import configure_runtime, write_json
from deep_regularization.training.common import clone_tree
from experiments.deep_regularization import xor_structural_worker as old


NAMES = ("z", "p", "t", "uz", "up", "ut")


def initialize_copies(b, w):
    return dict(z=b.detach().clone(), p=b.detach().clone(), t=w.detach().clone(),
                uz=torch.zeros_like(b), up=torch.zeros_like(b), ut=torch.zeros_like(w))


def augmented_penalty(b, w, state, rho):
    return rho / 2 * sum((v - state[k].detach() + state[u].detach()).square().sum()
                        for v, k, u in ((b, "z", "uz"), (b, "p", "up"), (w, "t", "ut")))


def hierarchy_violation(b, w):
    return float((w.abs().amax(0) - 10 * torch.linalg.vector_norm(b, dim=0)).clamp_min(0).max())


def ratio_scale(b):
    beta = b.detach().clone().requires_grad_(True)
    radii = torch.linalg.vector_norm(beta, dim=0)
    radius = torch.linalg.vector_norm(beta)
    if float(radius) == 0 or torch.any(radii == 0):
        raise ValueError("Degenerate dense-prefix ratio calibration")
    gradient, = torch.autograd.grad(radii.sum() / radius, beta)
    norm = float(torch.linalg.vector_norm(gradient))
    if not np.isfinite(norm) or norm <= 1e-10:
        raise ValueError("Degenerate dense-prefix ratio gradient")
    return dict(factor=float(np.sqrt(beta.shape[1]) / norm), ratio_gradient_norm=norm,
                l1_gradient_norm=float(np.sqrt(beta.shape[1])), radius=float(radius.detach()),
                policy="dense_prefix_penalty_gradient_norm_match_no_support")


@torch.no_grad()
def split_update(b, w, state, alpha, penalty, stats=None):
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("Invalid proximal coefficient")
    z, cert, _, _, reconstruction = old.group_prox((b + state["uz"]).unsqueeze(-1), alpha, penalty)
    z = z.squeeze(-1)
    p, t = old.stable_boundary_prox(b + state["up"], w + state["ut"],
                                   lambda_=0., lambda_bar=0., M=10., stats=stats)
    new = dict(z=z, p=p, t=t, uz=state["uz"] + b - z,
               up=state["up"] + b - p, ut=state["ut"] + w - t)
    if any(not torch.isfinite(v).all() for v in new.values()):
        raise FloatingPointError("Nonfinite ADMM auxiliary state")
    copy_violation = hierarchy_violation(p, t)
    if copy_violation > 2e-5 * (1 + float(t.abs().max())):
        raise FloatingPointError("Hierarchy copy projection failed")
    residuals = [float(torch.linalg.vector_norm(v - new[k]))
                 for v, k in ((b, "z"), (b, "p"), (w, "t"))]
    diagnostics = dict(primal_bz=residuals[0], primal_bp=residuals[1], primal_wt=residuals[2],
        actual_violation=hierarchy_violation(b, w), copy_violation=copy_violation,
        z_nonzero=int((torch.linalg.vector_norm(z, dim=0) > 0).sum()),
        dual_change_unscaled=float(torch.sqrt(sum((new[k] - state[k]).square().sum() for k in ("z", "p", "t")))),
        group_reconstruction_error=reconstruction, prox_certified=bool(cert["certified"]))
    if not diagnostics["prox_certified"]:
        raise FloatingPointError("Uncertified sparse-copy prox")
    return new, diagnostics


def path_readout(norms, job):
    removed = np.zeros(job["p"], np.int64)
    last = np.zeros(job["p"], np.float32)
    for point in range(len(job["lambdas"])):
        index = job["dense_epochs"] + (point + 1) * job["epochs_per_point"] - 1
        row = norms[index]
        removed[(removed == 0) & (row == 0)] = point + 1
        if np.any(row):
            last = row.copy()
    return np.where(removed == 0, len(job["lambdas"]) + 1, removed), last, int((removed == 0).sum())


def run_job(path, output, job, deadline):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    configure_runtime(dict(device="cpu", profile="cpu_reference_v1"))
    random.seed(job["seed"])
    np.random.seed(job["seed"])
    started = time.time()
    model = old.Lasso(job)
    optimizer = old.make_optimizer(model, job)
    state = None
    step = 0
    actual_rows, selector_rows, history, orders, diagnostics, samples = [], [], [], [], [], []
    stats = old._new_stats()
    selected = set(np.linspace(job["dense_epochs"] * job["batch_count"] + 1,
                   job["updates"], min(129, job["updates"] - job["dense_epochs"] * job["batch_count"]), dtype=int))
    try:
        x, y, ids, support, scaling = old.shared.preprocess(path, "zscore", False)
        if x.shape != (job["n_train"], job["p"]):
            raise ValueError("Input shape differs")
        write_json(output / "worker_config.json", dict(job=job, preprocessing=scaling))
        torch.save(dict(model=clone_tree(model.state_dict()), optimizer=clone_tree(optimizer.state_dict()),
                        rng=capture_rng()), output / "initial.pt")
        coefficients = old.coefficients(job)
        calibration = dict(factor=1., policy="L1_units")
        for epoch in range(job["epochs"]):
            if time.time() >= deadline:
                raise TimeoutError("Frozen work deadline")
            if epoch == job["dense_epochs"]:
                b, w = model.base.skip.weight, model.base.layers[0].weight
                if job["arm"] == "admm_ratio":
                    calibration = ratio_scale(b)
                torch.save(dict(model=clone_tree(model.state_dict()), optimizer=clone_tree(optimizer.state_dict()),
                                rng=capture_rng(), updates=step), output / "warm_start.pt")
                optimizer = torch.optim.SGD(model.parameters(), lr=job["lr"],
                                            momentum=job["regularized_momentum"], foreach=False)
                if job["arm"] != "native":
                    state = initialize_copies(b, w)
            order, expected_rng = old.shared.order_for_epoch(len(y), job["batch_size"], job["sampler_seed"] + epoch)
            torch.manual_seed(job["sampler_seed"] + epoch)
            loader = DataLoader(TensorDataset(x, y, torch.arange(len(y))), batch_size=job["batch_size"],
                                shuffle=True, num_workers=0)
            seen = []
            lam = float(coefficients[epoch]) * calibration["factor"]
            for bx, by, ix in loader:
                if time.time() >= deadline:
                    raise TimeoutError("Frozen work deadline")
                optimizer.zero_grad()
                loss = F.cross_entropy(model(bx), by.long())
                b, w = model.base.skip.weight, model.base.layers[0].weight
                if state is not None:
                    loss = loss + augmented_penalty(b, w, state, job["rho"])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite neural objective")
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise FloatingPointError("Nonfinite neural gradient")
                optimizer.step()
                step += 1
                seen.append(ix)
                sample = None
                if step in selected:
                    sample = dict(step=step, b=clone_tree(b), w=clone_tree(w),
                                  before=clone_tree(state), alpha=lam * job["lr"] if state is None else lam / job["rho"])
                if state is None:
                    diag = model.prox(lam * job["lr"], stats)
                    diag = dict(actual_violation=diag["max_violation"], copy_violation=diag["max_violation"],
                                primal_bz=0., primal_bp=0., primal_wt=0., dual_change_unscaled=0.,
                                z_nonzero=int((model.coordinate() > 0).sum()), group_reconstruction_error=0., prox_certified=True)
                else:
                    state, diag = split_update(b.detach(), w.detach(), state, lam / job["rho"], job["penalty"], stats)
                if sample is not None:
                    sample.update(after=clone_tree(state), final_b=clone_tree(b), final_w=clone_tree(w))
                    samples.append(sample)
                if any(not torch.isfinite(p).all() for p in model.parameters()):
                    raise FloatingPointError("Nonfinite network parameters")
                diagnostics.append(dict(step=step, coefficient=lam, **diag))
            if old.shared.digest(torch.cat(seen)) != old.shared.digest(order) or old.shared.digest(torch.get_rng_state()) != expected_rng:
                raise ValueError("Paired batch order or RNG changed")
            orders.append(old.shared.digest(order))
            actual = model.coordinate().detach().cpu().numpy().copy()
            selector = actual if state is None else torch.linalg.vector_norm(state["z"], dim=0).cpu().numpy().copy()
            actual_rows.append(actual)
            selector_rows.append(selector)
            history.append(dict(epoch=epoch, updates=step, coefficient=lam, optimizer=type(optimizer).__name__,
                                elapsed_seconds=time.time() - started))
            write_json(output / "run_status.json", dict(status="running", completed_epochs=epoch + 1,
                       updates=step, job_id=job["job_id"], elapsed_seconds=time.time() - started))
        actual = np.asarray(actual_rows, np.float32)
        selector = np.asarray(selector_rows, np.float32)
        np.save(output / "actual_norms.npy", actual)
        np.save(output / "selector_norms.npy", selector)
        write_json(output / "batch_orders.json", orders)
        write_json(output / "history.json", history)
        write_json(output / "diagnostics.json", diagnostics)
        write_json(output / "guard.json", stats)
        write_json(output / "calibration.json", calibration)
        torch.save(samples, output / "samples.pt")
        torch.save(dict(model=clone_tree(model.state_dict()), optimizer=clone_tree(optimizer.state_dict()),
                        copies=clone_tree(state), rng=capture_rng(), updates=step), output / "final.pt")
        scores, last, censored = path_readout(selector, job)
        actual_path, _, _ = path_readout(actual, job)
        result = dict(status="complete_audited", job_id=job["job_id"], arm=job["arm"], instance=job["instance"],
            updates=step, elapsed_seconds=time.time() - started, input_sha256=job["input_sha256"],
            scores=scores.tolist(), original_feature_ids=ids.tolist(), censored_features=censored,
            primary_tensor="actual_B" if job["arm"] == "native" else "sparse_copy_Z",
            evaluation=old.shared.evaluate(scores, ids, support, current=False),
            actual_path=old.shared.evaluate(actual_path, ids, support, current=False),
            final_actual=old.shared.evaluate(actual[-1], ids, support, current=True),
            final_selector=old.shared.evaluate(selector[-1], ids, support, current=True),
            last_selector=old.shared.evaluate(last, ids, support, current=True),
            final_diagnostics=diagnostics[-1], guard_activations=stats["fallback_calls"])
        write_json(output / "result.json", result)
        result["audit"] = audit_run(output, job, path, replay=True)
        write_json(output / "result.json", result)
        write_json(output / "completion.json", dict(job_id=job["job_id"], files={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir()
            if p.is_file() and p.name != "run_status.json"}))
        write_json(output / "run_status.json", result)
        return result
    except BaseException as error:
        torch.save(dict(model=clone_tree(model.state_dict()), optimizer=clone_tree(optimizer.state_dict()),
                        copies=clone_tree(state), updates=step, rng=capture_rng()), output / "failure.pt")
        write_json(output / "failure_diagnostics.json", diagnostics)
        (output / "failure_traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        write_json(output / "run_status.json", dict(status="failed", updates=step, error=str(error), automatic_retry=False))
        raise


def audit_run(folder, job, path, replay=True):
    folder = Path(folder)
    configure_runtime(dict(device="cpu", profile="cpu_reference_v1"))
    load = lambda name: json.loads((folder / name).read_text(encoding="utf-8"))
    initial = torch.load(folder / "initial.pt", weights_only=False, map_location="cpu")
    final = torch.load(folder / "final.pt", weights_only=False, map_location="cpu")
    warm = torch.load(folder / "warm_start.pt", weights_only=False, map_location="cpu")
    model = old.Lasso(job)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(initial["model"][key], value, rtol=0, atol=0)
    if initial["optimizer"]["state"] or warm["updates"] != job["dense_epochs"] * job["batch_count"]:
        raise ValueError("Invalid initial or warm state")
    if final["updates"] != job["updates"]:
        raise ValueError("Wrong update count")
    if any(group["momentum"] != job["regularized_momentum"]
           or group["lr"] != job["lr"] for group in final["optimizer"]["param_groups"]):
        raise ValueError("Regularized optimizer differs from frozen stability policy")
    if job["regularized_momentum"] == 0 and any("momentum_buffer" in item
            for item in final["optimizer"]["state"].values()):
        raise ValueError("Unexpected momentum state")
    x, y, ids, support, scaling = old.shared.preprocess(path, "zscore", False)
    if load("worker_config.json") != dict(job=job, preprocessing=scaling):
        raise ValueError("Resolved input/configuration differs")
    actual = np.load(folder / "actual_norms.npy")
    selector = np.load(folder / "selector_norms.npy")
    for values in (actual, selector):
        if values.shape != (job["epochs"], job["p"]) or not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("Invalid epoch scores")
    np.testing.assert_array_equal(actual[:job["dense_epochs"]], selector[:job["dense_epochs"]])
    orders = load("batch_orders.json")
    expected_orders = [old.shared.digest(old.shared.order_for_epoch(len(y), job["batch_size"], job["sampler_seed"] + e)[0])
                       for e in range(job["epochs"])]
    if orders != expected_orders:
        raise ValueError("Minibatch identity differs")
    history, diagnostics = load("history.json"), load("diagnostics.json")
    if len(history) != job["epochs"] or len(diagnostics) != job["updates"]:
        raise ValueError("Incomplete history/diagnostics")
    warm_model = old.Lasso(job)
    warm_model.load_state_dict(warm["model"], strict=True)
    calibration = ratio_scale(warm_model.base.skip.weight) if job["arm"] == "admm_ratio" else dict(factor=1., policy="L1_units")
    if calibration != load("calibration.json"):
        raise ValueError("Penalty calibration differs from dense-prefix state")
    expected_coefficients = old.coefficients(job) * calibration["factor"]
    for epoch, row in enumerate(history):
        optimizer_name = "Adam" if epoch < job["dense_epochs"] else "SGD"
        if (row["epoch"] != epoch or row["updates"] != (epoch + 1) * job["batch_count"]
                or row["optimizer"] != optimizer_name or row["coefficient"] != float(expected_coefficients[epoch])):
            raise ValueError("Wrong fixed epoch schedule")
    for i, row in enumerate(diagnostics):
        if (row["step"] != i + 1 or row["prox_certified"] is not True
                or row["coefficient"] != float(expected_coefficients[i // job["batch_count"]])):
            raise ValueError("Invalid feedback certificate")
        if any(not np.isfinite(v) for v in row.values() if isinstance(v, (float, int))):
            raise ValueError("Nonfinite diagnostic")
    model.load_state_dict(final["model"], strict=True)
    if any(not torch.isfinite(v).all() for v in model.state_dict().values()):
        raise ValueError("Nonfinite saved model")
    np.testing.assert_array_equal(model.coordinate().detach().numpy(), actual[-1])
    if job["arm"] == "native":
        if final["copies"] is not None:
            raise ValueError("Native model unexpectedly has copies")
        np.testing.assert_array_equal(actual, selector)
    else:
        if set(final["copies"]) != set(NAMES) or any(not torch.isfinite(v).all() for v in final["copies"].values()):
            raise ValueError("Invalid saved copies")
        np.testing.assert_array_equal(torch.linalg.vector_norm(final["copies"]["z"], dim=0).numpy(), selector[-1])
    samples = torch.load(folder / "samples.pt", weights_only=False, map_location="cpu")
    expected = np.linspace(job["dense_epochs"] * job["batch_count"] + 1, job["updates"],
                           min(129, job["updates"] - job["dense_epochs"] * job["batch_count"]), dtype=int).tolist()
    if [s["step"] for s in samples] != expected:
        raise ValueError("Wrong replay sample positions")
    if replay:
        for sample in samples:
            if sample["before"] is None:
                b, w = old.stable_boundary_prox(sample["b"], sample["w"], lambda_=sample["alpha"], lambda_bar=0., M=10.)
                torch.testing.assert_close(b, sample["final_b"], rtol=0, atol=0)
                torch.testing.assert_close(w, sample["final_w"], rtol=0, atol=0)
            else:
                state, _ = split_update(sample["b"], sample["w"], sample["before"], sample["alpha"], job["penalty"])
                for key in NAMES:
                    torch.testing.assert_close(state[key], sample["after"][key], rtol=0, atol=0)
                torch.testing.assert_close(sample["b"], sample["final_b"], rtol=0, atol=0)
                torch.testing.assert_close(sample["w"], sample["final_w"], rtol=0, atol=0)
    scores, last, censored = path_readout(selector, job)
    actual_path, _, _ = path_readout(actual, job)
    r = load("result.json")
    if (r["scores"] != scores.tolist() or r["censored_features"] != censored
            or r["evaluation"] != old.shared.evaluate(scores, ids, support, current=False)
            or r["final_actual"] != old.shared.evaluate(actual[-1], ids, support, current=True)
            or r["final_selector"] != old.shared.evaluate(selector[-1], ids, support, current=True)
            or r["last_selector"] != old.shared.evaluate(last, ids, support, current=True)
            or r["actual_path"] != old.shared.evaluate(actual_path, ids, support, current=False)
            or r["job_id"] != job["job_id"] or r["input_sha256"] != job["input_sha256"]):
        raise ValueError("Readout or recovery differs")
    return dict(updates=job["updates"], epochs=job["epochs"], independent_update_replays=len(samples),
                input_and_initialization_verified=True, primary_reconstructed=True)
