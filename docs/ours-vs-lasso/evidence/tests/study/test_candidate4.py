"""Random-label mathematical/software checks, not scientific evidence."""
from copy import deepcopy
import json
import os
import subprocess
import sys
import time

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from experiments.deep_regularization import candidate4_study as s
from experiments.deep_regularization import candidate4_worker as w
from experiments.deep_regularization.round2_data import make_arrays


def fixture(tmp_path):
    torch.set_num_threads(1)
    rng = np.random.RandomState(29901)
    arrays = make_arrays(rng.rand(100, 8), rng.randint(0, 2, 100), stage="skip",
                         split_seed=29902, validation_seed=29903, permutation_seed=29904)
    path = tmp_path / "input.npz"
    np.savez_compressed(path, **arrays)
    jobs = [dict(j, instance=1, p=8, input=path.name, input_sha256=s.common.sha(path),
                 n_train=72, epochs=6, updates=36, batch_size=12, batch_count=6,
                 dense_epochs=2, epochs_per_point=2, lambdas=[.03, .06], hidden_dims=[4, 4])
            for j in s.jobs() if j["instance"] == 1]
    return path, {j["arm"]: j for j in jobs}


def test_design_is_fixed_and_stage_gate_rejects_ties_missing_and_partial():
    jobs = s.jobs()
    assert len(jobs) == 6
    assert [j["stage"] for j in jobs] == [1, 1, 1, 1, 2, 2]
    assert len({(j["seed"], j["sampler_seed"]) for j in jobs}) == 2
    assert all(j["updates"] == 24000 and j["rho"] == 1 / (3 * .001) for j in jobs)
    rows = [dict(arm=j["arm"], instance=j["instance"], evaluation=dict(recall_at_k_lower=1., recall_at_k_upper=1.)) for j in jobs[:4]]
    assert s.stage2_decision(rows)["scientific_gate"]
    assert not s.stage2_decision(rows[:-1])["scientific_gate"]
    rows[2]["evaluation"]["recall_at_k_lower"] = .5
    assert not s.stage2_decision(rows)["scientific_gate"]


def test_penalty_uses_all_three_constraints_with_correct_gradients():
    torch.manual_seed(11)
    b = torch.randn(2, 6, dtype=torch.float64, requires_grad=True)
    w0 = torch.randn(4, 6, dtype=torch.float64, requires_grad=True)
    state = w.initialize_copies(b, w0)
    for key in state:
        state[key] = torch.randn_like(state[key]).requires_grad_(True)
    rho = 3.5
    value = w.augmented_penalty(b, w0, state, rho)
    gb, gw = torch.autograd.grad(value, (b, w0))
    torch.testing.assert_close(gb, rho * (2 * b - state["z"] + state["uz"] - state["p"] + state["up"]))
    torch.testing.assert_close(gw, rho * (w0 - state["t"] + state["ut"]))
    assert all(v.grad is None for v in state.values())


@pytest.mark.parametrize("penalty", ["l1", "ratio"])
@pytest.mark.parametrize("alpha", [0., .01, 1., 100.])
def test_copy_updates_recurrences_feasibility_and_input_immutability(penalty, alpha):
    torch.manual_seed(19)
    b, a = torch.randn(2, 6), torch.randn(4, 6)
    state = w.initialize_copies(b, a)
    state["uz"] = torch.randn_like(b) * .1
    state["up"] = torch.randn_like(b) * .1
    state["ut"] = torch.randn_like(a) * .1
    before = deepcopy(state)
    new, diag = w.split_update(b, a, state, alpha, penalty)
    for key in w.NAMES:
        assert torch.equal(before[key], state[key])
    for target, key, dual in ((b, "z", "uz"), (b, "p", "up"), (a, "t", "ut")):
        torch.testing.assert_close(new[dual], state[dual] + target - new[key], rtol=0, atol=0)
    assert w.hierarchy_violation(new["p"], new["t"]) < 2e-5
    assert diag["prox_certified"]
    norms = torch.linalg.vector_norm(b + state["uz"], dim=0)
    if penalty == "l1":
        expected = (norms - alpha).clamp_min(0)
        torch.testing.assert_close(torch.linalg.vector_norm(new["z"], dim=0), expected)
    else:
        radii, _ = w.old.scalar_prox(norms, alpha, "ratio")
        torch.testing.assert_close(torch.linalg.vector_norm(new["z"], dim=0), radii)


def test_hierarchy_projection_zero_skip_positive_weights_is_not_zero_zero():
    b, a = torch.zeros(2, 3), torch.ones(4, 3)
    new, diag = w.split_update(b, a, w.initialize_copies(b, a), .1, "l1")
    assert torch.count_nonzero(new["z"]) == 0
    assert torch.count_nonzero(new["p"]) > 0
    assert diag["copy_violation"] < 2e-5
    assert diag["actual_violation"] == 1.


def test_ratio_calibration_matches_l1_gradient_norm():
    torch.manual_seed(14)
    b = torch.randn(2, 7, requires_grad=True)
    cal = w.ratio_scale(b)
    value = torch.linalg.vector_norm(b, dim=0).sum() / torch.linalg.vector_norm(b)
    gradient, = torch.autograd.grad(value, b)
    assert cal["factor"] * float(gradient.norm()) == pytest.approx(np.sqrt(7), rel=1e-5)


def test_sparse_copy_is_not_overwritten_into_model_and_zeros_do_not_mean_actual_deletion():
    b, a = torch.ones(2, 3), torch.ones(4, 3)
    original_b, original_a = b.clone(), a.clone()
    state, _ = w.split_update(b, a, w.initialize_copies(b, a), 100., "l1")
    assert torch.count_nonzero(state["z"]) == 0
    assert torch.equal(b, original_b) and torch.equal(a, original_a)


def test_path_readout_preserves_reentry_and_never_removed_ties():
    job = dict(p=4, dense_epochs=1, epochs_per_point=1, lambdas=[1., 2., 3.])
    norms = np.array([[1, 1, 1, 1], [0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 1, 1]], np.float32)
    scores, last, censored = w.path_readout(norms, job)
    np.testing.assert_array_equal(scores, [1, 2, 4, 4])
    assert censored == 2
    np.testing.assert_array_equal(last, norms[-1])


@pytest.mark.parametrize("arm", ["native", "admm_l1", "admm_ratio"])
def test_small_complete_fit_audits_and_rejects_tampered_norms(tmp_path, arm):
    path, jobs = fixture(tmp_path)
    job = jobs[arm]
    folder = tmp_path / arm
    result = w.run_job(path, folder, job, time.time() + 60)
    assert result["updates"] == 36
    assert result["audit"]["independent_update_replays"] == 24
    assert result["primary_tensor"] == ("actual_B" if arm == "native" else "sparse_copy_Z")
    values = np.load(folder / "selector_norms.npy")
    values[-1, 0] += 1
    np.save(folder / "selector_norms.npy", values)
    with pytest.raises(AssertionError):
        w.audit_run(folder, job, path)


def test_native_new_loop_matches_existing_frozen_worker_and_paired_dense_prefix(tmp_path):
    path, jobs = fixture(tmp_path)
    native = w.run_job(path, tmp_path / "native", jobs["native"], time.time() + 60)
    old_job = dict(jobs["native"], arm="L_native", delivery="joint")
    reference = w.old.run_job(path, tmp_path / "old", old_job, time.time() + 60)
    new_state = torch.load(tmp_path / "native/final.pt", weights_only=False)
    old_state = torch.load(tmp_path / "old/final.pt", weights_only=False)
    s.assert_tree_equal(new_state["model"], old_state["model"])
    s.assert_tree_equal(new_state["optimizer"], old_state["optimizer"])
    assert native["evaluation"] == reference["evaluation"]
    for arm in ("admm_l1", "admm_ratio"):
        w.run_job(path, tmp_path / arm, jobs[arm], time.time() + 60)
        shared = torch.load(tmp_path / arm / "warm_start.pt", weights_only=False)
        control = torch.load(tmp_path / "native/warm_start.pt", weights_only=False)
        s.assert_tree_equal(shared, control)


def test_nonfinite_and_negative_prox_inputs_fail():
    b, a = torch.ones(2, 3), torch.ones(4, 3)
    for alpha in (-1., float("nan"), float("inf")):
        with pytest.raises(ValueError):
            w.split_update(b, a, w.initialize_copies(b, a), alpha, "l1")


def test_separate_worker_processes_pass_paired_state_validation(tmp_path):
    path, jobs = fixture(tmp_path)
    (tmp_path / "inputs").mkdir()
    (tmp_path / "jobs").mkdir()
    import shutil
    shutil.copy2(path, tmp_path / "inputs" / path.name)
    s.write_json(tmp_path / "study.json", dict(jobs=list(jobs.values())))
    for arm in ("native", "admm_l1"):
        job = jobs[arm]
        completed = subprocess.run([sys.executable, "-B", str(s.SOURCE_ROOT / "experiments/deep_regularization/candidate4_study.py"),
            "worker", "--root", str(tmp_path), "--job", job["job_id"], "--deadline", str(time.time() + 90)],
            cwd=s.SOURCE_ROOT, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
            capture_output=True, text=True, timeout=90)
        assert completed.returncode == 0, completed.stdout + completed.stderr
        assert s.validate_job(tmp_path, job)["status"] == "complete_audited"
