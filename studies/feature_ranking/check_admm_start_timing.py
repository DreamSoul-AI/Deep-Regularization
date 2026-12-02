"""Compare immediate and delayed ADMM in the two matched XOR folds."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch
import numpy as np

from .admm_lr_flow_core import (
    PROX_INTERVAL, RHO, STEPS_PER_CANDIDATE, WARMUP, X_STEPS, clean_y_objective, cuda_optimizer,
    fit_label_segment_cuda, make_model, measure, pretrain_x, probe,
)
from .check_adamw_admm_lr import BASE_LR, constant, publish_receipt
from .ranking_seed_sweep import digest, generate_cases


SEED = 4
FOLDS = (2, 3)
BRANCH_STEPS = 1024
PROBE_EVERY = 128
PROBE_SEED = 93


def fit_y_warmup(model, fit_x, fit_y, reference):
    optimizer = cuda_optimizer(model.parameters(), learning_rate=BASE_LR)
    schedule = constant(optimizer)
    rng = torch.Generator().manual_seed(17)
    assert torch.equal(model.gate, torch.ones_like(model.gate))
    fit_label_segment_cuda(model, fit_x, fit_y, optimizer, schedule, rng, WARMUP,
                           objective=clean_y_objective)
    warmup = measure(model, model.gate, WARMUP)
    assert warmup["scores"] == reference["warmup"]["scores"]
    return optimizer, schedule, rng


def compare(model, fit_x, fit_y, test_x, test_y, c, reference):
    optimizer, schedule, rng = fit_y_warmup(model, fit_x, fit_y, reference)
    snapshot = deepcopy(model.state_dict()), deepcopy(optimizer.state_dict()), schedule.state_dict(), rng.get_state()
    train_subset = torch.randperm(len(fit_x), generator=torch.Generator().manual_seed(61))[:len(test_x)]
    train_subset = train_subset.to(fit_x.device)
    train_probe_x, train_probe_y = fit_x[train_subset], fit_y[train_subset]
    historical = {row["step"]: row for row in reference["history"]}
    traces = {}
    for name, penalty in (("immediate_admm", c), ("task_only", 0.)):
        model.load_state_dict(snapshot[0])
        optimizer.load_state_dict(deepcopy(snapshot[1]))
        schedule.load_state_dict(snapshot[2])
        rng.set_state(snapshot[3])
        observations = []

        def record(step, z, dual, previous_z, previous_dual):
            global_step = WARMUP + step
            row = measure(model, z, global_step)
            row["truth_gates"] = model.gate[:2].detach().tolist()
            row["truth_column_norms"] = model.column_norm()[:2].detach().tolist()
            row["lr_next"] = float(optimizer.param_groups[0]["lr"])
            assert abs(row["lr_next"] - BASE_LR) < 1e-9
            if penalty and step:
                row["truth_z"] = z[:2].tolist()
                saved = historical[global_step]
                for key in ("truth_ranks", "truth_gates", "truth_z", "active_z", "truth_in_z"):
                    assert row[key] == saved[key], (global_step, key)
            else:
                row.pop("truth_in_z")
                row.pop("active_z")
            row["train_probe"] = probe(model, train_probe_x, train_probe_y, PROBE_SEED)
            row["heldout"] = probe(model, test_x, test_y, PROBE_SEED)
            observations.append(row)

        fit_label_segment_cuda(model, fit_x, fit_y, optimizer, schedule, rng, BRANCH_STEPS, penalty,
                               objective=clean_y_objective, observe=record,
                               observed_steps=range(0, BRANCH_STEPS+1, PROBE_EVERY))
        assert [row["step"] for row in observations] == list(range(WARMUP, WARMUP+BRANCH_STEPS+1, PROBE_EVERY))
        traces[name] = observations
        final = observations[-1]
        print(name, final["truth_ranks"], final["truth_gates"],
              "heldout MSE change on shuffling the true pair",
              final["heldout"]["permute_true_pair_mse_delta"], flush=True)
    assert traces["immediate_admm"][0] == traces["task_only"][0]
    return traces


def continue_delayed(model, fit_x, fit_y, test_x, test_y, c, reference, early):
    optimizer, schedule, rng = fit_y_warmup(model, fit_x, fit_y, reference)
    fit_label_segment_cuda(model, fit_x, fit_y, optimizer, schedule, rng, BRANCH_STEPS,
                           objective=clean_y_objective)
    boundary_step = WARMUP + BRANCH_STEPS
    boundary = measure(model, model.gate, boundary_step)
    assert boundary["scores"] == early["scores"]
    for key in ("active_z", "truth_in_z"):
        boundary.pop(key)
    boundary["truth_gates"] = model.gate[:2].detach().tolist()
    assert boundary["truth_gates"] == early["truth_gates"]
    boundary["heldout"] = probe(model, test_x, test_y, PROBE_SEED)
    assert boundary["heldout"] == early["heldout"]

    equal_total = STEPS_PER_CANDIDATE - BRANCH_STEPS
    probe_steps = {128, 512, 1024, 2048, 3072, 4096, equal_total, STEPS_PER_CANDIDATE}
    history = []
    last_update = 0

    def record(step, z, dual, previous_z, previous_dual):
        nonlocal last_update
        if previous_z is not None:
            last_update = step
        row = measure(model, z, boundary_step + step)
        row.update(admm_steps=step, last_z_update_step=boundary_step + last_update,
                   truth_gates=model.gate[:2].detach().tolist(), truth_z=z[:2].tolist(),
                   lr_next=float(optimizer.param_groups[0]["lr"]))
        assert abs(row["lr_next"] - BASE_LR) < 1e-9
        if step in probe_steps:
            row["heldout"] = probe(model, test_x, test_y, PROBE_SEED)
        if step not in (equal_total, STEPS_PER_CANDIDATE):
            row.pop("scores")
        history.append(row)

    fit_label_segment_cuda(model, fit_x, fit_y, optimizer, schedule, rng, STEPS_PER_CANDIDATE, c,
                           objective=clean_y_objective, observe=record,
                           observed_steps=probe_steps, observe_updates=True)
    at_equal_total, = (row for row in history if row["admm_steps"] == equal_total)
    return dict(boundary=boundary, history=history, equal_total=at_equal_total,
                equal_admm=history[-1], immediate=reference["history"][-1])


def run(reference_path, output, early_reference_path=None):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.14)
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    penalty = reference["C"]["xor"]
    result = dict(task="xor", seed=SEED, folds=list(FOLDS), x_steps=X_STEPS, y_warmup_steps=WARMUP,
                  branch_steps=BRANCH_STEPS, probe_every=PROBE_EVERY, probe_seed=PROBE_SEED,
                  C=penalty, rho=RHO, prox_interval=PROX_INTERVAL, lr=BASE_LR,
                  torch=torch.__version__, gpu=torch.cuda.get_device_name(), runs=[])
    early_reference = None
    if early_reference_path is not None:
        early_reference = json.loads(early_reference_path.read_text(encoding="utf-8"))
        for key in ("task", "seed", "x_steps", "y_warmup_steps", "branch_steps", "C", "lr"):
            assert early_reference[key] == result[key], key
        result["delayed_admm_steps"] = STEPS_PER_CANDIDATE
    cases = list(generate_cases(SEED, "xor", 512))
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_suffix(".partial")
    for fold in FOLDS:
        case = cases[fold]
        old, = (row for row in reference["runs"] if (row["task"], row["seed"], row["fold"]) == ("xor", SEED, fold))
        assert digest(case) == old["data_sha256"]
        fit_rows = np.random.default_rng(15).permutation(case["train"])[128:]
        test = case["test"]
        assert not np.intersect1d(fit_rows, test).size
        x = torch.as_tensor(case["x"], dtype=torch.float32, device="cuda")
        y = torch.as_tensor(2*case["y"]-1, dtype=torch.float32, device="cuda")[:, None]
        model = make_model(512, "resnet", 128).cuda()
        print(f"XOR seed {SEED} fold {fold}", flush=True)
        pretrain_x(model, x[fit_rows], x[test])
        inputs = (model, x[fit_rows], y[fit_rows], x[test], y[test], penalty, old["arms"]["constant_all"])
        if early_reference is None:
            arms = compare(*inputs)
        else:
            saved, = (row for row in early_reference["runs"] if row["fold"] == fold)
            assert saved["data_sha256"] == old["data_sha256"]
            arms = continue_delayed(*inputs, saved["arms"]["task_only"][-1])
            for key in ("immediate", "equal_total", "equal_admm"):
                row = arms[key]
                print(key, row["step"], "ranks", row["truth_ranks"], "truth Z", row["truth_in_z"],
                      "heldout pair MSE delta", row["heldout"]["permute_true_pair_mse_delta"], flush=True)
        result["runs"].append(dict(fold=fold, train_rows=len(fit_rows), test_rows=len(test),
                                   data_sha256=digest(case), arms=arms))
        pending.write_text(json.dumps(result, allow_nan=False, separators=(",", ":"))+"\n", encoding="utf-8")
        publish_receipt(pending, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--continue-delayed-from", type=Path,
                        help="Validate the delayed branch against an earlier 1,024-step receipt before resuming ADMM")
    args = parser.parse_args()
    if args.out.resolve() in {path.resolve() for path in (args.reference,args.continue_delayed_from) if path is not None}:
        parser.error("Use a new output path to preserve the input receipts")
    run(args.reference, args.out, args.continue_delayed_from)
