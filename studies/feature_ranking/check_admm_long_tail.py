"""Resume the known no-dropout XOR Fold from its exact 6,000-step ADMM endpoint."""

import argparse
import hashlib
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


SEED, FOLD, DIM = 4, 2, 512
PROBE_SEED = 93


def state_at(model, z, dual, step, test_x, test_y, *, evaluate):
    row = measure(model, z, WARMUP + step)
    row.update(admm_steps=step, truth_gates=model.gate[:2].detach().tolist(),
               truth_A=model.column_norm()[:2].tolist(), truth_z=z[:2].tolist(), truth_u=dual[:2].tolist())
    if evaluate:
        row["heldout"] = probe(model, test_x, test_y, PROBE_SEED)
    else:
        row.pop("scores")
    return row


def run(reference_path, out, *, dropout_control):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.14)
    archived = json.loads(reference_path.read_text(encoding="utf-8"))
    saved, = (row for row in archived["runs"] if (row["task"], row["seed"], row["fold"]) == ("xor", SEED, FOLD))
    reference = saved["arms"]["constant_all"]
    case = list(generate_cases(SEED, "xor", DIM))[FOLD]
    assert digest(case) == saved["data_sha256"]
    rows = np.random.default_rng(15).permutation(case["train"])[128:]
    x = torch.as_tensor(case["x"], dtype=torch.float32, device="cuda")
    y = torch.as_tensor(2 * case["y"] - 1, dtype=torch.float32, device="cuda")[:, None]
    fit_x, fit_y, test_x, test_y = x[rows], y[rows], x[case["test"]], y[case["test"]]
    penalty = archived["C"]["xor"]
    root = Path(__file__).resolve().parent
    meta = dict(task="xor", seed=SEED, fold=FOLD, dimension=DIM, data_sha256=saved["data_sha256"],
                train_rows=len(rows), test_rows=len(test_x), x_steps=X_STEPS, y_warmup_steps=WARMUP,
                C=penalty, rho=RHO, lr=BASE_LR, prox_interval=PROX_INTERVAL, torch=str(torch.__version__),
                device=torch.cuda.get_device_name(),
                source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (
                    Path(__file__), root / "admm_lr_flow_core.py", root / "check_adamw_admm_lr.py", reference_path)})
    out.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out / "no-dropout-step6000.pt"
    model = make_model(DIM, "resnet", 128).cuda()
    optimizer = cuda_optimizer(model.parameters(), learning_rate=BASE_LR)
    schedule = constant(optimizer)
    rng = torch.Generator().manual_seed(17)

    def snapshot():
        return dict(model=model.state_dict(), optimizer=optimizer.state_dict(), schedule=schedule.state_dict(),
                    rng=rng.get_state())

    def restore(state):
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        rng.set_state(state["rng"].cpu())
        assert abs(float(optimizer.param_groups[0]["lr"]) - BASE_LR) < 1e-9

    def write_result(name, contents):
        path = out / f"{name}.json"
        temporary = path.with_suffix(".partial")
        temporary.write_text(json.dumps(contents, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
        publish_receipt(temporary, path)

    if not checkpoint_path.exists():
        pretrain_x(model, fit_x, test_x)
        fit_label_segment_cuda(model, fit_x, fit_y, optimizer, schedule, rng, WARMUP, objective=clean_y_objective)
        assert measure(model, model.gate, WARMUP)["scores"] == reference["warmup"]["scores"]
        warmup_path = out / "no-dropout-warmup.pt"
        torch.save(dict(meta=meta, **snapshot()), warmup_path.with_suffix(".partial"))
        publish_receipt(warmup_path.with_suffix(".partial"), warmup_path)
        z, dual = fit_label_segment_cuda(model, fit_x, fit_y, optimizer, schedule, rng, STEPS_PER_CANDIDATE,
                                        penalty, objective=clean_y_objective)
        boundary = state_at(model, z, dual, STEPS_PER_CANDIDATE, test_x, test_y, evaluate=True)
        for key in ("scores", "truth_ranks", "truth_gates", "truth_z", "active_z", "truth_in_z", "heldout"):
            assert boundary[key] == reference["history"][-1][key], key
        torch.save(dict(meta=meta, z=z, dual=dual, boundary=boundary, **snapshot()), checkpoint_path.with_suffix(".partial"))
        publish_receipt(checkpoint_path.with_suffix(".partial"), checkpoint_path)
    saved_state = torch.load(checkpoint_path, map_location="cuda", weights_only=True)
    assert saved_state["meta"] == meta
    restore(saved_state)
    assert state_at(model, saved_state["z"], saved_state["dual"], STEPS_PER_CANDIDATE,
                    test_x, test_y, evaluate=True) == saved_state["boundary"]

    def observe_segment(start):
        history = []

        def observe(step, z, dual, previous_z, previous_dual):
            row = state_at(model, z, dual, start + step, test_x, test_y,
                           evaluate=step in (1024, 2048, 4096, STEPS_PER_CANDIDATE))
            assert abs(float(optimizer.param_groups[0]["lr"]) - BASE_LR) < 1e-9
            history.append(row)
            if "heldout" in row:
                print(f"ADMM step {row['admm_steps']}: ranks {row['truth_ranks']}, Z {row['truth_in_z']}", flush=True)

        return history, observe

    history, observe = observe_segment(STEPS_PER_CANDIDATE)
    fit_label_segment_cuda(model, fit_x, fit_y, optimizer, schedule, rng, STEPS_PER_CANDIDATE, penalty,
                           objective=clean_y_objective, initial_aux=(saved_state["z"], saved_state["dual"]),
                           observe=observe, observe_updates=True)
    write_result("long-tail", dict(**meta, boundary=saved_state["boundary"], history=history))

    if dropout_control:
        warmup = torch.load(out / "no-dropout-warmup.pt", map_location="cuda", weights_only=True)
        assert warmup["meta"] == meta
        restore(warmup)
        assert measure(model, model.gate, WARMUP)["scores"] == reference["warmup"]["scores"]
        history, observe = observe_segment(0)
        fit_label_segment_cuda(model, fit_x, fit_y, optimizer, schedule, rng, STEPS_PER_CANDIDATE, penalty,
                               objective=clean_y_objective, feature_dropout=.5,
                               dropout_rng=torch.Generator().manual_seed(19), observe=observe, observe_updates=True)
        write_result("dropout-in-admm", dict(**meta, warmup_feature_dropout=0., admm_feature_dropout=.5,
                                             baseline=saved_state["boundary"], history=history))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dropout-control", action="store_true")
    args = parser.parse_args()
    run(args.reference, args.out, dropout_control=args.dropout_control)
