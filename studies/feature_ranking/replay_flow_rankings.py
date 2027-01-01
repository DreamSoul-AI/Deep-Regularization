"""Replay fixed 512-feature conditional-Y recipes on the same six Fold splits."""

import argparse
import csv
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

# Load PyTorch's native runtime first on the project's Windows environment.
import torch
import numpy as np

from .admm_lr_flow_core import (
    STEPS_PER_CANDIDATE, WARMUP, clean_y_objective, cuda_optimizer,
    fit_label_segment_cuda, make_model, measure, pretrain_x,
)
from .check_adamw_admm_lr import BASE_LR, constant, fit, publish_receipt
from .ranking_seed_sweep import digest, generate_cases


TASKS = ("xor", "ring")
SEEDS = (4, 5)
FOLDS = tuple(range(6))
DIMENSION = 512


def fit_resnet_dropout(model, x, y, penalty, *, probability, extend=False, warmup_gate_only=False):
    optimizer = cuda_optimizer(model.parameters(), learning_rate=BASE_LR)
    schedule = constant(optimizer)
    paths = torch.Generator().manual_seed(17)
    masks = torch.Generator().manual_seed(19)
    frozen = []
    if warmup_gate_only:
        assert model.gate.requires_grad
        frozen = [(param, param.detach().clone()) for param in model.parameters()
                  if param is not model.gate and param.requires_grad]
        gate_before = model.gate.detach().clone()
        for param, _ in frozen:
            param.requires_grad_(False)
    try:
        fit_label_segment_cuda(model, x, y, optimizer, schedule, paths, WARMUP, objective=clean_y_objective,
                               feature_dropout=probability, dropout_rng=masks)
    finally:
        for param, _ in frozen:
            param.requires_grad_(True)
    warmup = measure(model, model.gate, WARMUP)
    if warmup_gate_only:
        assert all(torch.equal(param, before) for param, before in frozen)
        assert len(optimizer.state) == 1 and model.gate in optimizer.state
        assert not torch.equal(model.gate, gate_before)
        warmup.update(frozen_weights_equal=True, updated_parameter_tensors=len(optimizer.state),
                      truth_gates=model.gate[:2].detach().tolist(),
                      max_gate_change=(model.gate.detach() - gate_before).abs().max().item())
    z, dual = fit_label_segment_cuda(model, x, y, optimizer, schedule, paths, STEPS_PER_CANDIDATE, penalty,
                                    objective=clean_y_objective)
    result = dict(warmup=warmup, final=measure(model, z, WARMUP + STEPS_PER_CANDIDATE))
    if warmup_gate_only:
        assert all(param in optimizer.state for param, _ in frozen)
        assert any(not torch.equal(param, before) for param, before in frozen)
        result["final"]["updated_parameter_tensors"] = len(optimizer.state)
    if extend:
        z, _ = fit_label_segment_cuda(model, x, y, optimizer, schedule, paths, STEPS_PER_CANDIDATE, penalty,
                                     objective=clean_y_objective, initial_aux=(z, dual))
        result["extended"] = dict(final=measure(model, z, WARMUP + 2 * STEPS_PER_CANDIDATE))
    return result


def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    uses_cuda = args.lane != "compact"
    if uses_cuda:
        torch.cuda.set_per_process_memory_fraction(.14)
    else:
        torch.use_deterministic_algorithms(True)
    sys.path.insert(0, str(args.legacy.resolve()))
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    with args.archive.open(encoding="utf-8", newline="") as stream:
        archived = {(row["task"], int(row["seed"]), int(row["fold"])): row
                    for row in csv.DictReader(stream) if row["method"] == "ADMM linear"}
    files = [Path(__file__), Path(__file__).with_name("check_adamw_admm_lr.py"),
             Path(__file__).with_name("admm_lr_flow_core.py"), Path(__file__).with_name("ranking_seed_sweep.py"),
             Path("src/deep_regularization/feature_selection.py"),
             Path("src/deep_regularization/feature_selection_data.py"), args.reference, args.archive]
    if uses_cuda:
        from run_wide_recipe_bridge import fit as fit_wide

        files.extend(args.legacy / name for name in ("run_wide_recipe_bridge.py", "y_diffusion_cuda.py",
                                                     "diffuse_y_given_x.py", "check_basis32_tracking.py",
                                                     "compare_endpoint_admm.py", "rank_128.py"))
    else:
        from compare_legacy_xor_flow import CONFIG, fit as fit_compact

        files.extend(args.legacy / name for name in ("compare_legacy_xor_flow.py", "run.py"))
    required_cases = {(task, seed, fold) for task in TASKS for seed in args.seeds for fold in FOLDS}
    if required_cases - archived.keys():
        raise ValueError(f"Missing frozen experiment inputs: {sorted(required_cases - archived.keys())}")
    manifest = dict(lane=args.lane, seeds=list(args.seeds), folds=list(FOLDS), dimension=DIMENSION,
                    torch=torch.__version__, python=sys.version.split()[0], numpy=np.__version__,
                    device=torch.cuda.get_device_name() if uses_cuda else "CPU", cpu_threads=1,
                    C=reference["C"], hashes={path.name: sha256(path.read_bytes()).hexdigest() for path in files})
    if args.lane == "dropout50":
        manifest["warmup_feature_dropout"] = .5
        manifest["admm_feature_dropout"] = 0.
    if args.lane == "expanded":
        manifest.update(resnet_warmup_dropout=.5, mlp_warmup_dropout=.6, admm_feature_dropout=0.,
                        continuation_steps=STEPS_PER_CANDIDATE)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Output directory contains a different experiment configuration")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    for seed in args.seeds:
        cases = {task: list(generate_cases(seed, task, DIMENSION)) for task in TASKS}
        for fold in FOLDS:
            paths = {task: args.out / f"{task}-seed{seed}-fold{fold}.json" for task in TASKS}
            if all(path.exists() for path in paths.values()):
                continue
            anchor = cases["xor"][fold]
            for key in ("x", "train", "test", "permutation"):
                np.testing.assert_array_equal(anchor[key], cases["ring"][fold][key])
            order = np.random.default_rng(15).permutation(anchor["train"])
            train, dev, test = order[128:], order[:128], anchor["test"]
            assert len(train) + len(dev) + len(test) == 1000
            assert len(np.unique(np.concatenate((train, dev, test)))) == 1000
            split_hash = digest(dict(fit=np.sort(train), dev=np.sort(dev), test=test))
            if uses_cuda:
                x = torch.as_tensor(anchor["x"], dtype=torch.float32, device="cuda")
                pretrained = make_model(DIMENSION, "resnet", 128).cuda()
                pretrain_x(pretrained, x[train], x[test])
            for task, path in paths.items():
                if path.exists():
                    continue
                started = perf_counter()
                case = cases[task][fold]
                saved = archived[task, seed, fold]
                assert digest(case) == saved["data_sha256"]
                if uses_cuda:
                    y = torch.as_tensor(2 * case["y"] - 1, dtype=torch.float32, device="cuda")[:, None]
                    penalty = reference["C"][task]
                    if args.lane == "expanded":
                        resnet = make_model(DIMENSION, "resnet", 128).cuda()
                        resnet.load_state_dict(pretrained.state_dict())
                        no_dropout = fit_resnet_dropout(resnet, x[train], y[train], penalty,
                                                       probability=0., extend=True)
                        long_tail = no_dropout.pop("extended")
                        resnet.load_state_dict(pretrained.state_dict())
                        arms = dict(constant_all=no_dropout, resnet_extended=long_tail,
                                    resnet_warmup_dropout50=fit_resnet_dropout(resnet, x[train], y[train], penalty,
                                                                              probability=.5),
                                    wide_warmup_dropout=fit_wide(x[train], y[train], penalty, linear_spatial=False,
                                                                  feature_dropout=.6, post_warmup_dropout=0.))
                    elif args.lane == "dropout50":
                        resnet = make_model(DIMENSION, "resnet", 128).cuda()
                        resnet.load_state_dict(pretrained.state_dict())
                        arms = {"resnet_warmup_dropout50": fit_resnet_dropout(resnet, x[train], y[train], penalty,
                                                                             probability=.5),
                                "mlp_warmup_dropout50": fit_wide(x[train], y[train], penalty, linear_spatial=False,
                                                                feature_dropout=.5, post_warmup_dropout=0.)}
                    else:
                        arms = fit(pretrained.state_dict(), x[train], y[train], x[test], y[test], penalty,
                                   confirm_constant=True)
                        arms["wide_warmup_dropout"] = fit_wide(x[train], y[train], penalty, linear_spatial=False,
                                                              feature_dropout=.6, post_warmup_dropout=0.)
                else:
                    penalty = float(saved["strength"])
                    config = replace(CONFIG, penalty=penalty, warmup_epochs=420, epochs=800)
                    perm = case["permutation"]
                    rows = np.sort(train)
                    arm = fit_compact(case["x"][rows][:, perm], torch.from_numpy(case["y"][rows]), perm,
                                      config, flow=True, track_during_warmup=True)
                    arm["final"] = arm["trace"][-1]
                    arms = {"raw_delayed_threshold": arm}
                row = dict(task=task, seed=seed, fold=fold, data_sha256=digest(case), split_sha256=split_hash,
                           train_rows=len(train), dev_rows=len(dev), test_rows=len(test), C=penalty,
                           seconds=perf_counter() - started, arms=arms)
                temporary = path.with_suffix(".partial")
                temporary.write_text(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
                publish_receipt(temporary, path)
                results = {name: (arm["history"][-1] if "history" in arm else arm["final"])["truth_ranks"]
                           for name, arm in arms.items()}
                print(f"{task} seed={seed} Fold {fold}: {results} ({row['seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lane", choices=("wide", "compact", "dropout50", "expanded"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    for argument in ("legacy", "reference", "archive", "out"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Data seeds must be distinct")
    run(args)
