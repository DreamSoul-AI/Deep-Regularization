"""Prepare or run the paired 0-versus-1,500-step X-pretraining comparison."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
import numpy as np

from .admm_lr_flow_core import PROX_INTERVAL, RHO, STEPS_PER_CANDIDATE, WARMUP, X_STEPS, ConditionalLabelEndpoint
from .check_adamw_admm_lr import BASE_LR, publish_receipt
from .compare_flow_backbones import SEEDS, WIDTH
from .ranking_seed_sweep import digest, generate_cases
from .replay_flow_rankings import DIMENSION, FOLDS, TASKS, fit_resnet_dropout
from .report_flow_ranking_replay import read, verify_endpoint, write_report


RECIPES = {"mlp_50": "MLP, 1,500 steps of X pretraining", "mlp_50_no_x": "MLP, no X pretraining"}
IDENTITY = ("task", "seed", "fold", "data_sha256", "split_sha256", "train_rows", "dev_rows", "test_rows")


def configuration(reference_path):
    reference = read(reference_path)
    original = reference["manifests"]["matched"]
    protocol = dict(seeds=list(SEEDS), folds=list(FOLDS), tasks=list(TASKS), dimension=DIMENSION, width=WIDTH,
                    x_steps=X_STEPS, y_warmup_steps=WARMUP, y_admm_steps=STEPS_PER_CANDIDATE, y_lr=BASE_LR,
                    warmup_dropout_rates=[0., .5], admm_dropout=0., rho=RHO, prox_interval=PROX_INTERVAL,
                    torch=str(torch.__version__), numpy=np.__version__)
    for key, value in protocol.items():
        assert original[key] == value, key
    here = Path(__file__).resolve().parent
    shared = ("admm_lr_flow_core.py", "check_adamw_admm_lr.py", "ranking_seed_sweep.py")
    sources = [here / name for name in (*shared, "replay_flow_rankings.py", "compare_flow_backbones.py")]
    sources.extend((Path(__file__), Path("src/deep_regularization/feature_selection.py"),
                    Path("src/deep_regularization/feature_selection_data.py")))
    hashes = {path.name: sha256(path.read_bytes()).hexdigest() for path in sources}
    for name in shared:
        assert hashes[name] == original["hashes"][name], name

    rows = [row for row in reference["rows"] if row["recipe"] == "mlp_50"]
    indexed = {(row["task"], row["seed"], row["fold"]): row for row in rows}
    expected = {(task, seed, fold) for task in TASKS for seed in SEEDS for fold in FOLDS}
    assert set(indexed) == expected and len(rows) == len(indexed)
    jobs = []
    for task in TASKS:
        for seed in SEEDS:
            cases = list(generate_cases(seed, task, DIMENSION))
            for fold, case in enumerate(cases):
                row = indexed[task, seed, fold]
                order = np.random.default_rng(15).permutation(case["train"])
                train, dev, test = order[128:], order[:128], case["test"]
                split_hash = digest(dict(fit=np.sort(train), dev=np.sort(dev), test=test))
                assert digest(case) == row["data_sha256"] and split_hash == row["split_sha256"]
                assert (len(train), len(dev), len(test)) == tuple(row[key] for key in IDENTITY[-3:])
                point = verify_endpoint({"final": row})
                assert sorted(point["truth_ranks"]) == [1, 2] and all(point["truth_in_z"])
                jobs.append((row, case, train))
    manifest = dict(**protocol, device=original["device"], C=original["C"],
                    experiment_x_steps=0, y_warmup_feature_dropout=.5, model_seed=0,
                    y_warmup_trainable="all", admm_trainable="all", cpu_threads=1,
                    reference_sha256=sha256(reference_path.read_bytes()).hexdigest(), hashes=hashes,
                    pairs=[{key: row[key] for key in IDENTITY} for row, _, _ in jobs])
    return manifest, jobs


def new_model():
    torch.manual_seed(0)
    return ConditionalLabelEndpoint(DIMENSION, hidden_width=WIDTH)


def write_json(path, value):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    publish_receipt(temporary, path)


def run(out, manifest, jobs, *, plot):
    assert torch.cuda.get_device_name() == manifest["device"]
    torch.cuda.set_per_process_memory_fraction(.14)
    rows = []
    for baseline, case, train in jobs:
        task, seed, fold = (baseline[key] for key in ("task", "seed", "fold"))
        identity = {key: baseline[key] for key in IDENTITY}
        path = out / f"{task}-seed{seed}-fold{fold}.json"
        c = manifest["C"][task]
        if path.exists():
            receipt = read(path)
            assert {key: receipt[key] for key in IDENTITY} == identity and receipt["C"] == c
            arm = receipt["arm"]
        else:
            x = torch.as_tensor(case["x"][train], dtype=torch.float32, device="cuda")
            y = torch.as_tensor(2 * case["y"][train] - 1, dtype=torch.float32, device="cuda")[:, None]
            arm = fit_resnet_dropout(new_model().cuda(), x, y, c, probability=.5)
            write_json(path, dict(**identity, C=c, arm=arm))
        assert arm["warmup"]["step"] == WARMUP and arm["final"]["step"] == WARMUP + STEPS_PER_CANDIDATE
        point = verify_endpoint(arm)
        hits = sum(rank <= 2 for rank in point["truth_ranks"])
        both_in_z = all(point["truth_in_z"])
        rows.extend((baseline, dict(**identity, recipe="mlp_50_no_x", hits=hits, both_ranked=hits == 2,
                                   both_in_z=both_in_z, exact_z=point["active_z"] == 2 and both_in_z,
                                   warmup_truth_ranks=arm["warmup"]["truth_ranks"], **point)))
        print(task, f"seed={seed} Fold {fold}", point["truth_ranks"], flush=True)
    write_report(out / "report", dict(x_pretraining=manifest), rows, SEEDS, FOLDS, RECIPES, plot=plot)


def main(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    manifest, jobs = configuration(args.reference)
    readiness = args.out / "plan.json"
    if args.run:
        if not readiness.is_file() or read(readiness) != manifest:
            raise ValueError("Prepare the current configuration in this output directory before training")
        run(args.out, manifest, jobs, plot=args.plot)
        return
    model = new_model()
    assert torch.equal(model.gate, torch.ones_like(model.gate))
    with torch.inference_mode():
        _, case, train = jobs[0]
        x = torch.as_tensor(case["x"][train[:2]], dtype=torch.float32)
        output = model(x, torch.zeros(2, 1), torch.tensor([[0.], [.5]]))
        assert output.shape == (2, 1) and torch.isfinite(output).all()
    assert not torch.cuda.is_initialized()
    if readiness.exists() and read(readiness) != manifest:
        raise ValueError("Use a new output directory for the changed configuration")
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(readiness, manifest)
    print(f"CPU checks passed: {len(jobs)} pairs, prior Top-2 and Z verified, CUDA not initialized.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run", action="store_true", help="Run GPU training after CPU preparation")
    parser.add_argument("--plot", action="store_true", help="Render the report after training completes")
    main(parser.parse_args())
