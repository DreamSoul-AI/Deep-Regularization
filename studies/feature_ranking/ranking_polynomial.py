"""Compare polynomial feature rankings on recorded 512-D XOR and Ring folds."""

import argparse
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from torch.nn import functional as F
import numpy as np

from .summarize_ranking_penalty_sweep import load, readout
from .train_ranking_penalty_sweep import sha256, write_json
from src.deep_regularization.effective_gate import EffectiveGateMLP, fit_effective_gate


def linear_forward(model, inputs):
    return model.layers(model.linear(inputs * model.gate))


def first_layer_with_cross(model, inputs):
    gated = inputs * model.gate
    weight = model.linear.weight
    linear = F.linear(gated, weight)
    square = F.linear((inputs.square() - model.square_mean) * model.gate, model.square_weight)
    # Remove the diagonal of the complete square and count each distinct pair once.
    cross = 0.5 * (linear.square() - F.linear(gated.square(), weight.square()))
    return linear + model.linear.bias + square + cross


def cross_forward(model, inputs):
    return model.layers(first_layer_with_cross(model, inputs))


def parent_scores(channel_scores):
    """Rank an original variable by its last surviving linear or square term."""
    linear, square = np.split(channel_scores, 2)
    return np.maximum(linear, square)


def lasso_path(train_x, train_y, basis):
    from lassonet import LassoNetClassifier
    from .ranking_lassonet_path import NATIVE, SEED

    x = (train_x - train_x.mean(0)) / (train_x.std(0) + 1e-8)
    # Match the gate reconstruction's square-of-standardized, center-only basis.
    if basis == "square":
        squared = x**2
        x = np.column_stack((x, squared - squared.mean(0)))
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    model = LassoNetClassifier(**NATIVE, device="cpu", random_state=SEED, torch_seed=SEED)
    history = model.path(x, train_y)
    channel_scores = model.feature_importances_.numpy()
    if history[-1].selected.any() or not np.isfinite(channel_scores).all():
        raise RuntimeError("Incomplete native path: at least one feature has no exit value")
    score = parent_scores(channel_scores) if basis == "square" else channel_scores
    path = [dict(penalty=h.lambda_, active=int(h.selected.sum()), val_loss=h.val_loss) for h in history]
    if not all(np.isfinite(row["val_loss"]) for row in path):
        raise RuntimeError("Non-finite validation loss on LassoNet path")
    return score, channel_scores, path


def gate_readouts(state):
    weights = state["model"]
    gate = weights["gate"].abs()
    amplitude = torch.cat((weights["linear.weight"], weights["square_weight"])).norm(dim=0)
    return dict(gate=gate.numpy(), effective=(gate * amplitude).numpy())


@torch.no_grad()
def cross_readouts(state, inputs):
    weights = state["model"]
    linear = weights["linear.weight"] * weights["gate"]
    squared = weights["square_weight"] * weights["gate"]
    linear_norm = linear.norm(dim=0)
    square_norm = squared.norm(dim=0)
    linear_squared = linear.square()
    pair_squared = linear_squared.T @ linear_squared
    pair_squared.fill_diagonal_(0)
    pair_norms = pair_squared.sqrt()

    standardized = (inputs - state["mean"].numpy()) / state["std"].numpy()
    x = torch.as_tensor(standardized, dtype=linear.dtype)
    all_linear = F.linear(x, linear)
    centered_square = x.square() - weights["square_mean"]
    deletion_energy = torch.empty_like(linear_norm)
    for start in range(0, x.shape[1], 32):
        columns = slice(start, start + 32)
        own_linear = x[:, columns, None] * linear.T[columns]
        own_square = centered_square[:, columns, None] * squared.T[columns]
        deleted = own_linear + own_square + own_linear * (all_linear[:, None, :] - own_linear)
        deletion_energy[columns] = deleted.square().sum(dim=-1).mean(dim=0)

    # Retain the standard effective-gate readout alongside the four cross-aware readouts.
    return dict(
        parent_share=(linear_norm + square_norm + 0.5 * pair_norms.sum(dim=1)).numpy(),
        parent_max=torch.maximum(torch.maximum(linear_norm, square_norm), pair_norms.amax(dim=1)).numpy(),
        parent_l2=(linear_norm.square() + square_norm.square() + pair_squared.sum(dim=1)).sqrt().numpy(),
        deletion_rms=deletion_energy.sqrt().numpy(),
    )


def fit_gate(inputs, targets, basis, reference, checkpoint):
    if basis == "square":
        return reference

    forward = linear_forward if basis == "linear" else cross_forward
    with patch.object(EffectiveGateMLP, "forward", forward):
        _, state = fit_effective_gate(inputs, targets)
    assert state["config"] == reference["config"]
    assert all(torch.equal(state["initial"][key], value) for key, value in reference["initial"].items())
    if basis == "linear":
        assert not state["model"]["square_weight"].any()
    torch.save(state, checkpoint)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--square-gate", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=("gate", "lassonet"), required=True)
    parser.add_argument("--task", choices=("xor", "ring"), default="ring")
    parser.add_argument("--basis", choices=("linear", "square", "cross"), required=True,
                        help="square adds centered squares; cross also adds distinct pairs for Gate")
    parser.add_argument("--fold", type=int, choices=range(6), required=True)
    args = parser.parse_args()
    if args.method == "gate" and args.square_gate is None:
        parser.error("--square-gate is required for the paired Gate controls")
    if args.method == "lassonet" and args.basis == "cross":
        parser.error("The LassoNet comparison covers linear and square inputs")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=True)
    name = f"{args.task}-fold{args.fold}"
    case_path = args.cases / f"{name}.npz"
    output = args.output / f"{args.method}-{args.basis}-{name}.json"
    identity = dict(method=args.method, task=args.task, basis=args.basis, fold=args.fold, case_sha256=sha256(case_path),
                    runner_sha256=sha256(Path(__file__)), device="cpu", torch=torch.__version__,
                    numpy=np.__version__)
    if args.method == "gate":
        reference_path = args.square_gate / f"{name}.pt"
        identity["reference_sha256"] = sha256(reference_path)
    else:
        identity["lassonet"] = version("lassonet")
    if output.exists():
        saved = load(output)
        if any(saved.get(key) != value for key, value in identity.items()):
            raise ValueError(f"Previous run has a different configuration: {output}")
        return

    start = perf_counter()
    with np.load(case_path, allow_pickle=False) as case:
        train = case["train"]
        inputs, permutation = case["x"], case["permutation"]
        # The gate checkpoint was standardized from C-order after column permutation.
        x = inputs[:, permutation][train] if args.method == "gate" else inputs[train][:, permutation]
        y, support = case["y"][train], case["support"]
    if x.shape[1] != 512 or len(support) != 2:
        raise ValueError("Require the recorded 512-feature, two-signal benchmark")
    if args.method == "lassonet":
        score, channels, path = lasso_path(x, y, args.basis)
        result = dict(rankings={"path": readout(score, support)}, scores=score.tolist(),
                      channel_scores=channels.tolist(), path=path)
    else:
        reference = torch.load(reference_path, map_location="cpu", weights_only=True)
        checkpoint = reference_path if args.basis == "square" else output.with_suffix(".pt")
        state = fit_gate(x, y, args.basis, reference, checkpoint)
        np.testing.assert_array_equal(state["mean"].numpy(), x.mean(0))
        np.testing.assert_array_equal(state["std"].numpy(), x.std(0) + 1e-8)
        ranking = gate_readouts(state)
        if args.basis == "cross":
            ranking.update(cross_readouts(state, x))
        result = dict(rankings={key: readout(score, support) for key, score in ranking.items()},
                      scores={key: score.tolist() for key, score in ranking.items()},
                      checkpoint_sha256=sha256(checkpoint), config=state["config"])
    write_json(output, dict(**identity, support=support.tolist(), seconds=perf_counter() - start, **result))
    print(args.method, name, args.basis, result["rankings"], flush=True)


if __name__ == "__main__":
    main()
