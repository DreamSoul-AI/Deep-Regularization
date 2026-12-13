"""Compare concatenation and sum pooling in the grouped conditional flow model."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path

import torch
import numpy as np
from torch import nn

from . import admm_lr_flow_core as core
from .check_adamw_admm_lr import BASE_LR, constant
from .check_flow_fisher_init import flow_penalties, label_noise, score_model, write_json
from .ranking_seed_sweep import digest, generate_cases


CHANNELS = 32
WIDTH = 128
MERGES = ("concat", "sum")
TASKS = ("ring", "xor")


class GroupedEndpoint(nn.Module):
    def __init__(self, dimension, merge):
        super().__init__()
        if merge not in MERGES:
            raise ValueError(f"Unknown column merge: {merge}")
        self.merge = merge
        self.dimension = dimension
        self.sum_scale = math.sqrt(dimension + 1)
        self.gate = nn.Parameter(torch.ones(dimension))
        self.column_weight = nn.Parameter(torch.empty(dimension + 1, CHANNELS).uniform_(-1, 1))
        self.column_bias = nn.Parameter(torch.zeros_like(self.column_weight))
        self.time = core.load_time_embedding()

        # Draw the shared downstream layers in the same order for both arms.
        self.endpoint = nn.Sequential(
            nn.Linear((dimension + 1) * CHANNELS + 16, WIDTH), nn.SiLU(),
            nn.Linear(WIDTH, WIDTH), nn.SiLU(),
            nn.Linear(WIDTH, WIDTH), nn.SiLU(),
            nn.Linear(WIDTH, WIDTH), nn.SiLU(), nn.Linear(WIDTH, 1),
        )
        if merge == "sum":
            original = self.endpoint[0]
            self.endpoint[0] = nn.Linear(CHANNELS + 16, WIDTH)
            with torch.no_grad():
                self.endpoint[0].weight[:, :CHANNELS].copy_(original.weight[:, :CHANNELS] * self.sum_scale)
                self.endpoint[0].weight[:, CHANNELS:].copy_(original.weight[:, -16:])
                self.endpoint[0].bias.copy_(original.bias)

    def first_input(self, x, time, gate, label=None):
        if label is None:
            projected_x = x.unsqueeze(-1) * self.column_weight[:-1] + self.column_bias[:-1]
            gated = projected_x * gate[:, None]
            if self.merge == "concat":
                # Keep the label block zero throughout X-only pretraining.
                zeros = gated.new_zeros((len(x), CHANNELS))
                features = torch.cat((gated.flatten(1), zeros), dim=1)
            else:
                features = gated.sum(dim=1) / self.sum_scale
        else:
            inputs = torch.cat((x, label), dim=1)
            blocks = inputs.unsqueeze(-1) * self.column_weight + self.column_bias
            gated = blocks[:, :-1] * gate[:, None]
            if self.merge == "concat":
                features = torch.cat((gated.flatten(1), blocks[:, -1]), dim=1)
            else:
                features = (gated.sum(dim=1) + blocks[:, -1]) / self.sum_scale
        return torch.cat((features, self.time(time)), dim=1)

    def predict_from_basis(self, x, y_t, time, *, gate=None):
        scale = (time.square() + (1 - time).square()).sqrt()
        gate = self.gate if gate is None else gate
        correction = self.endpoint(self.first_input(x, time, gate, y_t / scale))
        return time * y_t / scale.square() + (1 - time) * correction / scale

    forward = predict_from_basis

    @torch.no_grad()
    def column_norm(self):
        # Norm of the first-layer response to one unit of the raw input, before its gate.
        weight = self.endpoint[0].weight
        slopes = self.column_weight[:-1]
        if self.merge == "sum":
            response = (slopes @ weight[:, :CHANNELS].T) / self.sum_scale
        else:
            blocks = weight[:, :self.dimension * CHANNELS].reshape(WIDTH, self.dimension, CHANNELS)
            response = (blocks * slopes).sum(dim=-1).T
        return response.norm(dim=1)


def pretrain_x(model, x, valid, steps):
    model.gate.requires_grad_(False)
    y_head = model.endpoint[-1]
    torch.manual_seed(30)
    model.endpoint[-1] = nn.Linear(WIDTH, model.dimension).to(x)
    optimizer = core.cuda_optimizer(model.parameters(), learning_rate=BASE_LR)
    rng = torch.Generator(device=x.device).manual_seed(71)
    validation_rng = torch.Generator(device=x.device).manual_seed(72)
    variance = x.var(unbiased=False)

    def error(target, stream):
        time = torch.rand((len(target), 1), device=x.device, generator=stream)
        noise = torch.randn(target.shape, device=x.device, generator=stream)
        noisy = torch.lerp(noise, target, time)
        std = (variance * time.square() + (1 - time).square()).sqrt()
        correction = model.endpoint(model.first_input(noisy, time, model.gate))
        prediction = variance * time * noisy / std.square() + (1 - time) * correction / std
        return (prediction - target).square().mean()

    for _ in range(steps):
        rows = torch.randint(len(x), (256,), device=x.device, generator=rng)
        loss = error(x[rows], rng)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        validation = float(error(valid, validation_rng))
        assert torch.equal(model.gate, torch.ones_like(model.gate))
    model.endpoint[-1] = y_head
    model.gate.requires_grad_(True)
    return validation


def warmup(model, x, y, valid_x, x_steps, y_steps):
    x_validation_mse = pretrain_x(model, x, valid_x, x_steps)
    optimizer = core.cuda_optimizer(model.parameters(), learning_rate=BASE_LR)
    # Apply the same inverted feature dropout to each projected X block. The Y block bypasses it.
    keep = torch.rand((y_steps, model.dimension), generator=torch.Generator().manual_seed(19)) > .5
    dropout_offset = keep.to(x) * 2 - 1
    print(f"X pretraining complete: validation MSE {x_validation_mse:.6f}", flush=True)
    core.fit_label_segment_cuda(
        model, x, y, optimizer, constant(optimizer), torch.Generator().manual_seed(17), y_steps,
        objective=core.clean_y_objective, raw_features=True,
        gate_noise=dropout_offset, relative_gate_noise=True,
    )
    return optimizer, x_validation_mse


def fit(model, x, y, valid_x, valid_y, permutation, steps, *, observe_warmup=None):
    x_steps, y_steps, admm_steps = steps
    optimizer, x_validation_mse = warmup(model, x, y, valid_x, x_steps, y_steps)
    if observe_warmup is not None:
        observe_warmup(model)
    time, noisy_y = label_noise(valid_y, seed=691, draws=4)
    warm_model = deepcopy(model.state_dict())
    warm_optimizer = deepcopy(optimizer.state_dict())

    @torch.no_grad()
    def readout():
        mse = torch.stack([
            (model(valid_x, y_t, t) - valid_y).square().mean() for y_t, t in zip(noisy_y, time)
        ]).mean().item()
        return dict(validation_mse=mse, **score_model(model, permutation))

    warmup_readout = readout()
    candidates = []
    for penalty in flow_penalties(model):
        model.load_state_dict(warm_model)
        optimizer.load_state_dict(deepcopy(warm_optimizer))
        z, _ = core.fit_label_segment_cuda(
            model, x, y, optimizer, constant(optimizer), torch.Generator().manual_seed(77),
            admm_steps, c=float(penalty), objective=core.clean_y_objective, raw_features=True,
        )
        candidates.append(dict(c=float(penalty), active_z=int(z.count_nonzero()), **readout()))
        print(f"  C={penalty:.7g} ranks={candidates[-1]['truth_ranks']} "
              f"dev MSE={candidates[-1]['validation_mse']:.5f}", flush=True)
    selected = min(range(len(candidates)), key=lambda index: candidates[index]["validation_mse"])
    return dict(x_validation_mse=x_validation_mse, warmup=warmup_readout, candidates=candidates, selected=selected,
                parameters=sum(p.numel() for p in model.parameters()))


def verify_model():
    for merge in MERGES:
        model = GroupedEndpoint(6, merge)
        x = torch.zeros(7, 6)
        x[:6] = torch.eye(6)
        time = torch.full((7, 1), .4)
        label = torch.ones(7, 1)
        stem = model.endpoint[0]
        ones = torch.ones(6)
        observed = stem(model.first_input(x, time, ones, label))
        torch.testing.assert_close((observed[:6] - observed[6]).norm(dim=1), model.column_norm())
        zeros = torch.zeros_like(ones)
        dropped = model.first_input(x, time, zeros, label)
        torch.testing.assert_close(dropped, dropped[-1].expand_as(dropped))
        assert not torch.equal(dropped, model.first_input(x, time, zeros, torch.zeros_like(label)))
        assert model(x, label, time).shape == (7, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--dimension", type=int, default=1024)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 8])
    parser.add_argument("--folds", type=int, nargs="+", choices=range(6), default=[0])
    parser.add_argument("--steps", type=int, nargs=3, default=[core.X_STEPS, core.WARMUP, core.STEPS_PER_CANDIDATE],
                        metavar=("X_PRETRAIN", "Y_WARMUP", "ADMM"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    verify_model()
    if args.check:
        print("Both group merges passed the shape, column norm and Y-bypass checks")
        return
    if args.out is None or args.dimension < 2 or min(args.steps) < 3:
        parser.error("Provide --out, at least two features, and at least three steps per stage")
    torch.cuda.set_per_process_memory_fraction(.25)
    args.out.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent
    sources = [Path(__file__), Path(core.__file__), *(here / name for name in (
        "check_adamw_admm_lr.py", "check_flow_fisher_init.py", "ranking_seed_sweep.py",
    ))]
    manifest = dict(dimension=args.dimension, seeds=args.seeds, folds=args.folds, steps=args.steps,
                    device=torch.cuda.get_device_name(), torch=str(torch.__version__), numpy=np.__version__,
                    channels=CHANNELS, width=WIDTH, lr=BASE_LR, rho=core.RHO, prox_interval=core.PROX_INTERVAL,
                    source_sha256={path.name: sha256(path.read_bytes()).hexdigest() for path in sources})
    manifest_path = args.out / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Existing result uses a different protocol or source")
    write_json(manifest_path, manifest)

    for seed in args.seeds:
        for task in TASKS:
            cases = list(generate_cases(seed, task, args.dimension))
            for fold in args.folds:
                case = cases[fold]
                order = np.random.default_rng(15).permutation(case["train"])
                train, valid = order[128:], order[:128]
                permutation = case["permutation"]
                identity = dict(task=task, seed=seed, fold=fold, training_rows=len(train), dev_rows=len(valid),
                                data_sha256=digest(case), split_sha256=digest(dict(train=train, dev=valid)))
                x = torch.as_tensor(case["x"][:, permutation], dtype=torch.float32, device="cuda")
                y = torch.as_tensor(2 * case["y"] - 1, dtype=torch.float32, device="cuda")[:, None]
                for merge in MERGES:
                    path = args.out / f"{task}-seed{seed}-fold{fold}-{merge}.json"
                    if path.exists():
                        if json.loads(path.read_text(encoding="utf-8"))["identity"] != identity:
                            raise ValueError(f"Data mismatch for {path}")
                        continue
                    torch.manual_seed(0)
                    model = GroupedEndpoint(args.dimension, merge).cuda()
                    print(f"{task} seed={seed} Fold={fold} {merge}", flush=True)
                    result = fit(model, x[train], y[train], x[valid], y[valid], permutation, args.steps)
                    write_json(path, dict(identity=identity, merge=merge, **result))
                    print(f"Selected ranks {result['candidates'][result['selected']]['truth_ranks']}", flush=True)


if __name__ == "__main__":
    main()
