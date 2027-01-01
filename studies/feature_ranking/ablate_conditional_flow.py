"""Screen training stages, feature dropout, gate, ADMM and input encoding."""

import argparse
import csv
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import torch
import numpy as np
from torch import nn

from .admm_lr_flow_core import (
    STEPS_PER_CANDIDATE, WARMUP, X_STEPS, ConditionalLabelEndpoint, clean_y_objective, cuda_optimizer,
    fit_label_segment_cuda, measure, pretrain_x,
)
from .check_adamw_admm_lr import BASE_LR, constant, publish_receipt
from .check_flow_x_pretraining import IDENTITY
from .ranking_seed_sweep import digest, generate_cases
from .report_flow_ranking_replay import plot_hits, read, verify_endpoint


@dataclass(frozen=True)
class Recipe:
    x_pretrain: bool = True
    y_warmup: bool = True
    dropout: float = .5
    admm: bool = True
    gate: bool = True
    channels: int = 32


RECIPES = {
    "plain": Recipe(False, False, 0., False, False),
    "gate": Recipe(False, False, 0., False),
    "direct_admm": Recipe(False, False, 0.),
    "warmup_only": Recipe(False, True, 0.),
    "x_without_y_warmup": Recipe(True, False, 0.),
    "full_no_admm": Recipe(admm=False),
    "full_no_gate_or_admm": Recipe(admm=False, gate=False),
    "spatial8": Recipe(channels=8),
    "raw1": Recipe(channels=1),
}
ARCHIVED = {"full": "mlp_50", "no_x": "mlp_50_no_x", "no_dropout": "mlp_0"}
LABELS = {
    "full": "Full recipe, 32 channels",
    "no_x": "Full recipe without X pretraining",
    "no_dropout": "Full recipe without feature dropout",
    "plain": "Direct Flow Matching",
    "gate": "Direct Flow Matching + gate",
    "direct_admm": "Direct Flow Matching + gate + ADMM",
    "warmup_only": "Y warm-up, no X pretraining or dropout",
    "x_without_y_warmup": "X pretraining, direct Y + ADMM",
    "full_no_admm": "Full recipe without ADMM",
    "full_no_gate_or_admm": "Full recipe without gate or ADMM",
    "spatial8": "Full recipe, 8 spatial channels",
    "raw1": "Full recipe, raw scalar input",
}


class CompactEndpoint(ConditionalLabelEndpoint):
    def __init__(self, dimension, width, channels):
        super().__init__(dimension, hidden_width=width)
        self.channels = channels
        self.register_buffer("time_knots", torch.tensor([0., 1/3, 2/3, 1.]))
        self.basis32 = self.compact_basis
        self.endpoint[0] = nn.Linear(dimension * channels + 17, width)

    def compact_basis(self, x, time):
        if self.channels == 1:
            return x.unsqueeze(-1)
        knots = x.new_tensor([-2.5, -1.5, -.65, 0., .65, 1.5, 2.5])
        gaussian = (-(x.unsqueeze(-1) - knots).square() / .65).exp()
        return torch.cat((gaussian, x.unsqueeze(-1)), dim=-1)

    def predict_from_basis(self, basis, y_t, time, *, gate=None):
        if basis.ndim == 2:
            basis = basis.unsqueeze(-1)
        elif basis.shape[-1] == 32:
            # The CUDA loop caches the outer product. Sum out time to recover the masked spatial bank.
            total = (-(time - self.time_knots).square() / .10).exp().sum(dim=-1).reshape(-1, 1, 1)
            basis = basis.unflatten(-1, (8, 4)).sum(dim=-1) / total
        return super().predict_from_basis(basis, y_t, time, gate=gate)

    def column_norm(self):
        projection = self.endpoint[0].weight[:, :self.dimension * self.channels]
        return projection.detach().reshape(-1, self.dimension, self.channels).norm(dim=(0, 2))


def new_model(dimension, width, channels):
    torch.manual_seed(0)
    if channels == 32:
        return ConditionalLabelEndpoint(dimension, hidden_width=width)
    return CompactEndpoint(dimension, width, channels)


def fit(model, x, y, c, recipe):
    model.zero_grad(set_to_none=True)
    model.gate.requires_grad_(recipe.gate)
    optimizer = cuda_optimizer(model.parameters(), learning_rate=BASE_LR)
    schedule = constant(optimizer)
    paths = torch.Generator().manual_seed(17)
    options = dict(objective=clean_y_objective, raw_features=recipe.channels == 1)
    if recipe.y_warmup:
        fit_label_segment_cuda(model, x, y, optimizer, schedule, paths, WARMUP, **options,
                               feature_dropout=recipe.dropout, dropout_rng=torch.Generator().manual_seed(19))
    warmup = measure(model, model.gate, WARMUP) if recipe.y_warmup else None
    steps = STEPS_PER_CANDIDATE if recipe.y_warmup else WARMUP + STEPS_PER_CANDIDATE
    z, _ = fit_label_segment_cuda(model, x, y, optimizer, schedule, paths, steps,
                                 c if recipe.admm else 0., **options)
    if not recipe.gate:
        assert torch.equal(model.gate, torch.ones_like(model.gate)) and model.gate not in optimizer.state
    return dict(warmup=warmup, final=measure(model, z, WARMUP + STEPS_PER_CANDIDATE),
                parameters=sum(param.numel() for param in model.parameters() if param.requires_grad))


def report(out, manifest, rows):
    groups = []
    tasks = ("xor", "ring")
    for name in LABELS:
        for task in tasks:
            subset = [row for row in rows if row["recipe"] == name and row["task"] == task]
            assert len(subset) == len(manifest["folds"]) * len(manifest["seeds"])
            measured_z = [r for r in subset if r["active_z"] is not None]
            groups.append(dict(recipe=name, task=task, folds=len(subset),
                               both_ranked=sum(r["hits"] == 2 for r in subset),
                               recall_at_2=sum(r["hits"] for r in subset) / (2 * len(subset)),
                               both_in_z=sum(all(r["truth_in_z"]) for r in measured_z) if measured_z else None,
                               median_active_z=median(r["active_z"] for r in measured_z) if measured_z else None))
    for filename, records in (("folds.csv", rows), ("metrics.csv", groups)):
        fields = list(dict.fromkeys(k for row in records for k in row if k != "scores"))
        with (out / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(records)
    (out / "summary.json").write_text(json.dumps(dict(manifest=manifest, groups=groups, rows=rows),
                                                  separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    plot_hits(out, rows, manifest["seeds"], manifest["folds"], LABELS)
    for group in groups:
        print(group, flush=True)


def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.14)
    matched, paired = read(args.matched), read(args.x_pretraining)
    protocol = matched["manifests"]["matched"]
    assert protocol["device"] == torch.cuda.get_device_name() and protocol["torch"] == str(torch.__version__)
    reference = {
        (name, r["task"], r["seed"], r["fold"]): r
        for name, recipe in ARCHIVED.items() for r in (paired if name == "no_x" else matched)["rows"]
        if r["recipe"] == recipe
    }
    active = tuple(name for name in RECIPES if args.arm is None or name in args.arm)
    manifest = dict(seeds=protocol["seeds"], folds=args.folds, protocol=protocol,
                    recipes={name: asdict(recipe) for name, recipe in RECIPES.items()}, archived=ARCHIVED,
                    sources={p.name: sha256(p.read_bytes()).hexdigest() for p in (Path(__file__), args.matched)},
                    x_reference_sha256=sha256(args.x_pretraining.read_bytes()).hexdigest())
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "manifest.json").exists():
        assert read(args.out / "manifest.json") == manifest
    else:
        (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    rows = []
    for seed in manifest["seeds"]:
        cases = {task: list(generate_cases(seed, task, protocol["dimension"])) for task in protocol["tasks"]}
        for fold in args.folds:
            anchor = cases["xor"][fold]
            np.testing.assert_array_equal(anchor["x"], cases["ring"][fold]["x"])
            order = np.random.default_rng(15).permutation(anchor["train"])
            train, dev, test = order[128:], order[:128], anchor["test"]
            split = digest(dict(fit=np.sort(train), dev=np.sort(dev), test=test))
            pairs = {}
            initial = {}
            x = torch.as_tensor(anchor["x"], dtype=torch.float32, device="cuda")
            for task, task_cases in cases.items():
                case = task_cases[fold]
                control = reference["full", task, seed, fold]
                identity = {key: control[key] for key in IDENTITY}
                assert (digest(case), split) == (control["data_sha256"], control["split_sha256"])
                for name in ARCHIVED:
                    previous = reference[name, task, seed, fold]
                    assert {key: previous[key] for key in IDENTITY} == identity
                    verify_endpoint({"final": previous})
                    rows.append(dict(previous, recipe=name))
                y = torch.as_tensor(2 * case["y"][train] - 1, dtype=torch.float32, device="cuda")[:, None]
                for name, recipe in RECIPES.items():
                    path = args.out / f"{name}-{task}-seed{seed}-fold{fold}.json"
                    if path.exists():
                        saved = read(path)
                        assert saved["identity"] == identity and saved["config"] == asdict(recipe)
                        arm = saved["arm"]
                    elif name not in active:
                        continue
                    else:
                        key = recipe.x_pretrain, recipe.channels
                        if key not in initial:
                            model = new_model(protocol["dimension"], protocol["width"], recipe.channels).cuda()
                            if recipe.x_pretrain:
                                pretrain_x(model, x[train], x[test])
                            pairs[key] = model
                            initial[key] = {key: value.detach().clone() for key, value in model.state_dict().items()}
                        model = pairs[key]
                        model.load_state_dict(initial[key])
                        arm = fit(model, x[train], y, protocol["C"][task], recipe)
                        temporary = path.with_suffix(".partial")
                        temporary.write_text(json.dumps(dict(identity=identity, config=asdict(recipe), arm=arm),
                                                          separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
                        publish_receipt(temporary, path)
                        print(name, task, f"seed={seed} Fold {fold}", arm["final"]["truth_ranks"], flush=True)
                    point = verify_endpoint(arm)
                    if not recipe.admm:
                        point.update(active_z=None, truth_in_z=None)
                    rows.append(dict(**identity, recipe=name, hits=arm["final"]["top2_hits"],
                                     warmup_truth_ranks=arm["warmup"]["truth_ranks"] if arm["warmup"] else None,
                                     parameters=arm["parameters"], **point))
    if len(rows) == len(LABELS) * len(args.folds) * len(protocol["seeds"]) * len(protocol["tasks"]):
        report(args.out, manifest, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("matched", "x-pretraining", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--folds", nargs="+", type=int, choices=range(6), default=[0, 1])
    parser.add_argument("--arm", nargs="+", choices=tuple(RECIPES))
    args = parser.parse_args()
    if len(set(args.folds)) != len(args.folds):
        parser.error("Use distinct Fold IDs")
    run(args)
