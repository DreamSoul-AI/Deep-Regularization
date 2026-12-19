"""Pair 8 spatial channels with their 32-channel local-time expansion."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
import numpy as np
from torch import nn

from . import bridge_grouped_flow as bridge
from .compare_grouped_flow import CHANNELS, WIDTH, fit
from .check_flow_fisher_init import write_json
from .ranking_seed_sweep import digest, generate_cases


SPATIAL_CHANNELS = 8
ARMS = (8, 32)


class GaussianEndpoint(bridge.GroupedBlockScore):
    def __init__(self, channels, dimension=bridge.DIMENSION):
        torch.manual_seed(0)
        original = bridge.LegacyBridge(dimension=dimension)
        torch.manual_seed(0)
        super().__init__(dimension, "concat")
        self.channels = channels
        self.register_buffer("spatial_knots", original.spatial_knots, persistent=False)
        self.register_buffer("time_knots", original.time_knots, persistent=False)
        bridge.align_grouped_stem(self, original.endpoint)
        if channels == SPATIAL_CHANNELS:
            full = self.endpoint[0]
            compact = nn.Linear(self.dimension * channels + CHANNELS + 16, WIDTH)
            with torch.no_grad():
                # Match the full stem's output exactly at the midpoint of the flow.
                weights = full.weight[:, :self.dimension * CHANNELS].reshape(
                    WIDTH, self.dimension, SPATIAL_CHANNELS, 4
                )
                local_time = (-(.5 - self.time_knots).square() / .10).exp()
                compact.weight[:, :-48].copy_((weights * local_time).sum(-1).flatten(1))
                compact.weight[:, -48:].copy_(full.weight[:, -48:])
                compact.bias.copy_(full.bias)
            self.endpoint[0] = compact

    def first_input(self, x, time, gate, label=None):
        raw = x.unsqueeze(-1)
        blocks = torch.cat(((-(raw - self.spatial_knots).square() / .65).exp(), raw), dim=-1)
        if self.channels == CHANNELS:
            temporal = (-(time - self.time_knots).square() / .10).exp()
            blocks = (blocks.unsqueeze(-1) * temporal[:, None, None, :]).flatten(-2)
        label_block = x.new_zeros((len(x), CHANNELS))
        if label is not None:
            label_block = label * self.column_weight[-1] + self.column_bias[-1]
        return torch.cat(((blocks * gate[:, None]).flatten(1), label_block, self.time(time)), dim=1)

    @torch.no_grad()
    def column_norm(self):
        expanded = self.endpoint[0].weight[:, :self.dimension * self.channels]
        return expanded.reshape(WIDTH, self.dimension, self.channels).norm(dim=(0, 2))


@torch.no_grad()
def verify(dimension):
    x, label = torch.randn(5, dimension), torch.randn(5, 1)
    midpoint = torch.full_like(label, .5)
    small, large = (GaussianEndpoint(channels, dimension) for channels in ARMS)
    for model in (small, large):
        assert model.first_input(x, midpoint, model.gate).shape == (5, dimension * model.channels + 48)
        assert model.column_norm().shape == (dimension,)
    torch.testing.assert_close(small(x, label, midpoint), large(x, label, midpoint))
    early, late = torch.full_like(label, .2), torch.full_like(label, .8)
    small_inputs = [small.first_input(x, time, small.gate, label) for time in (early, late)]
    large_inputs = [large.first_input(x, time, large.gate, label) for time in (early, late)]
    torch.testing.assert_close(small_inputs[0][:, :-16], small_inputs[1][:, :-16])
    assert not torch.equal(large_inputs[0][:, :-48], large_inputs[1][:, :-48])
    torch.testing.assert_close(large_inputs[0][:, -48:-16], small_inputs[0][:, -48:-16])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--dimension", type=int, choices=(512, 1024), default=512)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 8])
    parser.add_argument("--folds", type=int, nargs="+", choices=range(6), default=[0])
    parser.add_argument("--steps", type=int, nargs=3, default=bridge.STEPS)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    verify(args.dimension)
    if args.check:
        print("Verified arm shapes, midpoint equivalence, time and label paths")
        return
    if args.out is None or min(args.steps) < 3:
        parser.error("Provide --out and at least three steps per stage")
    torch.cuda.set_per_process_memory_fraction(.25)
    args.out.mkdir(parents=True, exist_ok=True)
    directory = Path(__file__).resolve().parent
    filenames = (Path(__file__).name, "bridge_grouped_flow.py", "compare_grouped_flow.py",
                 "admm_lr_flow_core.py", "check_flow_fisher_init.py", "check_adamw_admm_lr.py",
                 "ranking_seed_sweep.py")
    manifest = dict(x_dimension=args.dimension, x_channels=list(ARMS), y_channels=32, time_channels=16,
                    mlp=[WIDTH] * 4 + [1], seeds=args.seeds, folds=args.folds, steps=list(args.steps),
                    torch=str(torch.__version__), numpy=np.__version__, gpu=torch.cuda.get_device_name(),
                    sources={name: sha256((directory / name).read_bytes()).hexdigest() for name in filenames})
    manifest_path = args.out / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Existing output uses a different protocol or sources")
    write_json(manifest_path, manifest)
    for seed in args.seeds:
        for task in ("ring", "xor"):
            cases = list(generate_cases(seed, task, args.dimension))
            for fold in args.folds:
                case = cases[fold]
                order = np.random.default_rng(15).permutation(case["train"])
                train, dev = order[128:], order[:128]
                permutation = case["permutation"]
                x = torch.as_tensor(case["x"][:, permutation], device="cuda", dtype=torch.float32)
                y = torch.as_tensor(2 * case["y"] - 1, device="cuda", dtype=torch.float32)[:, None]
                identity = dict(task=task, seed=seed, fold=fold, data_sha256=digest(case),
                                split_sha256=digest(dict(train=train, dev=dev)))
                for channels in ARMS:
                    path = args.out / f"{task}-seed{seed}-fold{fold}-x{channels}.json"
                    if path.exists():
                        saved = json.loads(path.read_text(encoding="utf-8"))
                        if saved["identity"] != identity or saved["x_channels"] != channels:
                            raise ValueError(f"Data mismatch for {path}")
                        continue
                    print(f"{task} seed={seed} Fold={fold} X channels={channels}", flush=True)
                    result = fit(GaussianEndpoint(channels, args.dimension).cuda(), x[train], y[train], x[dev], y[dev],
                                 permutation, args.steps)
                    write_json(path, dict(identity=identity, x_channels=channels, **result))
                    print(f"Warm {result['warmup']['truth_ranks']} -> "
                          f"{result['candidates'][result['selected']]['truth_ranks']}", flush=True)


if __name__ == "__main__":
    main()
