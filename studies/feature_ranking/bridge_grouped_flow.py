"""Bridge the 512-feature legacy and grouped-linear conditional flow models."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
import numpy as np

from . import admm_lr_flow_core as core
from .compare_grouped_flow import CHANNELS, WIDTH, GroupedEndpoint, fit
from .check_flow_fisher_init import write_json
from .ranking_seed_sweep import digest, generate_cases


DIMENSION = 512
ARMS = ("legacy", "fixed_time", "linear_x", "projected_y", "effective_a", "sum")
STEPS = (core.X_STEPS, core.WARMUP, core.STEPS_PER_CANDIDATE)


class LegacyBridge(core.ConditionalLabelEndpoint):
    def __init__(self, *, fixed_time=False, dimension=DIMENSION):
        super().__init__(dimension, hidden_width=WIDTH)
        self.fixed_time = fixed_time
        self.register_buffer("spatial_knots", torch.tensor([-2.5, -1.5, -.65, 0., .65, 1.5, 2.5]),
                             persistent=False)
        self.register_buffer("time_knots", torch.tensor([0., 1/3, 2/3, 1.]), persistent=False)

    def first_input(self, x, time, gate, label=None):
        local_time = torch.full_like(time, .5) if self.fixed_time else time
        raw = x.unsqueeze(-1)
        spatial = torch.cat(((-(raw - self.spatial_knots).square() / .65).exp(), raw), dim=-1)
        temporal = (-(local_time - self.time_knots).square() / .10).exp()
        blocks = (spatial.unsqueeze(-1) * temporal[:, None, None, :]).flatten(-2)
        label = torch.zeros_like(time) if label is None else label
        return torch.cat(((blocks * gate[:, None]).flatten(1), self.time(time), label), dim=1)

    def predict_from_basis(self, x, y_t, time, *, gate=None):
        scale = (time.square() + (1 - time).square()).sqrt()
        gate = self.gate if gate is None else gate
        correction = self.endpoint(self.first_input(x, time, gate, y_t / scale))
        return time * y_t / scale.square() + (1 - time) * correction / scale

    forward = predict_from_basis

    @torch.no_grad()
    def column_norm(self):
        return super().column_norm()


class GroupedBlockScore(GroupedEndpoint):
    @torch.no_grad()
    def column_norm(self):
        block = self.endpoint[0].weight[:, :self.dimension * CHANNELS]
        return block.reshape(WIDTH, self.dimension, CHANNELS).norm(dim=(0, 2))


class ScalarYBridge(GroupedBlockScore):
    def __init__(self, endpoint):
        super().__init__(DIMENSION, "concat")
        self.endpoint = endpoint

    def first_input(self, x, time, gate, label=None):
        groups = x.unsqueeze(-1) * self.column_weight[:-1] + self.column_bias[:-1]
        label = torch.zeros_like(time) if label is None else label
        return torch.cat(((groups * gate[:, None]).flatten(1), self.time(time), label), dim=1)


@torch.no_grad()
def align_grouped_stem(model, original):
    source = original[0]
    target = model.endpoint[0]
    x_ports = model.dimension * CHANNELS
    target.weight[:, -16:].copy_(source.weight[:, x_ports:x_ports + 16])
    target.bias.copy_(source.bias)
    if model.merge == "sum":
        target.weight[:, :CHANNELS].copy_(source.weight[:, :CHANNELS] * model.sum_scale)
    else:
        target.weight[:, :x_ports].copy_(source.weight[:, :x_ports])
        label_slope = model.column_weight[-1]
        # Match the original scalar Y response at initialization.
        target.weight[:, x_ports:x_ports + CHANNELS].copy_(
            source.weight[:, -1:] * label_slope / label_slope.square().sum()
        )
    model.endpoint[1:].load_state_dict(original[1:].state_dict())


def make_model(arm):
    torch.manual_seed(0)
    original = LegacyBridge(fixed_time=arm == "fixed_time")
    if arm in ("legacy", "fixed_time"):
        return original
    torch.manual_seed(0)
    if arm == "linear_x":
        return ScalarYBridge(original.endpoint)
    if arm == "projected_y":
        model = GroupedBlockScore(DIMENSION, "concat")
    else:
        model = GroupedEndpoint(DIMENSION, "sum" if arm == "sum" else "concat")
    align_grouped_stem(model, original.endpoint)
    return model


def verify():
    x = torch.randn(4, DIMENSION)
    t = torch.rand(4, 1)
    yt = torch.randn(4, 1)
    legacy = make_model("legacy")
    source = core.ConditionalLabelEndpoint(DIMENSION, hidden_width=WIDTH)
    source.load_state_dict(legacy.state_dict())
    torch.testing.assert_close(legacy(x, yt, t), source(x, yt, t))
    frozen = make_model("fixed_time")
    first = frozen.first_input(x, t, frozen.gate, yt)
    later = frozen.first_input(x, 1 - t, frozen.gate, yt)
    torch.testing.assert_close(first[:, :-17], later[:, :-17])
    assert not torch.equal(first[:, -17:-1], later[:, -17:-1])
    block = make_model("projected_y")
    effective = make_model("effective_a")
    scalar_y = make_model("linear_x")
    torch.testing.assert_close(block(x, yt, t), scalar_y(x, yt, t))
    torch.testing.assert_close(block(x, yt, t), effective(x, yt, t))
    assert not torch.allclose(block.column_norm(), effective.column_norm())
    for arm in ARMS:
        model = make_model(arm)
        assert model(x, yt, t).shape == (4, 1)
        assert model.column_norm().shape == (DIMENSION,)
        assert torch.isfinite(model.column_norm()).all()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 8])
    parser.add_argument("--folds", type=int, nargs="+", choices=range(6), default=[0])
    parser.add_argument("--steps", type=int, nargs=3, default=STEPS)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    verify()
    if args.check:
        print("Legacy forward equivalence, local-time freeze, and score isolation verified")
        return
    if args.out is None or min(args.steps) < 3:
        parser.error("Provide --out and at least three steps per stage")
    torch.cuda.set_per_process_memory_fraction(.25)
    args.out.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent
    sources = [Path(__file__), Path(core.__file__), *(here / name for name in (
        "compare_grouped_flow.py", "check_adamw_admm_lr.py", "check_flow_fisher_init.py", "ranking_seed_sweep.py",
    ))]
    manifest = dict(dimension=DIMENSION, seeds=args.seeds, folds=args.folds, steps=list(args.steps),
                    arms=list(args.arms), torch=str(torch.__version__), numpy=np.__version__,
                    gpu=torch.cuda.get_device_name(),
                    sources={path.name: sha256(path.read_bytes()).hexdigest() for path in sources})
    manifest_path = args.out / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Output contains a different protocol or source")
    write_json(manifest_path, manifest)
    for seed in args.seeds:
        for task in ("ring", "xor"):
            cases = list(generate_cases(seed, task, DIMENSION))
            for fold in args.folds:
                case = cases[fold]
                order = np.random.default_rng(15).permutation(case["train"])
                train, dev = order[128:], order[:128]
                x = torch.as_tensor(case["x"][:, case["permutation"]], device="cuda", dtype=torch.float32)
                y = torch.as_tensor(2 * case["y"] - 1, device="cuda", dtype=torch.float32)[:, None]
                identity = dict(seed=seed, task=task, fold=fold, training_rows=len(train), dev_rows=len(dev),
                                data_sha256=digest(case), split_sha256=digest(dict(train=train, dev=dev)))
                for arm in args.arms:
                    path = args.out / f"{task}-seed{seed}-fold{fold}-{arm}.json"
                    if path.exists():
                        if json.loads(path.read_text(encoding="utf-8"))["identity"] != identity:
                            raise ValueError(f"Data mismatch for {path}")
                        continue
                    print(f"{task} seed={seed} Fold={fold} {arm}", flush=True)
                    result = fit(make_model(arm).cuda(), x[train], y[train], x[dev], y[dev], case["permutation"],
                                 args.steps)
                    write_json(path, dict(identity=identity, arm=arm, **result))
                    print(f"Warm {result['warmup']['truth_ranks']} -> "
                          f"{result['candidates'][result['selected']]['truth_ranks']}", flush=True)


if __name__ == "__main__":
    main()
