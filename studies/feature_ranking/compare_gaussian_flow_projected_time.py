"""Move time conditioning after a four-channel per-column projection."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
import numpy as np
from torch import nn

from .compare_flow_local_time import GaussianEndpoint, SPATIAL_CHANNELS
from .compare_gaussian_flow_column_projection import PROJECTION_WIDTH, TAIL_WIDTH, ProjectedGaussian, read
from .compare_grouped_flow import fit
from .check_flow_fisher_init import write_json
from .ranking_seed_sweep import digest, generate_cases


class GlobalTimeProjection(ProjectedGaussian):
    def __init__(self, dimension):
        super().__init__(dimension)
        # Exactly match the pre-time model's spatial projection at the midpoint.
        self.channels = SPATIAL_CHANNELS
        temporal = (-(.5 - self.time_knots).square() / .10).exp()
        original = self.column_projection.detach().reshape(dimension, SPATIAL_CHANNELS, 4, PROJECTION_WIDTH)
        contracted = (original * temporal[None, None, :, None]).sum(dim=2)
        self.column_projection = nn.Parameter(contracted)

    def first_input(self, x, time, gate, label=None):
        inputs = GaussianEndpoint.first_input(self, x, time, gate, label)
        groups = inputs[:, :-TAIL_WIDTH].reshape(len(x), self.dimension, self.channels)
        compressed = torch.bmm(groups.transpose(0, 1), self.column_projection)
        return torch.cat((compressed.transpose(0, 1).flatten(1), inputs[:, -TAIL_WIDTH:]), dim=1)


@torch.no_grad()
def verify():
    before, after = ProjectedGaussian(7), GlobalTimeProjection(7)
    x, label = torch.randn(6, 7), torch.randn(6, 1)
    mid = torch.full_like(label, .5)
    early, late = torch.full_like(label, .2), torch.full_like(label, .8)
    torch.testing.assert_close(before(x, label, mid), after(x, label, mid))
    first = after.first_input(x, early, after.gate, label)
    second = after.first_input(x, late, after.gate, label)
    assert first.shape == (6, 7 * PROJECTION_WIDTH + TAIL_WIDTH)
    torch.testing.assert_close(first[:, :-16], second[:, :-16])
    assert not torch.equal(first[:, -16:], second[:, -16:])
    assert after.column_norm().shape == (7,)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    verify()
    previous = read(args.previous / "manifest.json")
    control = previous["control"]
    dimension = control["x_dimension"]
    assert previous["projection_width"] == PROJECTION_WIDTH and dimension == 1024
    assert torch.cuda.get_device_name() == control["gpu"] and str(torch.__version__) == control["torch"]
    torch.cuda.set_per_process_memory_fraction(.25)
    sources = {name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
               for name in (*previous["sources"], Path(__file__).name)}
    assert all(sources[name] == stamp for name, stamp in previous["sources"].items())
    manifest = dict(previous=previous, experiment="global_time_project4", sources=sources)
    args.out.mkdir(parents=True, exist_ok=True)
    destination = args.out / "manifest.json"
    if destination.exists() and read(destination) != manifest:
        raise ValueError("Output contains another recipe or source version")
    write_json(destination, manifest)

    for seed in control["seeds"]:
        for task in ("ring", "xor"):
            cases = list(generate_cases(seed, task, dimension))
            for fold in control["folds"]:
                case = cases[fold]
                order = np.random.default_rng(15).permutation(case["train"])
                train, dev = order[128:], order[:128]
                identity = dict(task=task, seed=seed, fold=fold, data_sha256=digest(case),
                                split_sha256=digest(dict(train=train, dev=dev)))
                key = f"{task}-seed{seed}-fold{fold}"
                original = read(args.previous / f"{key}-project4.json")
                assert original["identity"] == identity
                target = args.out / f"{key}-global-time.json"
                if target.exists():
                    assert read(target)["identity"] == identity
                    continue
                print(f"{task} seed={seed} Fold={fold} global-time", flush=True)
                permutation = case["permutation"]
                x = torch.as_tensor(case["x"][:, permutation], device="cuda", dtype=torch.float32)
                y = torch.as_tensor(2 * case["y"] - 1, device="cuda", dtype=torch.float32)[:, None]
                result = fit(GlobalTimeProjection(dimension).cuda(), x[train], y[train], x[dev], y[dev],
                             permutation, control["steps"])
                write_json(target, dict(identity=identity, **result))
                print(f"Warm {result['warmup']['truth_ranks']} -> "
                      f"{result['candidates'][result['selected']]['truth_ranks']}", flush=True)


if __name__ == "__main__":
    main()
