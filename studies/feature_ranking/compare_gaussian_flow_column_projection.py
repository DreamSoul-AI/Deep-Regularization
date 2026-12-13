"""Test independent per-column 32-to-4 compression before concatenation."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import torch
import numpy as np
from torch import nn

from .compare_flow_local_time import GaussianEndpoint
from .compare_grouped_flow import CHANNELS, WIDTH, fit
from .check_flow_fisher_init import write_json
from .ranking_seed_sweep import digest, generate_cases


PROJECTION_WIDTH = 4
TAIL_WIDTH = 48  # 32 projected Y channels and 16 global Fourier channels


class ProjectedGaussian(GaussianEndpoint):
    def __init__(self, dimension):
        super().__init__(CHANNELS, dimension)
        stream = torch.Generator().manual_seed(23)
        initial = torch.randn(dimension, CHANNELS, PROJECTION_WIDTH, generator=stream)
        self.column_projection = nn.Parameter(torch.linalg.qr(initial).Q.contiguous())
        previous = self.endpoint[0]
        self.endpoint[0] = nn.Linear(dimension * PROJECTION_WIDTH + TAIL_WIDTH, WIDTH)
        with torch.no_grad():
            original_blocks = previous.weight[:, :-TAIL_WIDTH].reshape(WIDTH, dimension, CHANNELS).transpose(0, 1)
            compressed = torch.bmm(original_blocks, self.column_projection)
            gain = math.sqrt(CHANNELS / PROJECTION_WIDTH)
            self.endpoint[0].weight[:, :-TAIL_WIDTH].copy_(compressed.transpose(0, 1).flatten(1) * gain)
            self.endpoint[0].weight[:, -TAIL_WIDTH:].copy_(previous.weight[:, -TAIL_WIDTH:])
            self.endpoint[0].bias.copy_(previous.bias)

    def first_input(self, x, time, gate, label=None):
        inputs = super().first_input(x, time, gate, label)
        features = inputs[:, :-TAIL_WIDTH].reshape(len(x), self.dimension, CHANNELS)
        compressed = torch.bmm(features.transpose(0, 1), self.column_projection)
        return torch.cat((compressed.transpose(0, 1).flatten(1), inputs[:, -TAIL_WIDTH:]), dim=1)

    @torch.no_grad()
    def column_norm(self):
        weights = self.endpoint[0].weight[:, :-TAIL_WIDTH]
        blocks = weights.reshape(WIDTH, self.dimension, PROJECTION_WIDTH).transpose(0, 1)
        effective = torch.bmm(blocks, self.column_projection.transpose(1, 2))
        return effective.norm(dim=(1, 2))


@torch.no_grad()
def verify():
    model = ProjectedGaussian(7)
    x, alternate_x = torch.randn(3, 7), torch.randn(3, 7)
    time, label = torch.rand(3, 1), torch.randn(3, 1)
    gate = torch.zeros(7)
    gate[2] = .5
    alternate_x[:, 2] = x[:, 2]
    result = model.first_input(x, time, gate, label)
    assert result.shape == (3, 7 * PROJECTION_WIDTH + TAIL_WIDTH)
    torch.testing.assert_close(result, model.first_input(alternate_x, time, gate, label))
    j = 2
    stem = model.endpoint[0].weight[:, j * PROJECTION_WIDTH:(j + 1) * PROJECTION_WIDTH]
    expected = (stem @ model.column_projection[j].T).norm()
    torch.testing.assert_close(model.column_norm()[j], expected)
    assert model(x, label, time).shape == (3, 1)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    verify()
    control = read(args.previous / "manifest.json")
    dimension = control["x_dimension"]
    assert dimension == 1024 and control["x_channels"] == [8, 32]
    torch.cuda.set_per_process_memory_fraction(.25)
    assert torch.cuda.get_device_name() == control["gpu"] and str(torch.__version__) == control["torch"]
    sources = {name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
               for name in (*control["sources"], Path(__file__).name)}
    manifest = dict(control=control, projection_width=PROJECTION_WIDTH, sources=sources)
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / "manifest.json"
    if target.exists() and read(target) != manifest:
        raise ValueError("Existing output uses different sources or settings")
    write_json(target, manifest)

    for seed in control["seeds"]:
        for task in ("ring", "xor"):
            cases = list(generate_cases(seed, task, dimension))
            for fold in control["folds"]:
                case = cases[fold]
                order = np.random.default_rng(15).permutation(case["train"])
                train, dev = order[128:], order[:128]
                identity = dict(task=task, seed=seed, fold=fold, data_sha256=digest(case),
                                split_sha256=digest(dict(train=train, dev=dev)))
                for channels in (8, 32):
                    reference = read(args.previous / f"{task}-seed{seed}-fold{fold}-x{channels}.json")
                    assert reference["identity"] == identity and reference["x_channels"] == channels
                path = args.out / f"{task}-seed{seed}-fold{fold}-project4.json"
                if path.exists():
                    assert read(path)["identity"] == identity
                    continue
                print(f"{task} seed={seed} Fold={fold} project4", flush=True)
                permutation = case["permutation"]
                x = torch.as_tensor(case["x"][:, permutation], device="cuda", dtype=torch.float32)
                y = torch.as_tensor(2 * case["y"] - 1, device="cuda", dtype=torch.float32)[:, None]
                result = fit(ProjectedGaussian(dimension).cuda(), x[train], y[train], x[dev], y[dev],
                             permutation, control["steps"])
                write_json(path, dict(identity=identity, projection_width=PROJECTION_WIDTH, **result))
                print(f"Warm {result['warmup']['truth_ranks']} -> "
                      f"{result['candidates'][result['selected']]['truth_ranks']}", flush=True)


if __name__ == "__main__":
    main()
