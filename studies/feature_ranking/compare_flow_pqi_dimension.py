"""Compare anchored PQI dimension scaling against the original ADMM update."""

import argparse
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch
import numpy as np

from . import compare_flow_xor_training as run
from .report_flow_xor_training import read_result
from .search_flow_xor_c_by_rows import write_csv


DIMS = (512, 1024, 2048)
REFERENCE_DIM = 1024
ROWS = 705
ARCHIVE = Path(".tmp/flow-xor-scaling-grid-20261215/results")


def arms(dim):
    factor = (REFERENCE_DIM / dim) ** 0.5
    return {"original": (1.0, 1.0)} if factor == 1.0 else {
        "original": (1.0, 1.0),
        "ratio_only": (1.0, factor),
        "both": (factor, factor),
    }


def cases():
    for name, dim, case, train, dev, _, identity in run.grid.cases():
        if dim in DIMS:
            yield name, dim, case, train, dev, identity


def inputs(case, train, dev):
    x, y, perm = case["x"], case["y"], case["permutation"]
    return x[train][:, perm], y[train], x[dev][:, perm], y[dev]


def protocol():
    manifest = ARCHIVE / "manifest.json"
    old = run.base.read(manifest)
    sources = {}
    for name, dim, case, train, dev, identity in cases():
        ref = old["refs"][name]
        x, y, vx, vy = inputs(case, train, dev)
        assert len(x) == ROWS and identity == ref["identity"] and dim == ref["dim"]
        assert run.grid.digest(dict(x=x, y=y)) == ref["fit_small_sha256"]
        assert run.grid.digest(dict(x=vx, y=vy)) == ref["dev_sha256"]
        sources[name] = dict(
            cohort="dimension", dim=dim, identity=identity, rows=ROWS, fit_sha256=ref["fit_small_sha256"],
            dev_sha256=ref["dev_sha256"],
        )
    assert len(sources) == 54
    return dict(
        source=run.base.stamp(Path(__file__)), branch=run.base.stamp(Path(run.__file__)),
        core=run.base.stamp(Path(run.core.__file__)), archive=run.base.stamp(manifest),
        reference_dim=REFERENCE_DIM,
        arms={str(dim): {arm: list(scales) for arm, scales in arms(dim).items()} for dim in DIMS},
        sources=sources, **{k: old[k] for k in ("c", "rho", "steps", "lr", "dropout", "gpu", "torch", "numpy")},
    )


@torch.no_grad()
def update(model, z, dual, threshold_c, ratio_c):
    v = model.gate + dual
    a = model.column_norm() + 1e-8
    cut = (threshold_c / a).clamp(*run.core.SOFT_PENALTY_BOUNDS) / run.core.RHO
    shrunk = v.sign() * (v.abs() - cut).clamp_min(0)
    coefficient = (ratio_c / run.core.RHO) * shrunk.abs().sum() / (shrunk.norm() + 1e-8).pow(3).clamp_min(1e-10)
    z.copy_(shrunk * run.core.cubic_scale(coefficient))
    dual.add_(model.gate - z)


def self_check(c):
    class Toy:
        gate = torch.tensor([-1.0, 0.1, 1.5, 0.0])

        @staticmethod
        def column_norm():
            return torch.tensor([1.0, 0.1, 2.0, 1.0])

    model = Toy()
    initial_dual = torch.tensor([0.05, 0.02, -0.15, 0.0])
    expected, actual = torch.zeros(4), torch.zeros(4)
    u0, u1 = initial_dual.clone(), initial_dual.clone()
    run.core.update_ratio_admm(model, expected, u0, c)
    update(model, actual, u1, c, c)
    assert torch.equal(expected, actual) and torch.equal(u0, u1)
    update(model, actual, initial_dual.clone(), c, 2 * c)
    assert torch.equal(actual.ne(0), expected.ne(0)) and not torch.equal(actual, expected)


def tags(source, manifest_sha, arm, c, scales):
    threshold_c, ratio_c = (c * scale for scale in scales)
    return dict(**source, manifest_sha256=manifest_sha, arm=arm, c=threshold_c, ratio_c=ratio_c)


def fit(out, meta, manifest_sha):
    tensor = dict(dtype=torch.float32, device="cuda")
    for name, dim, case, train, dev, _ in cases():
        pending = []
        for arm, scales in arms(dim).items():
            path = out / f"{name}-{arm}.json"
            row = tags(meta["sources"][name], manifest_sha, arm, meta["c"], scales)
            if path.exists():
                q = run.base.read(path)
                assert all(q[k] == v for k, v in row.items())
            else:
                pending.append((path, row))
        if not pending:
            continue
        print("WARM", name, flush=True)
        x, y, vx, vy = inputs(case, train, dev)
        tx, ty = torch.as_tensor(x, **tensor), torch.as_tensor(2 * y - 1, **tensor)[:, None]
        vx, vy = torch.as_tensor(vx, **tensor), torch.as_tensor(2 * vy - 1, **tensor)[:, None]
        perm = case["permutation"]
        model = run.grid.parent.make_model(dim).cuda()
        opt, _ = run.recipe.warmup(model, tx, ty, vx, 1500, 3000)
        state, opt_state = deepcopy(model.state_dict()), deepcopy(opt.state_dict())
        t, yt = run.recipe.label_noise(vy, 691, 4)
        warm = run.prior.paired.readout(model, perm, vx, vy, t, yt)
        for path, row in pending:
            model.load_state_dict(state)
            opt.load_state_dict(deepcopy(opt_state))
            if row["c"] == row["ratio_c"]:
                result = run.branch(model, opt, row["arm"], row["c"], tx, ty, vx, vy, perm, t, yt)
            else:
                def ratio_only(m, z, u, c):
                    update(m, z, u, c, row["ratio_c"])

                with patch.object(run.prior.paired, "original_update", ratio_only):
                    result = run.branch(model, opt, row["arm"], row["c"], tx, ty, vx, vy, perm, t, yt)
            assert result["points"][0]["ranks"] == warm["effective"]["truth_ranks"]
            run.base.write_json(path, dict(**row, reused=False, warm=warm, **result))
            print("DONE", path.stem, result["final"]["effective"]["truth_ranks"], flush=True)
        del model, opt, state, opt_state


def summarize(out, dest, meta, manifest_sha):
    rows, summary = [], []
    for name, dim, case, _, _, identity in cases():
        warm = None
        for arm, scales in arms(dim).items():
            path = out / f"{name}-{arm}.json"
            expected = tags(meta["sources"][name], manifest_sha, arm, meta["c"], scales)
            q = read_result(path, meta["sources"][name], arm, manifest_sha, expected["c"], case["permutation"])
            assert q["ratio_c"] == expected["ratio_c"]
            at_start = q["warm"], q["probes"][0], q["points"][0]
            if warm is None:
                warm = at_start
                baseline = q
            assert at_start == warm
            r1, r2 = q["final"]["effective"]["truth_ranks"]
            baseline_hit = max(baseline["final"]["effective"]["truth_ranks"]) <= 2
            hit = max(r1, r2) <= 2
            final_probe = q["probes"][-1]
            gap = float(np.mean(final_probe["truth"]["deltas"]) - max(
                abs(np.mean(p["deltas"])) for p in final_probe["noise"]
            ))
            first = q["updates"][0]
            rows.append(dict(
                **identity, dim=dim, arm=arm, threshold_c=q["c"], ratio_c=q["ratio_c"], rank1=r1, rank2=r2,
                hit=int(hit), hit_delta=int(hit) - int(baseline_hit), learned=int(gap > 0.1), probe_margin=gap,
                rank_margin=q["points"][-1]["margin"], first_threshold=first["median_threshold"],
                first_z_fraction=first["active_z"] / dim, dev_mse=q["final"]["dev"],
                path=path.as_posix(), sha256=run.base.stamp(path),
            ))
    for dim in DIMS:
        for arm in arms(dim):
            group = [row for row in rows if row["dim"] == dim and row["arm"] == arm]
            assert len(group) == 18
            summary.append(dict(
                dim=dim, arm=arm, folds=len(group), threshold_c=group[0]["threshold_c"], ratio_c=group[0]["ratio_c"],
                top2=sum(r["hit"] for r in group), gained=sum(r["hit_delta"] > 0 for r in group),
                lost=sum(r["hit_delta"] < 0 for r in group), learned=sum(r["learned"] for r in group),
                first_threshold=float(np.median([r["first_threshold"] for r in group])),
                first_z_fraction=float(np.median([r["first_z_fraction"] for r in group])),
                dev_mse=float(np.mean([r["dev_mse"] for r in group])),
            ))
    assert len(rows) == 126
    dest.mkdir(parents=True, exist_ok=True)
    write_csv(dest / "folds.csv", rows)
    write_csv(dest / "summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    meta = protocol()
    self_check(meta["c"])
    print("CHECK 54 paired splits, reference equality and ratio-only update", flush=True)
    if args.check:
        return
    manifest = args.out / "manifest.json"
    if manifest.exists() or args.report:
        assert run.base.read(manifest) == meta
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        run.base.write_json(manifest, meta)
    if args.report:
        summarize(args.out, args.report, meta, run.base.stamp(manifest))
        return
    assert torch.cuda.get_device_name() == meta["gpu"]
    assert str(torch.__version__) == meta["torch"] and np.__version__ == meta["numpy"]
    torch.cuda.set_per_process_memory_fraction(0.25)
    fit(args.out, meta, run.base.stamp(manifest))


if __name__ == "__main__":
    main()
