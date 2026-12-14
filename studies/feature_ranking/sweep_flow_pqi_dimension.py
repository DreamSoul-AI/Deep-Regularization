"""Sweep a shared C across dimensions and audit per-dimension alternatives."""

import argparse
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch
import numpy as np

from . import compare_flow_pqi_dimension as experiment
from .report_flow_xor_training import read_result
from .search_flow_xor_c_by_rows import write_csv


run = experiment.run
base = run.base
FIXED = Path(".tmp/flow-pqi-dimension-20261215/results")
EARLIER = Path(".tmp/flow-xor-training-20261215/results")
LEVELS = (-2, -1, 0, 1, 2)
MODES = ("original", "ratio_only", "both")
SHIFT = {512: 1, 1024: 0, 2048: -1}


def coordinates(dim, mode, level):
    offset = SHIFT[dim]
    return (level + offset if mode == "both" else level,
            level + offset if mode != "original" else level)


def multiplier(level):
    return 2.0 ** (level / 2)


def path_name(name, coord):
    return f"{name}-threshold{coord[0]:+d}-ratio{coord[1]:+d}.json"


def protocol():
    previous = base.read(FIXED / "manifest.json")
    assert previous == experiment.protocol()
    earlier = base.read(EARLIER / "manifest.json")
    config_keys = ("c", "rho", "steps", "lr", "dropout", "gpu", "torch", "numpy")
    assert all(previous[k] == earlier[k] for k in config_keys)
    sources = {}
    for name, source in previous["sources"].items():
        dim = source["dim"]
        candidates = {}
        for mode in experiment.arms(dim):
            candidates[coordinates(dim, mode, 0)] = FIXED / f"{name}-{mode}.json"
        if dim == 2048:
            prev_source = earlier["sources"][f"{name}-n705"]
            assert all(prev_source[k] == source[k] for k in ("identity", "fit_sha256", "dev_sha256"))
            for level, arm in ((-2, "half"), (2, "double")):
                candidates[(level, level)] = EARLIER / f"{name}-n705-{arm}.json"
        source = {**source, "cohort": "dimension-sweep"}
        sources[name] = dict(**source, archives={
            path_name(name, pair): dict(path=path.as_posix(), sha256=base.stamp(path))
            for pair, path in candidates.items()
        })
    return dict(
        source=base.stamp(Path(__file__)), reference=base.stamp(FIXED / "manifest.json"),
        earlier=base.stamp(EARLIER / "manifest.json"), levels=list(LEVELS), sources=sources,
        **{k: previous[k] for k in config_keys},
    )


def reuse(reference, source, threshold_c, ratio_c, meta, warm, probe):
    path = Path(reference["path"])
    assert base.stamp(path) == reference["sha256"]
    q = base.read(path)
    stamp = meta["reference"] if path.parent == FIXED else meta["earlier"]
    assert q["manifest_sha256"] == stamp
    assert all(q[k] == source[k] for k in ("identity", "fit_sha256", "dev_sha256"))
    assert q["c"] == threshold_c and q.get("ratio_c", q["c"]) == ratio_c
    if q["warm"] == warm and q["probes"][0] == probe:
        return {k: q[k] for k in ("warm", "final", "points", "probes", "updates")}
    return None


def fit(out, meta, stamp):
    tensor = dict(dtype=torch.float32, device="cuda")
    for name, dim, case, train, dev, _ in experiment.cases():
        packed = meta["sources"][name]
        source = {k: v for k, v in packed.items() if k != "archives"}
        todo = []
        for coord in sorted({coordinates(dim, mode, level) for mode in MODES for level in LEVELS}):
            arm = path_name(name, coord)
            c, ratio_c = (meta["c"] * multiplier(k) for k in coord)
            row = dict(**source, arm=arm, c=c, ratio_c=ratio_c, manifest_sha256=stamp)
            path = out / arm
            if path.exists():
                q = base.read(path)
                assert all(q[k] == v for k, v in row.items())
            else:
                todo.append((path, row, packed["archives"].get(arm)))
        if not todo:
            continue

        print("WARM", name, flush=True)
        x, y, vx, vy = experiment.inputs(case, train, dev)
        tx, ty = torch.as_tensor(x, **tensor), torch.as_tensor(2 * y - 1, **tensor)[:, None]
        vx, vy = torch.as_tensor(vx, **tensor), torch.as_tensor(2 * vy - 1, **tensor)[:, None]
        perm = case["permutation"]
        model = run.grid.parent.make_model(dim).cuda()
        opt, _ = run.recipe.warmup(model, tx, ty, vx, 1500, 3000)
        state, opt_state = deepcopy(model.state_dict()), deepcopy(opt.state_dict())
        t, yt = run.recipe.label_noise(vy, 691, 4)
        warm = run.prior.paired.readout(model, perm, vx, vy, t, yt)
        probe = dict(step=0, **run.prior.permutation_probe(model, vx, vy, perm))
        for path, row, reference in todo:
            c, ratio_c = row["c"], row["ratio_c"]
            result = reuse(reference, source, c, ratio_c, meta, warm, probe) if reference else None
            archived = result is not None
            if not archived:
                model.load_state_dict(state)
                opt.load_state_dict(deepcopy(opt_state))
                if c == ratio_c:
                    result = run.branch(model, opt, row["arm"], c, tx, ty, vx, vy, perm, t, yt)
                else:
                    def ratio_only(m, z, u, passed_c):
                        experiment.update(m, z, u, passed_c, ratio_c)

                    with patch.object(run.prior.paired, "original_update", ratio_only):
                        result = run.branch(model, opt, row["arm"], c, tx, ty, vx, vy, perm, t, yt)
                result["warm"] = warm
            assert result["probes"][0] == probe
            assert result["points"][0]["ranks"] == warm["effective"]["truth_ranks"]
            base.write_json(path, dict(**row, reused=False, archive=reference if archived else None, **result))
            print("REUSE" if archived else "DONE", path.stem, result["final"]["effective"]["truth_ranks"], flush=True)
        del model, opt, state, opt_state


def collect(out, meta, stamp):
    rows = []
    checked = {}
    for name, dim, case, _, _, identity in experiment.cases():
        packed = meta["sources"][name]
        source = {k: v for k, v in packed.items() if k != "archives"}
        warm = None
        for mode in MODES:
            for level in LEVELS:
                coord = coordinates(dim, mode, level)
                arm = path_name(name, coord)
                path = out / arm
                c, ratio_c = (meta["c"] * multiplier(k) for k in coord)
                if path not in checked:
                    q = read_result(path, source, arm, stamp, c, case["permutation"])
                    assert q["ratio_c"] == ratio_c
                    if q["archive"]:
                        a = q["archive"]
                        assert a == packed["archives"][arm] and base.stamp(Path(a["path"])) == a["sha256"]
                        previous = base.read(Path(a["path"]))
                        assert all(q[k] == previous[k] for k in ("warm", "final", "points", "probes", "updates"))
                    start = q["warm"], q["probes"][0], q["points"][0]
                    if warm is None:
                        warm = start
                    assert start == warm
                    r1, r2 = q["final"]["effective"]["truth_ranks"]
                    p = q["probes"][-1]
                    gap = float(np.mean(p["truth"]["deltas"]) - max(abs(np.mean(v["deltas"])) for v in p["noise"]))
                    first = q["updates"][0]
                    checked[path] = dict(rank1=r1, rank2=r2, hit=int(max(r1, r2) <= 2), learned=int(gap > 0.1),
                                         dev_mse=q["final"]["dev"], first_z_fraction=first["active_z"] / dim,
                                         path=path.as_posix(), sha256=base.stamp(path), archived=bool(q["archive"]))
                rows.append(dict(**identity, dim=dim, mode=mode, level=level, reference_c=meta["c"] * multiplier(level),
                                 threshold_c=c, ratio_c=ratio_c, **checked[path]))
    assert len(rows) == 810 and len(checked) == 486
    return rows


def summarize(out, dest, meta, stamp):
    rows = collect(out, meta, stamp)
    summary = []
    for dim in experiment.DIMS:
        for mode in MODES:
            baseline = {(r["seed"], r["fold"]): r["hit"] for r in rows
                        if r["dim"] == dim and r["mode"] == "original" and r["level"] == 0}
            for level in LEVELS:
                group = [r for r in rows if (r["dim"], r["mode"], r["level"]) == (dim, mode, level)]
                assert len(group) == 18
                delta = [r["hit"] - baseline[r["seed"], r["fold"]] for r in group]
                summary.append(dict(dim=dim, mode=mode, level=level, multiplier=multiplier(level),
                                    folds=len(group), top2=sum(r["hit"] for r in group),
                                    gained=delta.count(1), lost=delta.count(-1), learned=sum(r["learned"] for r in group),
                                    dev_mse=float(np.mean([r["dev_mse"] for r in group])),
                                    first_z_fraction=float(np.median([r["first_z_fraction"] for r in group]))))
    separate, shared = [], []
    for mode in MODES:
        for dim in experiment.DIMS:
            subset = [r for r in summary if r["mode"] == mode and r["dim"] == dim]
            separate.append(min(subset, key=lambda r: (-r["top2"], -r["learned"], r["dev_mse"], abs(r["level"]))))
        for level in LEVELS:
            subset = [r for r in summary if (r["mode"], r["level"]) == (mode, level)]
            assert len(subset) == 3
            shared.append(dict(mode=mode, level=level, multiplier=multiplier(level),
                               top2_512=subset[0]["top2"], top2_1024=subset[1]["top2"], top2_2048=subset[2]["top2"],
                               top2_total=sum(r["top2"] for r in subset), learned_total=sum(r["learned"] for r in subset),
                               dev_mse=float(np.mean([r["dev_mse"] for r in subset]))))
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in (("folds", rows), ("grid", summary), ("separate", separate), ("shared", shared)):
        write_csv(dest / f"{name}.csv", data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--report", type=Path)
    p.add_argument("--check", action="store_true")
    opt = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    meta = protocol()
    experiment.self_check(meta["c"])
    print("CHECK same 54 frozen splits and 5 reference C values per method", flush=True)
    if opt.check:
        return
    manifest = opt.out / "manifest.json"
    if manifest.exists() or opt.report:
        assert base.read(manifest) == meta
    else:
        opt.out.mkdir(parents=True, exist_ok=True)
        base.write_json(manifest, meta)
    if opt.report:
        summarize(opt.out, opt.report, meta, base.stamp(manifest))
        return
    assert torch.cuda.get_device_name() == meta["gpu"]
    assert str(torch.__version__) == meta["torch"] and np.__version__ == meta["numpy"]
    torch.cuda.set_per_process_memory_fraction(0.25)
    fit(opt.out, meta, base.stamp(manifest))


if __name__ == "__main__":
    main()
