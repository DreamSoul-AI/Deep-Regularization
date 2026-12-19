"""Compare 32 and 64 primal steps at the same ADMM update count."""

import argparse
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch
import numpy as np

from . import compare_flow_pqi_dimension as experiment
from .search_flow_xor_c_by_rows import write_csv


run = experiment.run
base = run.base
DIM = 2048
OLD = Path(".tmp/flow-pqi-dimension-20261215/results")
BASE_STEPS = run.PROX_STEPS[-1]
OUTER = frozenset(2 * step for step in run.PROX_STEPS)
OBSERVE = tuple(2 * step for step in run.STEPS)
PROBES = frozenset(2 * step for step in run.PROBES)


def cases():
    for name, dim, case, train, dev, identity in experiment.cases():
        if dim == DIM:
            yield name, case, train, dev, identity


def protocol():
    old_path = OLD / "manifest.json"
    old = base.read(old_path)
    assert old == experiment.protocol()
    assert BASE_STEPS == 6000 and len(OUTER) == 188
    sources = {}
    for name, _, _, _, _ in cases():
        sample = OLD / f"{name}-original.json"
        reference = base.read(sample)
        source = old["sources"][name]
        assert all(reference[k] == v for k, v in source.items())
        assert reference["manifest_sha256"] == base.stamp(old_path)
        sources[name] = dict(**source, reference_sha256=base.stamp(sample))
    assert len(sources) == 18
    return dict(source=base.stamp(Path(__file__)), reference=base.stamp(old_path), sources=sources,
                long_outer=sorted(OUTER),
                **{k: old[k] for k in ("c", "rho", "steps", "lr", "dropout", "gpu", "torch", "numpy")})


def indices(endpoints):
    offset = endpoints[-1]
    return [
        index
        for start, end in zip((0, *endpoints[:-1]), endpoints, strict=True)
        for group in (range(start, end), range(offset + start, offset + end))
        for index in group
    ]


def extended_paths(x, y, rng, steps):
    assert steps == 2 * BASE_STEPS
    common = run.ORIGINAL_PATHS(x, y, rng, BASE_STEPS)
    extra = run.ORIGINAL_PATHS(x, y, rng, BASE_STEPS)
    order = torch.tensor(indices(run.PROX_STEPS), device=x.device)
    return tuple(torch.cat((a, b)).index_select(0, order) for a, b in zip(common, extra, strict=True))


def extended_branch(model, opt, c, tx, ty, vx, vy, perm, t, yt):
    cols = np.argsort(perm)[:2].tolist()
    points, updates, probes = [], [], []
    steps = sorted(OUTER)

    @torch.no_grad()
    def update(m, z, u, passed_c, *, soft_threshold=True):
        assert passed_c == c and soft_threshold
        step = steps[len(updates)]
        before = z.ne(0)
        a = m.column_norm()
        cut = (c / (a + 1e-8)).clamp(*run.core.SOFT_PENALTY_BOUNDS) / run.core.RHO
        support = (m.gate + u).abs() > cut
        run.prior.paired.original_update(m, z, u, c)
        assert torch.equal(support, z.ne(0))
        updates.append(dict(step=step, median_threshold=cut.median().item(), active_z=int(z.count_nonzero()),
                            truth_z=z[cols].tolist(), truth_flips=int((support[cols] != before[cols]).sum())))

    @torch.no_grad()
    def observe(step, z, u, old_z, old_u):
        g, a = model.gate.detach(), model.column_norm()
        score = g.abs() * a
        order = score.argsort(descending=True, stable=True)
        rival = next(j for j in order[:3].tolist() if j not in cols)
        point = dict(step=step, g=g[cols].tolist(), a=a[cols].tolist(),
                     ranks=(order.argsort()[cols] + 1).tolist(),
                     margin=(score[cols].min() - score[rival]).item())
        if step:
            assert updates[-1]["step"] == step
            point.update(updates[-1])
        points.append(point)
        if step in PROBES:
            probes.append(dict(step=step, **run.prior.permutation_probe(model, vx, vy, perm)))

    with patch.object(run.core, "update_ratio_admm", update), patch.object(run.core, "cached_training_paths", extended_paths):
        run.core.fit_label_segment_cuda(
            model, tx, ty, opt, run.recipe.constant(opt), torch.Generator().manual_seed(77),
            2 * BASE_STEPS, c=c, objective=run.core.clean_y_objective, raw_features=True,
            observe=observe, observed_steps=OBSERVE, admm_update_ready=lambda step, _z, _u: step in OUTER,
        )
    assert tuple(p["step"] for p in points) == OBSERVE
    assert {p["step"] for p in probes} == PROBES
    assert [u["step"] for u in updates] == steps
    final = run.prior.paired.readout(model, perm, vx, vy, t, yt)
    assert final["effective"]["truth_ranks"] == points[-1]["ranks"]
    return dict(final=final, points=points, probes=probes, updates=updates)


def fit(out, meta, stamp):
    tensor = dict(dtype=torch.float32, device="cuda")
    for name, case, train, dev, _ in cases():
        source = meta["sources"][name]
        path = out / f"{name}.json"
        if path.exists():
            saved = base.read(path)
            assert saved["manifest_sha256"] == stamp and saved["source"] == source
            continue
        print("WARM", name, flush=True)
        x, y, vx, vy = experiment.inputs(case, train, dev)
        assert run.grid.digest(dict(x=x, y=y)) == source["fit_sha256"]
        assert run.grid.digest(dict(x=vx, y=vy)) == source["dev_sha256"]
        tx, ty = torch.as_tensor(x, **tensor), torch.as_tensor(2 * y - 1, **tensor)[:, None]
        vx, vy = torch.as_tensor(vx, **tensor), torch.as_tensor(2 * vy - 1, **tensor)[:, None]
        perm = case["permutation"]
        model = run.grid.parent.make_model(DIM).cuda()
        opt, _ = run.recipe.warmup(model, tx, ty, vx, 1500, 3000)
        state, opt_state = deepcopy(model.state_dict()), deepcopy(opt.state_dict())
        t, yt = run.recipe.label_noise(vy, 691, 4)
        warm = run.prior.paired.readout(model, perm, vx, vy, t, yt)
        plain = run.branch(model, opt, "original", meta["c"], tx, ty, vx, vy, perm, t, yt)
        model.load_state_dict(state)
        opt.load_state_dict(deepcopy(opt_state))
        extended = extended_branch(model, opt, meta["c"], tx, ty, vx, vy, perm, t, yt)
        assert plain["points"][0] == extended["points"][0] and plain["probes"][0] == extended["probes"][0]
        assert warm["effective"]["truth_ranks"] == plain["points"][0]["ranks"]
        old_path = OLD / f"{name}-original.json"
        assert base.stamp(old_path) == source["reference_sha256"]
        old = base.read(old_path)
        match = old["warm"] == warm and all(plain[k] == old[k] for k in ("final", "points", "probes", "updates"))
        base.write_json(path, dict(source=source, manifest_sha256=stamp, warm=warm, archive_match=match,
                                   inner32=plain, inner64=extended))
        print("DONE", name, plain["final"]["effective"]["truth_ranks"],
              extended["final"]["effective"]["truth_ranks"], "archive_match", match, flush=True)
        del model, opt, state, opt_state


def summarize(out, dest, meta, stamp):
    rows = []
    for name, case, _, _, identity in cases():
        path = out / f"{name}.json"
        record = base.read(path)
        assert record["manifest_sha256"] == stamp and record["source"] == meta["sources"][name]
        pair = record["inner32"], record["inner64"]
        assert pair[0]["points"][0] == pair[1]["points"][0] and pair[0]["probes"][0] == pair[1]["probes"][0]
        row = dict(**identity, archive_match=record["archive_match"], path=path.as_posix(), sha256=base.stamp(path))
        for scale, q in enumerate(pair, start=1):
            scores = q["final"]["effective"]["scores"]
            assert run.prior.paired.ranking(np.array(scores), case["permutation"]) == q["final"]["effective"]
            assert tuple(p["step"] for p in q["updates"]) == tuple(scale * s for s in run.PROX_STEPS)
            r1, r2 = q["final"]["effective"]["truth_ranks"]
            assert [r1, r2] == q["points"][-1]["ranks"]
            probe = q["probes"][-1]
            effect = float(np.mean(probe["truth"]["deltas"]) - max(abs(np.mean(p["deltas"])) for p in probe["noise"]))
            prefix = f"inner{32 * scale}"
            row.update({f"{prefix}_{k}": v for k, v in dict(
                r1=r1, r2=r2, hit=int(max(r1, r2) <= 2), learned=int(effect > .1), probe_margin=effect,
                score_margin=q["points"][-1]["margin"], dev_mse=q["final"]["dev"],
                first_z=q["updates"][0]["active_z"],
                tail_truth_flips=sum(u["truth_flips"] for u in q["updates"][-32:]),
            ).items()})
        row["hit_delta"] = row["inner64_hit"] - row["inner32_hit"]
        rows.append(row)
    dest.mkdir(parents=True, exist_ok=True)
    write_csv(dest / "folds.csv", rows)
    print("Top2 32/64", sum(r["inner32_hit"] for r in rows), sum(r["inner64_hit"] for r in rows),
          "gained", sum(r["hit_delta"] == 1 for r in rows), "lost", sum(r["hit_delta"] == -1 for r in rows),
          "archive matches", sum(r["archive_match"] for r in rows), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    meta = protocol()
    assert indices((2, 3)) == [0, 1, 3, 4, 2, 5]
    order = indices(run.PROX_STEPS)
    assert [i for i in order if i < BASE_STEPS] == list(range(BASE_STEPS))
    assert [i for i in order if i >= BASE_STEPS] == list(range(BASE_STEPS, 2 * BASE_STEPS))
    print("CHECK 18 paired splits, 188 outer updates and nested minibatch paths", flush=True)
    if args.check:
        return
    manifest = args.out / "manifest.json"
    if manifest.exists() or args.report:
        assert base.read(manifest) == meta
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        base.write_json(manifest, meta)
    if args.report:
        summarize(args.out, args.report, meta, base.stamp(manifest))
        return
    assert torch.cuda.get_device_name() == meta["gpu"]
    assert str(torch.__version__) == meta["torch"] and np.__version__ == meta["numpy"]
    torch.cuda.set_per_process_memory_fraction(.25)
    fit(args.out, meta, base.stamp(manifest))


if __name__ == "__main__":
    main()
