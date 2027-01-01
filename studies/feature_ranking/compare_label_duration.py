"""Paired classification study, warm-up length x sparse training length.

Run from repo root with the previous Dec 19 inputs. No training on import or by
default. Use --run only inside a registered single-GPU worker.
"""
import argparse
import csv
from copy import deepcopy
import gc
from hashlib import sha1, sha256
import json
import math
from pathlib import Path
import time

import torch
import numpy as np

from . import compare_discrete_label_extended as base
from . import ranking_flow_seed_duration as duration
from . import compare_flow_postwarm_paired as checks
from .compare_discrete_label_extended import ARMS, core, fingerprint, shared

HISTORY = Path(".tmp/discrete-label-extended-20261219")
DATA = Path(".tmp/downstream-baselines-auto-20261211/data")
WIDE = Path(".tmp/downstream-wide-matrix-20261217")
REAL = ["covtype-random_feats-75", "covtype-random_feats-50",
        "covtype-secondorder_feats-50", "covtype-secondorder_feats-75"]
CASES = REAL + [f"{task}-1024-fold{fold}" for fold in range(6) for task in ("ring", "xor")]
WARM = (3000, 12000)
POST = (0, 6000, 12000, 18000, 24000)
EVALUATE = (0, 6000, 24000)
read = duration.read
write = shared.write_json


def require(ok, message):
    if not ok:
        raise ValueError(message)


def file_hash(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def preflight():
    """Verify archives, input identities and identical MLP RNG streams on CPU."""
    evidence = {}
    for rec in read(HISTORY / "source-snapshots.json"):
        src, snap = Path(rec["original"]), Path(rec["snapshot"])
        require(file_hash(snap) == rec["sha256"] and src.read_text(encoding="utf8") ==
                snap.read_text(encoding="utf8"), f"Historical source changed: {src}")
    for name in CASES:
        src = HISTORY / name
        contract = read(src / "contract.json")
        meta = contract["metadata"]
        is_real = name in REAL
        if not is_real:
            require(file_hash(Path(meta["source_512"])) == meta["source_sha256"], name)
        else:
            for s in (1, 2, 3):
                require((WIDE / name / f"init-{s}.pt").is_file(), "Missing MLP initial state")
        states = {}
        for arm in ARMS:
            old = read(src / f"{arm}.json")
            grid = old["candidates"]
            chosen = min(range(3), key=lambda i: grid[i]["validation_loss"])
            require(old["contract"] == contract and old["arm"] == arm and len(grid) == 3
                    and old["selected"] == grid[chosen] and old["selected_c"] == grid[chosen]["c"]
                    and old["warmup"]["steps"] == 3000 and grid[chosen]["training"]["steps"] == 6000,
                    f"Invalid reference {name} {arm}")
            for ext in ("json", "pt"):
                p = src / f"{arm}.{ext}"
                evidence[str(p)] = file_hash(p)
            if is_real:
                for seed in (1, 2, 3):
                    p = src / "downstream" / f"{arm}-seed{seed}.json"
                    item = read(p)
                    require(item["contract"]["columns"] == old["selected"]["columns"]
                            and item["contract"]["metadata"] == meta, str(p))
                    compare_streams(states, item)
                    evidence[str(p)] = file_hash(p)
    return evidence


def compare_streams(states, item):
    c = item["contract"]
    key = (c["initial_weights_sha256"], [(v["epoch"], v["batch_rng"], v["dropout"])
                                        for v in item["validation"]])
    require(states.setdefault(c["seed"], key) == key, "Mismatched downstream initialization or streams")
    chosen = max(item["validation"], key=lambda v: v["scores"]["accuracy"])
    require(item["selected_epoch"] == chosen["epoch"], "MLP selection mismatch")


def load_inputs(name):
    """Construct exactly the recorded arrays. Validate before GPU allocation."""
    meta = read(HISTORY / name / "contract.json")["metadata"]
    if name in REAL:
        x, y, actual = base.tabular.load_case(DATA, "covtype", expansion=meta["expansion"],
                                             fraction=meta["expansion_fraction"])
        actual["array_sha256"] = {kind: {k: fingerprint(v) for k, v in values.items()}
                                  for kind, values in (("x", x), ("y", y))}
        require(meta == json.loads(json.dumps(actual)), f"Covertype data changed: {name}")
        return x, y, None
    rng = np.random.default_rng(np.random.SeedSequence([0, 512, int(meta["task"] == "ring")]))
    stock = (2 * rng.random((1000, 1536)) - 1).astype(np.float32)
    with np.load(meta["source_512"], allow_pickle=False) as case:
        raw = np.column_stack((case["x"].astype(np.float32), stock[:, :512]))
        labels = case["y"].copy()
        fit = np.random.default_rng(15).permutation(case["train"])
        split = dict(train=fit[128:], val=fit[:128], test=case["test"].copy())
    order = np.asarray(meta["permutation"])
    require(fingerprint(raw) == meta["raw_x_sha256"] and fingerprint(labels) == meta["y_sha256"]
            and np.flatnonzero(order < 2).tolist() == meta["support"]
            and {k: fingerprint(v) for k, v in split.items()} == meta["split_sha256"], name)
    full = raw[:, order].copy()
    return ({k: full[v] for k, v in split.items()}, {k: labels[v] for k, v in split.items()}, meta["support"])


def path_check(k, device):
    """Verify every random input in the short prefix; never fit during preflight."""
    labels = torch.arange(129, device=device) % k
    for n, m, seed, drop in ((3000, 12000, 17, .5), (6000, 24000, 93, 0.)):
        short = shared.draw_paths(labels, n, 8, seed, drop, classes=k)
        long = shared.draw_paths(labels, m, 8, seed, drop, classes=k)
        require(all(torch.equal(s, l[:n]) for s, l in zip(short, long)), f"RNG prefix mismatch K={k}")


def measure(model, arm, x, y, support, aux=None):
    result = base.features_readout(model, 54 if support is None else 2, support, *(aux or ()))
    result["validation_loss"] = shared.validation(model, arm, x["val"], y["val"])
    require(math.isfinite(result["validation_loss"]), "Non-finite validation")
    return result


def verify_ranking(record, support):
    ordered = sorted(range(len(record["scores"])), key=lambda i: -record["scores"][i])
    require(all(math.isfinite(x) for x in record["scores"]), "Nonfinite ranking")
    if support is None:
        require(record["columns"] == sorted(ordered[:54]), "Covertype ranking changed")
    else:
        require(record["truth_ranks"] == [ordered.index(i)+1 for i in support], "Truth ranks changed")


def one_run(name, arm, warm, initial, x, y, support):
    start = time.perf_counter()
    model = deepcopy(initial) if arm == ARMS[1] else base.CategoricalLabelEndpoint(initial, initial.classes).cuda()
    opt = core.cuda_optimizer(model.parameters())
    old = read(HISTORY / name / f"{arm}.json") if warm == 3000 else None
    shared.train_segment(model, arm, x["train"], y["train"], opt, warm, seed=17, dropout=.5)
    points = {"0": measure(model, arm, x, y, support)}
    with torch.no_grad():
        grid = base.flow_penalties(model).tolist()
    if old:
        require(grid == [p["c"] for p in old["candidates"]] and
                points["0"]["scores"] == old["warmup"]["scores"], f"Warm-up replay mismatch {name} {arm}")
    warm_state, warm_opt = deepcopy(model.state_dict()), deepcopy(opt.state_dict())
    losses = [p["validation_loss"] for p in old["candidates"]] if old else [None] * 3
    best = None
    for i in ([old["selected_index"]] if old else range(3)):
        model.load_state_dict(warm_state)
        opt.load_state_dict(deepcopy(warm_opt))
        _, z, u = shared.train_segment(model, arm, x["train"], y["train"], opt, 6000, seed=93, c=grid[i])
        result = measure(model, arm, x, y, support, (z, u))
        loss = result["validation_loss"]
        if old:
            require(abs(loss - losses[i]) <= 1.e-6, "Replayed validation loss mismatch")
        else:
            losses[i] = loss
        if best is None or loss < best[0]:
            best = (loss, i, deepcopy(model.state_dict()), deepcopy(opt.state_dict()),
                    (z.clone(), u.clone()), result)
    _, selected, state, optimizer, aux, points["6000"] = best
    require(selected == int(np.argmin(losses)), "Auto C mismatch")
    model.load_state_dict(state)
    opt.load_state_dict(optimizer)
    del best, warm_state, warm_opt, state, optimizer
    replay = None
    if old:
        replay = checks.compare_checkpoint(model, *aux, HISTORY / name / f"{arm}.pt")
        require(replay["within_tolerance"] and points["6000"]["scores"] == old["selected"]["scores"],
                f"Baseline replay mismatch {name} {arm}")
    c = grid[selected]
    for offset in (6000, 12000, 18000):
        _, z, u = duration.continue_segment(model, arm, x["train"], y["train"], opt, aux,
                                             offset=offset, steps=6000, seed=93, c=c)
        aux = z, u
        points[str(offset + 6000)] = measure(model, arm, x, y, support, aux)
    require({int(t["step"]) for t in opt.state.values()} == {warm + 24000}, "Wrong optimizer age")
    return dict(case=name, arm=arm, warm=warm, points=points, grid=grid, losses=losses,
                selected_c=c, replay=replay, seconds=time.perf_counter()-start)

def evaluate_case(out, name, x, y):
    """Reuse each exact feature mask with its original column positions and RNG stream."""
    meta = read(HISTORY / name / "contract.json")["metadata"]
    cached, streams = {}, {}
    for warm, post in [(3000, 6000), (3000, 24000), (12000, 6000), (12000, 24000),
                       (3000, 0), (12000, 0)]:
        folder = out / name / f"w{warm}-s{post}"
        folder.mkdir(parents=True, exist_ok=True)
        selections = {}
        for arm in ARMS:
            cols = read(out / name / f"{arm}-{warm}.json")["points"][str(post)]["columns"]
            selections[arm] = dict(selected=dict(columns=cols))
            for seed in (1, 2, 3):
                dest = folder / "downstream" / f"{arm}-seed{seed}.json"
                if dest.exists():
                    continue
                key = (seed, tuple(cols))
                prior = HISTORY / name / "downstream" / dest.name if (warm, post) == (3000, 6000) else cached.get(key)
                if prior:
                    rec = read(prior)
                    require(rec["contract"]["columns"] == cols, "Mask replay mismatch")
                    write(dest, dict(rec, arm=arm, reused_from=prior.as_posix()))
        base.common_downstream(folder, x, y, meta, selections, WIDE / name)
        for arm in ARMS:
            for seed in (1, 2, 3):
                dest = folder / "downstream" / f"{arm}-seed{seed}.json"
                rec = read(dest)
                compare_streams(streams, rec)
                cached.setdefault((seed, tuple(rec["contract"]["columns"])), dest)


def run_case(out, name):
    raw_x, raw_y, truth = load_inputs(name)
    x = {k: torch.from_numpy(v).cuda() for k, v in raw_x.items()}
    y = {k: torch.as_tensor(v, device="cuda", dtype=torch.long) for k, v in raw_y.items()}
    del raw_x, raw_y
    support = None if truth is None else torch.as_tensor(truth, device="cuda")
    torch.manual_seed(0)
    model = shared.make_gaussian_model(x["train"].shape[1], 7 if truth is None else 2).cuda()
    base.pretrain(model, x["train"], x["val"])
    for warm in WARM:
        for arm in ARMS:
            dest = out / name / f"{arm}-{warm}.json"
            if not dest.exists():
                print(f"{name} {arm} warm={warm}", flush=True)
                record = one_run(name, arm, warm, model, x, y, support)
                write(dest, record)
                print(f"Completed {dest.name} in {record['seconds']:.1f}s", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    if truth is None:
        evaluate_case(out, name, x, y)


def report(out, names):
    ranks, downstream = [], []
    for name in names:
        meta = read(HISTORY / name / "contract.json")["metadata"]
        streams = {}
        for warm in WARM:
            for arm in ARMS:
                rec = read(out / name / f"{arm}-{warm}.json")
                require((rec["case"], rec["arm"], rec["warm"]) == (name, arm, warm), name)
                require(rec["selected_c"] == rec["grid"][int(np.argmin(rec["losses"]))], "C selection")
                if warm == 3000:
                    require(rec["replay"]["within_tolerance"], "Rebuild mismatch")
                for post in POST:
                    pt = rec["points"][str(post)]
                    verify_ranking(pt, meta.get("support"))
                    c = rec["selected_c"] if post else None
                    if name in REAL:
                        if post not in EVALUATE:
                            continue
                        for seed in (1, 2, 3):
                            where = out / name / f"w{warm}-s{post}" / "downstream"
                            item = read(where / f"{arm}-seed{seed}.json")
                            compare_streams(streams, item)
                            require(item["contract"]["columns"] == pt["columns"]
                                    and item["contract"]["metadata"] == meta and item["contract"]["seed"] == seed,
                                    "Wrong downstream columns, seed or data")
                            downstream.append([name, arm, warm, post, c, seed, item["test"]["accuracy"],
                                               sum(col < 54 for col in pt["columns"]), item["selected_epoch"]])
                    else:
                        ranks.append([name, arm, warm, post, c, *pt["truth_ranks"],
                                      int(max(pt["truth_ranks"]) == 2), pt["validation_loss"]])
    require(len(ranks) == 30 * sum(n not in REAL for n in names) and
            len(downstream) == 54 * sum(n in REAL for n in names), "Missing paired records")
    for file, rows, tail in [
        ("ranking", ranks, ["rank_1", "rank_2", "both_top2", "validation_native"]),
        ("downstream", downstream, ["seed", "accuracy", "n_original", "epoch"])]:
        with (out / f"{file}.partial").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["case", "arm", "warm", "post", "C", *tail])
            w.writerows(rows)
        (out / f"{file}.partial").replace(out / f"{file}.csv")
    return {"cases": names, "rank_rows": len(ranks), "downstream_rows": len(downstream)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--run", action="store_true")
    args = p.parse_args()
    out = args.output
    require(out.resolve().is_relative_to(Path(".shared/artifacts").resolve()), "Use the shared project output")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sources = {str(path): file_hash(path) for path in (
        Path(__file__), *(Path(m.__file__) for m in (base, duration, shared, checks, core,
        base.tabular, base.fair, base.wide, base.paired, base.matrix)),
        Path("src/deep_regularization/discrete_label_flow.py"),
        Path("studies/feature_ranking/check_flow_fisher_init.py"))}
    contract = dict(history=preflight(), sources=sources, torch=str(torch.__version__), cases=CASES,
                    warm=list(WARM), post=list(POST), downstream=list(EVALUATE), arms=list(ARMS))
    protocol = out / "protocol.json"
    if protocol.exists():
        require(read(protocol) == contract, "Source or protocol changed since preflight")
    else:
        require(not args.run, "Preflight must run before starting a GPU worker")
    if not args.run:
        for k in (2, 7):
            path_check(k, "cpu")
        for name in CASES:
            if name not in REAL:
                load_inputs(name)
            else:
                meta = read(HISTORY / name / "contract.json")["metadata"]
                for filename, digest in meta["source_sha1"].items():
                    require(sha1((DATA / "covtype" / filename).read_bytes()).hexdigest() == digest,
                            f"Covertype source changed: {filename}")
        write(protocol, contract)
        print("Preflight passed: 16 cases, 48 baseline checkpoints, 36 MLP controls, RNG prefixes K=2,7.")
        return
    require(torch.cuda.is_available(), "CUDA required")
    torch.cuda.set_per_process_memory_fraction(.6)
    require(float((torch.ones(4, device="cuda") @ torch.ones(4, device="cuda"))) == 4, "CUDA smoke")
    for k in (2, 7):
        path_check(k, "cuda")
        shared.cuda_contracts(out, classes=k)
        duration.cuda_contracts(out, classes=k)
    for i, name in enumerate(CASES):
        if (out / "STOP").exists():
            raise SystemExit("Paused before " + name)
        if not (out / name / "verified.json").exists():
            run_case(out, name)
            gc.collect()
            torch.cuda.empty_cache()
        partial = report(out, CASES[:i + 1])
        write(out / name / "verified.json", partial)
        print("Verified", partial, flush=True)
    write(out / "completed.json", report(out, CASES))


if __name__ == "__main__":
    main()
