"""Extend the three matched downstream benchmark datasets to both expansions."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import torch
import numpy as np

from . import run_downstream_baselines as base
from . import ranking_lassoflexnet as flex
from src.deep_regularization import lassoflexnet


CASES = (("random_feats", .5), ("random_feats", .75),
         ("secondorder_feats", .5), ("secondorder_feats", .75))
METHODS = ("lassonet", "flex", "flow", "all", "rf", "xgb", "univariate")
FLOW_COMMIT = "996f221b4e756d91afd57fec808e7b9f49a8d9c3"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def stamp(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, value):
    temporary = path.with_suffix(".partial")
    base.write_json(temporary, value)
    temporary.replace(path)


def lock(path, value):
    if path.is_file():
        if read(path) != value:
            raise ValueError(f"Protocol changed at {path}")
    else:
        write(path, value)


def checked_result(result, info, path):
    if any(result.get(key) != value for key, value in info.items()):
        raise ValueError(f"Result metadata mismatch: {path}")
    columns = result["columns"]
    expected = info["expanded_width"] if info["method"] == "all" else info["original_width"]
    if (result.get("status") != "ok" or len(columns) != expected or len(set(columns)) != expected
            or not all(0 <= j < info["expanded_width"] for j in columns)
            or [r["seed"] for r in result["evaluation"]] != list(base.EVAL_SEEDS)
            or [r["lr"] for r in result["validation"]] != list(base.MLP_RATES)):
        raise ValueError(f"Result does not match the frozen downstream budget: {path}")
    selector = result["selector"]
    if info["method"] in ("lassonet", "flex"):
        candidates = [r["penalty"] for r in selector["path"] if r["penalty"] > 0]
        if selector["selected_lambda"] not in candidates:
            raise ValueError(f"Missing positive selected penalty: {path}")
        if info["method"] == "flex" and "auto_calibration" not in selector:
            raise ValueError(f"Missing Auto calibration: {path}")
    return result


def reuse_pilot(source, info):
    if (info["expansion"], info["expansion_fraction"]) != CASES[0]:
        return None
    name = f'{info["dataset"]}-{info["method"]}'
    path = source/"results"/f"{name}.json"
    if not path.is_file():
        return None
    old = read(path)
    if old.get("status") != "ok":
        return None
    historical_info = {k: v for k,v in info.items()
                       if k not in ("expansion", "expansion_fraction", "secondorder_pairs")}
    checked_result(old, historical_info, path)
    rank_path = source/"results"/f"{name}-selection.json"
    if read(rank_path) != dict(columns=old["columns"], selector=old["selector"]):
        raise ValueError(f"Pilot selection changed: {rank_path}")
    return dict(**(old | info), provenance=dict(kind="local-pilot", path=path.as_posix(),
                                               sha256=stamp(path), ranking_sha256=stamp(rank_path)))


def compute(source, folder, x, y, info):
    method = info["method"]
    path = folder/f"{method}.json"
    if path.exists():
        return checked_result(read(path), info, path)
    prior = reuse_pilot(source, info)
    if prior is not None:
        write(path, prior)
        print(f"REUSED {folder.name}/{method}", flush=True)
        return prior
    start = perf_counter()
    rank_path = folder/f"{method}-selection.json"
    if rank_path.is_file():
        rank = read(rank_path)
        if rank["info"] != info:
            raise ValueError(f"Stale rank cache: {rank_path}")
        columns, selector = np.asarray(rank["columns"]), rank["selector"]
    else:
        print(f"SELECT {folder.name}/{method}", flush=True)
        columns, selector = base.select_features(method, x, y, info, source)
        write(rank_path, dict(info=info, columns=columns.tolist(), selector=selector))
    print(f"RETRAIN {folder.name}/{method}", flush=True)
    downstream = base.downstream(x, y, columns, info)
    result = dict(**info, status="ok", columns=columns.tolist(), selector=selector,
                  **downstream, seconds=perf_counter()-start, provenance=dict(kind="new-local-run"))
    checked_result(result, info, path)
    write(path, result)
    return result


def report(folder, records):
    rows = []
    for r in records:
        metric = dict(binary="auroc", multiclass="accuracy", regression="rmse")[r["task"]]
        values = [s["test"][metric] for s in r["evaluation"]]
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite metric for {r['dataset']}/{r['method']}")
        rows.append(dict(dataset=r["dataset"], expansion=r["expansion"], fraction=r["expansion_fraction"],
                         method=r["method"], metric=metric, mean=mean(values), stdev=stdev(values),
                         accuracy=mean(s["test"]["accuracy"] for s in r["evaluation"])
                         if r["task"] == "binary" else "",
                         selected_lambda=r["selector"].get("selected_lambda"),
                         provenance=r["provenance"]["kind"], split_sha256=r["split_sha256"]))
    with (folder/"summary.partial").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (folder/"summary.partial").replace(folder/"summary.csv")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--report", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    source, out = args.source.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    pilot = read(source/"results/manifest.json")
    common = dict(selector_seed=base.SELECTOR_SEED, positive_path_budget=base.POSITIVE_PATH_SIZE,
                  mlp_eval_seeds=list(base.EVAL_SEEDS), mlp_steps=base.MLP_STEPS,
                  downstream_rates=list(base.MLP_RATES), flow_source_commit=FLOW_COMMIT)
    if any(pilot.get(k) != v for k,v in common.items()):
        raise ValueError("The legacy pilot has a different Auto or downstream budget")
    lock(out/"manifest.json", dict(**common, datasets=list(base.DATASETS), methods=list(METHODS),
                                   conditions=[list(case) for case in CASES], torch=str(torch.__version__),
                                   pilot_manifest=stamp(source/"results/manifest.json"),
                                   source_sha256={Path(m.__file__).name: stamp(Path(m.__file__))
                                                  for m in (base, flex, lassoflexnet)},
                                   flow_file=stamp(source/"pinned/experiments/ours_vs_lasso/multiclass_flow.py"),
                                   runner=stamp(Path(__file__))))
    if not (args.check or args.report):
        torch.cuda.set_per_process_memory_fraction(.35)
    records = []
    for dataset in base.DATASETS:
        split = None
        for expansion, fraction in CASES:
            x,y,info = base.load_case(source/"data", dataset, expansion=expansion, fraction=fraction)
            if split is not None and info["split_sha256"] != split:
                raise ValueError(f"Data split changed across feature expansions: {dataset}")
            split = info["split_sha256"]
            folder = out/f"{dataset}-{expansion}-{round(100*fraction)}"
            folder.mkdir(exist_ok=True)
            lock(folder/"data.json", info)
            if args.check:
                count = sum(reuse_pilot(source, dict(dataset=dataset,method=m,**info)) is not None for m in METHODS)
                print(folder.name, info["expanded_width"], split, f"{count} reusable", flush=True)
                continue
            for method in METHODS:
                metadata = dict(dataset=dataset,method=method,**info)
                if args.report:
                    path = folder/f"{method}.json"
                    result = checked_result(read(path),metadata,path)
                else:
                    result = compute(source,folder,x,y,metadata)
                records.append(result)
                report(out, records)
                print("DONE", folder.name, method, result["provenance"]["kind"], flush=True)
    if not args.check and len(records) != 84:
        raise ValueError(f"Expected 84 results, found {len(records)}")


if __name__ == "__main__":
    main()
