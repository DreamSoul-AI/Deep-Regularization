"""Compare fixed feature masks in the same initialized downstream MLP."""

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
from . import run_downstream_expansion_matrix as matrix


def model_for(width, outputs):
    return torch.nn.Sequential(
        torch.nn.Linear(width, 128), torch.nn.SiLU(), torch.nn.Dropout(.1),
        torch.nn.Linear(128, 128), torch.nn.SiLU(), torch.nn.Dropout(.1),
        torch.nn.Linear(128, outputs),
    )


def tensor_stamp(values):
    """Fingerprint tensor names, shapes, dtypes and ordered raw bytes."""
    digest = sha256()
    for key, values_tensor in values.items():
        tensor = values_tensor.detach().cpu().contiguous()
        digest.update(f"{key}:{list(tensor.shape)}:{tensor.dtype}\n".encode())
        digest.update(memoryview(tensor.numpy()).cast("B"))
    return digest.hexdigest()


def initial_model(folder, width, outputs, seed):
    path = folder/f"init-{seed}.pt"
    if not path.exists():
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            state = model_for(width, outputs).state_dict()
        temp = path.with_suffix(".partial")
        torch.save(state, temp)
        temp.replace(path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    return state, dict(initial_weights_sha256=tensor_stamp(state),
                       checkpoint=path.name, checkpoint_sha256=matrix.stamp(path))


def selections(record_path, data, methods, dataset):
    records = {}
    for method in methods:
        path = record_path/f"{method}.json"
        result = matrix.checked_result(matrix.read(path), dict(dataset=dataset, method=method, **data), path)
        records[method] = dict(columns=sorted(result["columns"]), origin_sha256=matrix.stamp(path),
                               original_count=sum(j < data["original_width"] for j in result["columns"]))
    full = matrix.read(record_path/"all.json")
    lr = max(full["validation"], key=lambda item: item["validation_objective"])["lr"]
    return records, lr


def fit(model, state, x_train, y_train, x_test, y_test, batches, seed, lr, data):
    model.load_state_dict(state)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, fused=True)
    regression = data["task"] == "regression"
    criterion = torch.nn.MSELoss() if regression else torch.nn.CrossEntropyLoss()
    torch.cuda.manual_seed(seed)
    model.train()
    for batch in batches:
        pred = model(x_train[batch])
        loss = criterion(pred[:, 0] if regression else pred, y_train[batch])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    dropout_state = tensor_stamp({"dropout_final": torch.cuda.get_rng_state()})
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite MLP objective")
    model.eval()
    with torch.no_grad():
        outcome = torch.cat([model(chunk) for chunk in x_test.split(8192)])
    if regression:
        error = (outcome[:, 0]-y_test).square().mean().sqrt().item()*data["target_scale"]
        metrics = {"rmse": error}
    else:
        metrics = {"accuracy": (outcome.argmax(dim=1) == y_test).float().mean().item()}
        if data["task"] == "binary":
            score = (outcome[:, 1]-outcome[:, 0]).cpu().numpy()
            metrics["auroc"] = float(base.roc_auc_score(y_test.cpu().numpy(), score))
    if not all(np.isfinite(list(metrics.values()))):
        raise FloatingPointError("Non-finite test metric")
    return metrics, dropout_state


def checked_result(result, contract):
    if result["contract"] != contract:
        raise ValueError("Result belongs to another initialization or random stream")
    return result


def run(folder, x, y, meta, ranks, lr, manifest_sha, read_only):
    outputs = 1 if meta["task"] == "regression" else int(y["train"].max())+1
    checkpoints = [initial_model(folder, meta["expanded_width"], outputs, seed)
                   for seed in base.EVAL_SEEDS]
    if read_only:
        x_train = y_train = x_test = y_test = None
    else:
        x_train, x_test = (torch.from_numpy(x[part]).cuda() for part in ("train","test"))
        y_train, y_test = (torch.from_numpy(y[part]).cuda() for part in ("train","test"))
    for seed, (state, receipt) in zip(base.EVAL_SEEDS, checkpoints, strict=True):
        mask_results = {}
        if read_only:
            batch_info = matrix.read(folder/f"batches-{seed}.json")
        else:
            generator = torch.Generator(device="cuda").manual_seed(seed)
            batches = torch.randint(len(y_train), (base.MLP_STEPS,1024), generator=generator, device="cuda")
            batch_info = dict(batch_seed=seed, batches_sha256=tensor_stamp({"batches":batches}))
            matrix.lock(folder/f"batches-{seed}.json", batch_info)
        for method, selection in ranks.items():
            columns = selection["columns"]
            signature = tuple(columns)
            contract = dict(seed=seed, dropout_seed=seed, steps=base.MLP_STEPS, lr=lr,
                            manifest_sha256=manifest_sha, **receipt, **batch_info, **selection)
            path = folder/f"{method}-seed{seed}.json"
            if path.exists() or read_only:
                record = checked_result(matrix.read(path), contract)
            else:
                start = perf_counter()
                if signature in mask_results:
                    previous = mask_results[signature]
                    result, dropout = previous["test"], previous["dropout_final_sha256"]
                    reused = previous["method"]
                else:
                    mask = torch.zeros(meta["expanded_width"], dtype=torch.bool, device="cuda")
                    mask[columns] = True
                    model = model_for(meta["expanded_width"],outputs).cuda()
                    result, dropout = fit(model, state, x_train*mask, y_train, x_test*mask, y_test,
                                          batches,seed,lr,meta)
                    reused = None
                record = dict(contract=contract, method=method, test=result, dropout_final_sha256=dropout,
                              reused_exact_mask_from=reused, seconds=perf_counter()-start)
                matrix.write(path, record)
                print(folder.name, method, seed, result, f"{record['seconds']:.1f}s", flush=True)
            if signature in mask_results and record["test"] != mask_results[signature]["test"]:
                raise ValueError("Identical masks produced different metrics")
            mask_results[signature] = record
            yield record
        if len({record["dropout_final_sha256"] for record in mask_results.values()}) != 1:
            raise ValueError(f"Random streams drifted in {folder.name} seed {seed}")


def csv_write(path, rows):
    temp = path.with_suffix(".partial")
    with temp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def case_summary(dataset, meta, ranks, names, records):
    context = dict(dataset=dataset, expansion=meta["expansion"], fraction=meta["expansion_fraction"])
    metric = dict(binary="auroc", multiclass="accuracy", regression="rmse")[meta["task"]]
    features, results = [], []
    for method, selection in ranks.items():
        columns = selection["columns"]
        reference = set(ranks["flow"]["columns"])
        jaccard = len(reference.intersection(columns))/len(reference.union(columns))
        seeds = [r for r in records if r["method"] == method]
        values = [r["test"][metric] for r in seeds]
        results.append(dict(**context, method=method, metric=metric, mean=mean(values),
                            stdev=stdev(values), seeds=len(seeds), lr=seeds[0]["contract"]["lr"],
                            original_count=selection["original_count"], jaccard_vs_flow=jaccard,
                            exact_reused_runs=sum(r["reused_exact_mask_from"] is not None for r in seeds)))
        for i in columns:
            if i < meta["original_width"]:
                label, kind = names[i], "original"
            elif meta["secondorder_pairs"] is None:
                label, kind = f'noise_{i-meta["original_width"]}', "noise"
            else:
                j,k = meta["secondorder_pairs"][i-meta["original_width"]]
                label, kind = f"{names[j]} * {names[k]}", "product"
            features.append(dict(**context, method=method, input_index=i, feature_type=kind, feature=label))
    return results, features


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pilot", type=Path, required=True)
    cli.add_argument("--rankings", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--report", action="store_true")
    args = cli.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    previous = matrix.read(args.rankings/"manifest.json")
    methods = previous["methods"]
    manifest_path = out/"manifest.json"
    matrix.lock(manifest_path, dict(
        source_manifest=matrix.stamp(args.rankings/"manifest.json"), code=matrix.stamp(Path(__file__)),
        data_loader=matrix.stamp(Path(base.__file__)), torch=str(torch.__version__),
        datasets=previous["datasets"], conditions=previous["conditions"], methods=methods,
        seeds=list(base.EVAL_SEEDS), steps=base.MLP_STEPS, batch_size=1024,
        input_policy="all models use full original column positions; only the feature mask varies",
        lr_policy="per setting, use the learning rate chosen by the original full-input MLP on validation",
        checkpoint_policy="evaluate the common final step",
    ))
    if not (args.check or args.report):
        torch.cuda.set_per_process_memory_fraction(.35)
    summary, features = [], []
    for dataset in previous["datasets"]:
        names = [c for c in base.pd.read_csv(args.pilot/"data"/dataset/"train.csv", nrows=0).columns if c != "target"]
        for expansion,fraction in previous["conditions"]:
            folder = out/f"{dataset}-{expansion}-{round(fraction*100)}"
            folder.mkdir(exist_ok=True)
            prior = args.rankings/folder.name
            x,y,meta = base.load_case(args.pilot/"data",dataset,expansion=expansion,fraction=fraction)
            if meta != matrix.read(prior/"data.json"):
                raise ValueError(f"Train, validation or test input changed: {folder.name}")
            ranks,lr = selections(prior,meta,methods,dataset)
            matrix.lock(folder/"protocol.json", dict(data=meta, selections=ranks, lr=lr,
                                                     input_names=names))
            if args.check:
                print("CHECKED",folder.name,lr,meta["split_sha256"],flush=True)
                continue
            records = list(run(folder,x,y,meta,ranks,lr,matrix.stamp(manifest_path),args.report))
            case,selected = case_summary(dataset,meta,ranks,names,records)
            summary.extend(case)
            features.extend(selected)
            csv_write(out/"summary.csv",summary)
            csv_write(out/"selected-features.csv",features)
    if not args.check and len(summary) != 84:
        raise ValueError(f"Expected 84 paired method results, found {len(summary)}")


if __name__ == "__main__":
    main()
