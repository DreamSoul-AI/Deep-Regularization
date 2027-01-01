"""Verify paired Flow Matching receipts and summarize final feature rankings."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median


RECIPES = {
    "original_cosine": "32-channel ResNet, cosine LR",
    "constant_all": "32-channel ResNet, constant LR",
    "wide_warmup_dropout": "32-channel MLP, dropout only in warm-up",
    "raw_delayed_threshold": "Raw-input MLP, delayed soft threshold",
}
PRETRAINING_DROPOUT_RECIPES = {
    "wide_warmup_dropout": "MLP, 60% feature dropout",
    "mlp_warmup_dropout50": "MLP, 50% feature dropout",
    "constant_all": "ResNet, no feature dropout",
    "resnet_warmup_dropout50": "ResNet, 50% feature dropout",
}
EXPANDED_RECIPES = {
    "wide_warmup_dropout": "32-channel MLP, 60% dropout in warm-up",
    "raw_delayed_threshold": "Raw-input MLP, delayed soft threshold",
    "resnet_warmup_dropout50": "32-channel ResNet, 50% dropout in warm-up",
    "constant_all": "32-channel ResNet, no dropout, 6k ADMM steps",
    "resnet_extended": "32-channel ResNet, no dropout, 12k ADMM steps",
}
MATCHED_BACKBONES = {
    "mlp_50": "32-channel MLP, 50% dropout in warm-up",
    "resnet_50": "32-channel ResNet, 50% dropout in warm-up",
    "mlp_0": "32-channel MLP, no dropout",
    "resnet_0": "32-channel ResNet, no dropout",
}
MATCHED_GATE_WARMUP = {
    "mlp_50": "Joint warm-up, 50% feature dropout",
    "mlp_gate_only_50": "Gate-only warm-up, 50% feature dropout",
    "mlp_0": "Joint warm-up, no dropout",
    "mlp_gate_only_0": "Gate-only warm-up, no dropout",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_endpoint(arm):
    endpoint = arm["history"][-1] if "history" in arm else arm["final"]
    scores = endpoint["scores"]
    assert len(scores) == 512
    top = endpoint["top_two_zero_based"]
    assert len(set(top)) == 2 and len(endpoint["truth_in_z"]) == 2
    for j, rank in enumerate(endpoint["truth_ranks"]):
        # Legacy recipes break ties in their original training column order.
        assert 1 + sum(value > scores[j] for value in scores) <= rank <= sum(value >= scores[j] for value in scores)
    assert sorted(scores, reverse=True)[:2] == [scores[j] for j in top]
    assert sum(rank <= 2 for rank in endpoint["truth_ranks"]) == sum(j in (0, 1) for j in top)
    assert sum(endpoint["truth_in_z"]) <= endpoint["active_z"] <= 512
    return {key: endpoint[key] for key in ("truth_ranks", "top_two_zero_based", "truth_in_z", "active_z", "scores")}


def plot_hits(output, rows, seeds, folds, recipes):
    import torch  # Load the native runtime before matplotlib imports NumPy on Windows.
    import matplotlib
    from matplotlib.colors import ListedColormap

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lookup = {(row["task"], row["recipe"], row["seed"], row["fold"]): row["hits"] for row in rows}
    order = [(seed, fold) for seed in seeds for fold in folds]
    fig, axes = plt.subplots(2, 1, figsize=(11.7, 5.2), sharex=True, layout="constrained")
    for ax, task in zip(axes, ("xor", "ring")):
        hits = [[lookup[task, recipe, seed, fold] for seed, fold in order] for recipe in recipes]
        ax.imshow(hits, cmap=ListedColormap(["#ebedf0", "#f2c46c", "#347b65"]), vmin=0, vmax=2, aspect="auto")
        ax.set_title(task.upper() if task == "xor" else "Ring", loc="left", fontweight="bold")
        ax.set_yticks(range(len(recipes)), labels=list(recipes.values()))
        ax.tick_params(length=0)
        for boundary in range(len(folds), len(order), len(folds)):
            ax.axvline(boundary - .5, color="white", linewidth=2)
        for i, values in enumerate(hits):
            for j, value in enumerate(values):
                ax.text(j, i, str(value), ha="center", va="center", color="white" if value == 2 else "#22252a")
    axes[-1].set_xticks(range(len(order)), labels=[f"{seed}/{fold}" for seed, fold in order])
    axes[-1].set_xlabel("Data seed / Fold")
    fig.suptitle("True features among the top two", fontsize=15, fontweight="bold")
    for suffix in ("png", "svg"):
        fig.savefig(output / f"top-two-by-fold.{suffix}", dpi=170, facecolor="white")
    plt.close(fig)


def run(source, output, *, plot=False):
    manifests = {device: read(source / device / "manifest.json") for device in ("wide", "compact")}
    for key in ("seeds", "folds", "dimension", "torch", "python", "numpy"):
        assert manifests["wide"][key] == manifests["compact"][key], key
    seeds, folds = manifests["wide"]["seeds"], manifests["wide"]["folds"]
    assert folds == list(range(6))
    recipes = EXPANDED_RECIPES if manifests["wide"]["lane"] == "expanded" else RECIPES
    rows = []
    for task in ("xor", "ring"):
        for seed in seeds:
            for fold in folds:
                name = f"{task}-seed{seed}-fold{fold}.json"
                wide = read(source / "wide" / name)
                compact = read(source / "compact" / name)
                identity = {key: wide[key] for key in ("task", "seed", "fold", "data_sha256", "split_sha256",
                                                       "train_rows", "dev_rows", "test_rows")}
                assert identity == {key: compact[key] for key in identity}
                assert (wide["task"], wide["seed"], wide["fold"]) == (task, seed, fold)
                assert wide["train_rows"] + wide["dev_rows"] + wide["test_rows"] == 1000
                arms = wide["arms"] | compact["arms"]
                assert arms.keys() == recipes.keys()
                if "resnet_extended" in arms:
                    assert arms["resnet_extended"]["final"]["step"] - arms["constant_all"]["final"]["step"] == \
                        manifests["wide"]["continuation_steps"]
                for recipe, arm in arms.items():
                    point = verify_endpoint(arm)
                    hits = sum(rank <= 2 for rank in point["truth_ranks"])
                    rows.append(dict(**identity, recipe=recipe, hits=hits, both_ranked=hits == 2,
                                     both_in_z=all(point["truth_in_z"]), exact_z=point["active_z"] == 2
                                     and all(point["truth_in_z"]), **point))
    write_report(output, manifests, rows, seeds, folds, recipes, plot=plot)


def report_dropout(source, baseline, output, *, plot=False):
    previous = read(baseline)
    new = read(source / "manifest.json")
    wide = previous["manifests"]["wide"]
    for field in ("seeds", "folds", "dimension", "C", "torch", "python", "numpy", "device", "cpu_threads"):
        assert new[field] == wide[field], field
    assert new["warmup_feature_dropout"] == .5 and new["admm_feature_dropout"] == 0.
    assert new["hashes"]["admm_lr_flow_core.py"] == wide["hashes"]["admm_lr_flow_core.py"]
    assert new["hashes"]["run_wide_recipe_bridge.py"] == wide["hashes"]["run_wide_recipe_bridge.py"]
    rows = [row for row in previous["rows"] if row["recipe"] in ("constant_all", "wide_warmup_dropout")]
    for control in [row for row in rows if row["recipe"] == "constant_all"]:
        task, seed, fold = (control[key] for key in ("task", "seed", "fold"))
        receipt = read(source / f"{task}-seed{seed}-fold{fold}.json")
        identity = {key: control[key] for key in ("task", "seed", "fold", "data_sha256", "split_sha256",
                                                  "train_rows", "dev_rows", "test_rows")}
        assert identity == {key: receipt[key] for key in identity}
        assert receipt["C"] == new["C"][task]
        assert receipt["arms"].keys() == {"mlp_warmup_dropout50", "resnet_warmup_dropout50"}
        for recipe, arm in receipt["arms"].items():
            point = verify_endpoint(arm)
            hits = sum(rank <= 2 for rank in point["truth_ranks"])
            both_in_z = all(point["truth_in_z"])
            rows.append(dict(**identity, recipe=recipe, hits=hits, both_ranked=hits == 2, both_in_z=both_in_z,
                             exact_z=point["active_z"] == 2 and both_in_z, **point))
    assert len(rows) == 4 * 2 * len(new["seeds"]) * len(new["folds"])
    write_report(output, dict(wide=wide, dropout50=new), rows, new["seeds"], new["folds"],
                 PRETRAINING_DROPOUT_RECIPES, plot=plot)


def report_matched_backbones(source, output, *, plot=False):
    manifest = read(source / "manifest.json")
    assert manifest["lane"] == "matched_backbones" and manifest["folds"] == list(range(6))
    seeds, folds = manifest["seeds"], manifest["folds"]
    rows = []
    for task in manifest["tasks"]:
        for seed in seeds:
            for fold in folds:
                run = read(source / f"{task}-seed{seed}-fold{fold}.json")
                assert (run["task"], run["seed"], run["fold"]) == (task, seed, fold)
                assert run["C"] == manifest["C"][task] and run["arms"].keys() == MATCHED_BACKBONES.keys()
                assert sum(run[key] for key in ("train_rows", "dev_rows", "test_rows")) == 1000
                identity = {key: run[key] for key in ("task", "seed", "fold", "data_sha256", "split_sha256",
                                                     "train_rows", "dev_rows", "test_rows")}
                for recipe, arm in run["arms"].items():
                    assert arm["warmup"]["step"] == manifest["y_warmup_steps"]
                    assert arm["final"]["step"] == manifest["y_warmup_steps"] + manifest["y_admm_steps"]
                    point = verify_endpoint(arm)
                    hits = sum(rank <= 2 for rank in point["truth_ranks"])
                    both_in_z = all(point["truth_in_z"])
                    rows.append(dict(**identity, recipe=recipe, hits=hits, both_ranked=hits == 2,
                                     both_in_z=both_in_z, exact_z=point["active_z"] == 2 and both_in_z,
                                     warmup_truth_ranks=arm["warmup"]["truth_ranks"], **point))
    write_report(output, dict(matched=manifest), rows, seeds, folds, MATCHED_BACKBONES, plot=plot)


def report_gate_only_warmup(source, baseline, output, *, plot=False):
    manifest = read(source / "manifest.json")
    assert manifest["lane"] == "gate_only_warmup" and manifest["folds"] == list(range(6))
    assert manifest["y_warmup_trainable"] == "gate" and manifest["admm_trainable"] == "all"
    previous = read(baseline)
    control_manifest = previous["manifests"]["matched"]
    for key in ("seeds", "folds", "tasks", "dimension", "width", "C", "rho", "prox_interval", "x_steps",
                "y_warmup_steps", "y_admm_steps", "y_lr", "warmup_dropout_rates", "admm_dropout", "torch", "device"):
        assert manifest[key] == control_manifest[key], key
    seeds, folds = manifest["seeds"], manifest["folds"]
    rows = [row for row in previous["rows"] if row["recipe"] in ("mlp_50", "mlp_0")]
    for reference in [row for row in rows if row["recipe"] == "mlp_0"]:
        task, seed, fold = (reference[key] for key in ("task", "seed", "fold"))
        run = read(source / f"{task}-seed{seed}-fold{fold}.json")
        identity = {key: reference[key] for key in ("task", "seed", "fold", "data_sha256", "split_sha256",
                                                   "train_rows", "dev_rows", "test_rows")}
        assert identity == {key: run[key] for key in identity}
        assert run["C"] == manifest["C"][task] and run["arms"].keys() == {"mlp_gate_only_50", "mlp_gate_only_0"}
        for recipe, arm in run["arms"].items():
            warmup = arm["warmup"]
            assert warmup["step"] == manifest["y_warmup_steps"]
            assert arm["final"]["step"] == warmup["step"] + manifest["y_admm_steps"]
            assert warmup["frozen_weights_equal"] and warmup["updated_parameter_tensors"] == 1
            assert warmup["max_gate_change"] > 0 and arm["final"]["updated_parameter_tensors"] > 1
            point = verify_endpoint(arm)
            hits = sum(rank <= 2 for rank in point["truth_ranks"])
            both_in_z = all(point["truth_in_z"])
            rows.append(dict(**identity, recipe=recipe, hits=hits, both_ranked=hits == 2, both_in_z=both_in_z,
                             exact_z=point["active_z"] == 2 and both_in_z, warmup_truth_ranks=warmup["truth_ranks"],
                             warmup_truth_gates=warmup["truth_gates"], warmup_max_gate_change=warmup["max_gate_change"],
                             **point))
    assert len(rows) == 4 * len(manifest["tasks"]) * len(seeds) * len(folds)
    write_report(output, dict(matched=control_manifest, gate_only=manifest), rows, seeds, folds,
                 MATCHED_GATE_WARMUP, plot=plot)


def write_report(output, manifests, rows, seeds, folds, recipes, *, plot):
    groups = []
    by_seed = []
    for recipe in recipes:
        for task in ("xor", "ring"):
            matches = [row for row in rows if row["recipe"] == recipe and row["task"] == task]
            groups.append(dict(recipe=recipe, task=task, folds=len(matches),
                               recall_at_2=sum(row["hits"] for row in matches) / (2 * len(matches)),
                               both_ranked=sum(row["both_ranked"] for row in matches),
                               both_in_z=sum(row["both_in_z"] for row in matches),
                               both_ranked_and_in_z=sum(row["both_ranked"] and row["both_in_z"] for row in matches),
                               exact_z=sum(row["exact_z"] for row in matches),
                               median_active_z=median(row["active_z"] for row in matches)))
            for seed in seeds:
                subset = [row for row in matches if row["seed"] == seed]
                assert len(subset) == len(folds)
                by_seed.append(dict(recipe=recipe, task=task, seed=seed, folds=len(subset),
                                    both_ranked=sum(row["both_ranked"] for row in subset),
                                    both_in_z=sum(row["both_in_z"] for row in subset),
                                    recall_at_2=sum(row["hits"] for row in subset) / (2 * len(subset))))

    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(dict(manifests=manifests, groups=groups, by_seed=by_seed, rows=rows),
                                                        allow_nan=False, separators=(",", ":")) + "\n",
                                         encoding="utf-8")
    for name, records, omit in (("folds", rows, {"scores"}), ("metrics", groups, set()), ("by-seed", by_seed, set())):
        columns = list(dict.fromkeys(key for row in records for key in row if key not in omit))
        with (output / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(records)
    for group in groups:
        print(group)
    if plot:
        plot_hits(output, rows, seeds, folds, recipes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plot", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dropout-baseline", type=Path, help="Read matched 0% and 60% controls from a replay summary")
    modes.add_argument("--matched-backbones", action="store_true", help="Verify a matched MLP/ResNet experiment")
    modes.add_argument("--gate-only-baseline", type=Path, help="Compare gate-only warm-up with matched joint warm-up")
    args = parser.parse_args()
    if args.dropout_baseline:
        report_dropout(args.source, args.dropout_baseline, args.out, plot=args.plot)
    elif args.matched_backbones:
        report_matched_backbones(args.source, args.out, plot=args.plot)
    elif args.gate_only_baseline:
        report_gate_only_warmup(args.source, args.gate_only_baseline, args.out, plot=args.plot)
    else:
        run(args.source, args.out, plot=args.plot)
