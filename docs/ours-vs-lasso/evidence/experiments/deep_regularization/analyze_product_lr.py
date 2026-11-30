"""Retrospective matched product / product+learning-rate comparison; no neural runs."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import importlib.metadata
import math
from pathlib import Path
import shutil
import sys

SOURCE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SOURCE_ROOT))
sys.path.insert(0, str(SOURCE_ROOT / "src"))

MODELS = ("product", "product_lr", "constant", "zero")
COHORTS = ("main_nested_cv", "upper_C", "larger_scale")
LABELS = {"main_nested_cv": "Main grid: nested smoothing CV", "upper_C": "Upper-C: retrospective", "larger_scale": "Larger scales: retrospective"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def paired_cells(rows, cohort):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["task"], row["C"], row["rho"], row["lr"])].append(row)
    cells = []
    for index, (key, group) in enumerate(sorted(groups.items())):
        task, c, rho, lr = key
        if len(group) != 2 or {r["instance"] for r in group} != {1, 2}:
            raise ValueError("Every comparison target needs exactly two declared instances")
        group.sort(key=lambda r: r["instance"])
        recalls = [r["recall_at_2"] for r in group]
        if any(v not in (0., .5, 1.) for v in recalls):
            raise ValueError("Invalid saved Recall@2")
        cid = group[0].get("config_id") or f"{cohort}_{index:03d}"
        if any(r.get("config_id", cid) != cid for r in group):
            raise ValueError("Paired configuration identities disagree")
        cells.append({"config_id": cid, "task": task, "C": c, "rho": rho, "lr": lr,
                      "instance_recalls": recalls, "source_job_ids": [r["job_id"] for r in group],
                      "target": sum(recalls)/2})
    return cells


def score_records(records, cohort):
    if not records:
        raise ValueError("Empty assessment cohort")
    for row in records:
        if set(row["predictions"]) != set(MODELS):
            raise ValueError("Missing paired predictor or baseline")
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in row["predictions"].values()):
            raise ValueError("Invalid prediction")
        if row["target"] != sum(row["instance_recalls"])/2:
            raise ValueError("Mean target disagrees with individual outcomes")
        row["absolute_errors"] = {m: abs(p-row["target"]) for m,p in row["predictions"].items()}
        row["lr_minus_product_error"] = row["absolute_errors"]["product_lr"]-row["absolute_errors"]["product"]
    stats = []
    for task in ("ring", "xor"):
        subset = [r for r in records if r["task"] == task]
        if not subset:
            raise ValueError("Both tasks must have assessment coverage")
        models = {}
        for model in MODELS:
            errors = [r["absolute_errors"][model] for r in subset]
            nonzero = [r["absolute_errors"][model] for r in subset if r["target"] > 0]
            models[model] = {"mae": sum(errors)/len(errors), "worst_error": max(errors),
                             "mae_nonzero_targets": sum(nonzero)/len(nonzero) if nonzero else None,
                             "per_instance_deviation": [sum(abs(r["predictions"][model]-r["instance_recalls"][i]) for r in subset)/len(subset) for i in (0,1)]}
        deltas = [r["lr_minus_product_error"] for r in subset]
        stats.append({"cohort": cohort, "task": task, "scored_cases": len(subset),
                      "unique_configurations": len({r["config_id"] for r in subset}),
                      "zero_target_cases": sum(r["target"] == 0 for r in subset), "models": models,
                      "lr_minus_product_mae": sum(deltas)/len(deltas),
                      "improved_cases": sum(d < -1e-12 for d in deltas),
                      "worsened_cases": sum(d > 1e-12 for d in deltas),
                      "tied_cases": sum(abs(d) <= 1e-12 for d in deltas)})
    macro_models = {}
    for model in MODELS:
        macro_models[model] = {"mae": sum(s["models"][model]["mae"] for s in stats)/2,
                               "worst_error": max(s["models"][model]["worst_error"] for s in stats)}
    stats.append({"cohort": cohort, "task": "macro", "scored_cases": len(records),
                  "unique_configurations": sum(s["unique_configurations"] for s in stats),
                  "models": macro_models, "lr_minus_product_mae": sum(s["lr_minus_product_mae"] for s in stats)/2})
    return stats


def nested_records(artifact):
    records = []
    for task, value in artifact["tasks"].items():
        cells = value["training_cells"]
        fold_maps = {m: {f["fold_id"]: f for f in value["models"][m]["nested_cv"]["folds"]} for m in ("product","product_lr")}
        if set(fold_maps["product"]) != set(fold_maps["product_lr"]):
            raise ValueError("Nested folds differ between models")
        coverage = Counter()
        for fid, first in fold_maps["product"].items():
            second = fold_maps["product_lr"][fid]
            if (first["train_indices"] != second["train_indices"] or first["test_indices"] != second["test_indices"]
                    or set(first["train_indices"]) & set(first["test_indices"])):
                raise ValueError("Unmatched or leaking outer folds")
            constant = sum(cells[i]["mean_recall_at_2"] for i in first["train_indices"])/len(first["train_indices"])
            for offset, index in enumerate(first["test_indices"]):
                cell = cells[index]
                coverage[index] += 1
                records.append({"task": task, "config_id": cell["cell_id"], "outer_fold": fid,
                                **{k: cell[k] for k in ("C","rho","lr","instance_recalls","source_job_ids")},
                                "target": cell["mean_recall_at_2"],
                                "predictions": {"product": first["predictions"][offset], "product_lr": second["predictions"][offset], "constant": constant, "zero": 0.}})
        if len(coverage) != 125 or set(coverage.values()) != {3}:
            raise ValueError("Each main-grid cell must be held out once per parameter axis")
    return records


def external_records(artifact, cells):
    from experiments.deep_regularization.product_lr_comparison import predict_comparison
    predictions = predict_comparison(artifact, cells)
    lookup = {(r["task"],r["config_id"],r["model_id"]): r for r in predictions}
    records = []
    for cell in cells:
        task, cid = cell["task"], cell["config_id"]
        constant = artifact["tasks"][task]["models"]["product"]["target_mean"]
        vals = {m: lookup[task,cid,m]["predicted_recall_at_2"] for m in ("product","product_lr")}
        records.append({**cell, "predictions": {**vals,"constant":constant,"zero":0.},
                        "support": {m: lookup[task,cid,m]["support"] for m in ("product","product_lr")}})
    return records, predictions


def reproduce_original(artifact, evidence, scale_predictions):
    import numpy as np
    maximum = 0.
    for task, fit in artifact["tasks"].items():
        old = evidence["original_models"]["tasks"][task]["models"]["learned_index"]
        new = fit["models"]["product"]
        if old["integer_exponents"] != [1,1,0]:
            raise ValueError("Original model was not the product coordinate")
        for name in ("projection","bandwidth","ridge","target_mean","dual_weights","cv_mae","cv_fold_mae"):
            error = float(np.max(np.abs(np.asarray(old[name])-np.asarray(new[name]))))
            maximum = max(maximum, error)
    old = {(r["task"],r["config_id"]):r["predicted_recall_at_2"] for r in evidence["original_predictions"] if r["model_id"]=="learned_index"}
    new = {(r["task"],r["config_id"]):r["predicted_recall_at_2"] for r in scale_predictions if r["model_id"]=="product"}
    if set(old) != set(new) or len(new) != 32:
        raise ValueError("Original product forecast coverage differs")
    maximum = max(maximum,max(abs(old[k]-new[k]) for k in old))
    if maximum > 1e-10:
        raise ValueError(f"Product reproduction error exceeds tolerance: {maximum}")
    return {"status":"pass","maximum_absolute_difference":maximum,"tolerance":1e-10,"larger_scale_predictions":32}


def make_plots(root, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np
    colors = {"product":"#0072B2","product_lr":"#D55E00"}
    folder = root/"figures"; folder.mkdir(exist_ok=True)
    def save(fig,name):
        for ext in ("png","pdf"):
            fig.savefig(folder/f"{name}.{ext}",dpi=180,bbox_inches="tight",facecolor="white")
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12.8,5.3),sharey=True)
    for ax,task in zip(axes,("ring","xor")):
        rows=[next(r for r in summary["scores"] if r["task"]==task and r["cohort"]==c) for c in COHORTS]
        xx=np.arange(3)
        for name,offset in (("product",-.18),("product_lr",.18)):
            values=[100*r["models"][name]["mae"] for r in rows]
            ax.bar(xx+offset,values,.34,color=colors[name],label=name)
            for x,y in zip(xx+offset,values): ax.text(x,y+.7,f"{y:.1f}",ha="center",fontsize=10)
        for name,marker in (("constant","o"),("zero","x")):
            ax.scatter(xx,[100*r["models"][name]["mae"] for r in rows],color="#555555",marker=marker,s=52,zorder=5,label=name)
        ax.set_xticks(xx,["Main grid\nnested smoothing CV","Upper C\nretrospective","Larger scales\nretrospective"])
        ax.set_title(task.upper() if task=="xor" else "Ring")
        ax.set_ylim(0,102); ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
    axes[0].set_ylabel("Mean absolute error (percentage points; lower is better)")
    handles=[Line2D([],[],color=colors["product"],lw=8,label="Product only"),Line2D([],[],color=colors["product_lr"],lw=8,label="Product + learning rate"),Line2D([],[],color="#555555",marker="o",linestyle="none",label="Training mean"),Line2D([],[],color="#555555",marker="x",linestyle="none",label="Always zero")]
    fig.legend(handles=handles,loc="lower center",ncol=4,bbox_to_anchor=(.5,.03))
    fig.suptitle("Does learning rate improve the Top-K estimate?",fontsize=15)
    fig.text(.5,.008,"Saved outcomes only; two observed instances per task. Main-grid cells enter three outer folds; no fresh validation.",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.13,1,.94));save(fig,"01_error_comparison")
    fig,axes=plt.subplots(2,2,figsize=(11.4,7.5),sharey=True)
    for i,task in enumerate(("ring","xor")):
        for j,prefix in enumerate(("B_mid","B_high")):
            ax=axes[i,j]
            cells=sorted((r for r in summary["records"]["larger_scale"] if r["task"]==task and r["config_id"].startswith(prefix)),key=lambda r:r["lr"])
            if len(cells)!=3:raise ValueError("Missing paired learning-rate path")
            x=[math.log10(r["lr"]) for r in cells]
            for m in ("product","product_lr"):
                ax.plot(x,[100*r["predictions"][m] for r in cells],"o--",color=colors[m],lw=2)
            ax.plot(x,[100*r["target"] for r in cells],"ko-",lw=2)
            for inst,marker in ((0,"x"),(1,"+")):
                ax.scatter(x,[100*r["instance_recalls"][inst] for r in cells],marker=marker,color="#888888",s=65,zorder=5)
            ax.set_xticks(x,[f"{v:g}" for v in x]);ax.set_ylim(-5,105);ax.grid(alpha=.2)
            ax.set_title(f"{task.upper() if task=='xor' else 'Ring'}: C={cells[0]['C']:.4g}, rho={cells[0]['rho']:.4g}")
            ax.set_xlabel("log10(learning rate)")
            if j==0:ax.set_ylabel("Top-K Recall@2 (%)")
    handles=[Line2D([],[],color=colors["product"],linestyle="--",label="Product only"),Line2D([],[],color=colors["product_lr"],linestyle="--",label="Product + learning rate"),Line2D([],[],color="black",marker="o",label="Observed pair mean"),Line2D([],[],color="#888888",marker="x",linestyle="none",label="Instance 1"),Line2D([],[],color="#888888",marker="+",linestyle="none",label="Instance 2")]
    fig.legend(handles=handles,loc="lower center",ncol=5,bbox_to_anchor=(.5,.025),fontsize=9)
    fig.suptitle("Learning-rate dependence at fixed C and rho",fontsize=15)
    fig.text(.5,.008,"Retrospective estimates fitted only to the earlier main grid. Lines connect tested settings; original plots remain unchanged.",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.10,1,.94));save(fig,"02_learning_rate_paths")


def report(root, summary, artifact, spec):
    lines=["# Does adding learning rate improve the Top-K estimate?", "", "Date: 2026-11-01. **Retrospective analysis of existing results; no new neural training.**", "",
           "We compare a response curve of `log10(C*rho)/sqrt(2)` with a response surface that adds `log10(learning rate)`. Both use the same centered Gaussian kernel ridge estimator, clipping to [0,1], nine smoothing candidates and paired target definition. Only the 500 original main-grid rows enter fitting and smoothing selection.", "",
           "## Matched error comparison", "", "MAE is in percentage points of mean Recall@2. Delta = product-plus-learning-rate minus product-only error; **negative means adding learning rate helps**. Tasks are equally weighted in macro rows. The three cohorts are kept separate.", "",
           "| Assessment | Task | Product only | + learning rate | Delta | Training mean | Always zero |", "|---|---|---:|---:|---:|---:|---:|"]
    for r in summary["scores"]:
        m=r["models"]
        lines.append(f"| {LABELS[r['cohort']]} | {r['task']} | {m['product']['mae']*100:.2f} | {m['product_lr']['mae']*100:.2f} | {r['lr_minus_product_mae']*100:+.2f} | {m['constant']['mae']*100:.2f} | {m['zero']['mae']*100:.2f} |")
    lines += ["", "![Matched prediction errors](figures/01_error_comparison.png)", "", "## What the comparison shows", ""]
    for cohort in COHORTS:
        r=next(x for x in summary["scores"] if x["cohort"]==cohort and x["task"]=="macro")
        d=r["lr_minus_product_mae"]*100
        verb="reduces" if d<0 else "increases"
        lines.append(f"- **{LABELS[cohort]}:** adding learning rate {verb} task-macro MAE by {abs(d):.2f} points, from {r['models']['product']['mae']*100:.2f} to {r['models']['product_lr']['mae']*100:.2f}.")
    lines += ["", "These comparisons establish estimation behavior for this kernel and smoothing search on the saved datasets. An observed learning-rate effect need not translate into lower error everywhere, particularly outside the fitting range.", "", "## Pairing, error tails and zero-recovery cases", "",
              "Counts are descriptive and overlapping; they are not independent trials. Main-grid cases include each of 125 configurations three times (one outer holdout per axis). Per-instance deviations from the predicted pair mean remain in summary.json.", "",
              "| Assessment | Task | Scored cases / unique settings | Better / worse / tied with LR | Product worst error | +LR worst error | Zero-target cases |", "|---|---|---:|---:|---:|---:|---:|"]
    for r in summary["scores"]:
        if r["task"]=="macro":continue
        lines.append(f"| {LABELS[r['cohort']]} | {r['task']} | {r['scored_cases']} / {r['unique_configurations']} | {r['improved_cases']} / {r['worsened_cases']} / {r['tied_cases']} | {r['models']['product']['worst_error']*100:.2f} | {r['models']['product_lr']['worst_error']*100:.2f} | {r['zero_target_cases']} |")
    lines += ["", "## Learning-rate dependence at fixed C and rho", "", "![Learning-rate path comparison](figures/02_learning_rate_paths.png)", "", "The mean target always uses the same two instances. Individual outcomes are shown because averaging can hide disagreement. See records.json for every parameter triple, both outcomes, source job identities, all predictions and paired errors.", "", "## Fitting and verification", "",
              "- Main-grid assessment uses 15 outer parameter-plane holdouts. Each outer fit selects smoothing using only its 100 training cells, through 14 inner plane holdouts. Their errors are pooled over 300 predictions so every inner cell receives equal weight. Outer outcomes never choose smoothing. Each model has the same nine candidates.",
              "- Final response models are fitted to all 125 main-grid means per task after the original 15-fold development search. Upper-C (9 pairs/task) and larger-scale (16 pairs/task) outcomes are excluded from fitting and smoothing selection.",
              "- The product representation was selected in earlier work using these same main-grid outcomes. Nested smoothing CV cannot undo that historical adaptation; every comparison here remains retrospective.",
              "- Training-mean baselines are estimated inside the applicable training fold; zero forecasts are fixed. No diagnostics other than Top-K recovery select models or evaluate success.",
              f"- Original frozen product reproduction: maximum absolute difference {summary['reproduction']['maximum_absolute_difference']:.3g}, tolerance 1e-10; all 32 original larger-scale predictions checked.", "", "| Task | Model | Full-grid selected bandwidth | Ridge | Development CV MAE (not primary assessment) |", "|---|---|---:|---:|---:|"]
    for task,t in artifact["tasks"].items():
        for model,m in t["models"].items():lines.append(f"| {task} | {model} | {m['bandwidth']} | {m['ridge']} | {m['cv_mae']*100:.2f} |")
    lines += ["", "## Limits", ""]+[f"- {x}" for x in spec["limits"]]
    lines += ["- Neither representation retains the C/rho coordinate, so this comparison cannot establish that the product and learning rate fully determine recovery.",
              "- A Gaussian smoother can revert toward its training-target mean outside projected support. The added coordinate can therefore change extrapolation behavior.",
              "- Original study outputs and plots were read only. This analysis does not reopen, extend or retry any scientific study.", "", "Evidence hashes, source snapshots and output hashes are in provenance.json. models.json retains all fitted parameters, tuning scores, nested folds and predictions.", ""]
    (root/"SUMMARY.md").write_text("\n".join(lines),encoding="utf-8")


def run(repo, output):
    from experiments.deep_regularization.product_lr_evidence import load_evidence, recheck_sources
    from experiments.deep_regularization.product_lr_comparison import fit_comparison
    spec=read(output/"analysis_specification.json")
    if (output/"completion.json").exists() or (output/"models.json").exists():
        raise FileExistsError("Refuse to overwrite a completed or already-fitted analysis")
    source_paths=[Path(__file__),repo/"experiments/deep_regularization/product_lr_comparison.py",repo/"experiments/deep_regularization/product_lr_evidence.py",repo/"experiments/deep_regularization/predictive_model.py",repo/"experiments/deep_regularization/predictive_design.py",repo/"experiments/deep_regularization/plot_dense_topk_lines.py",repo/"experiments/deep_regularization/dense_parent_evidence.py",repo/"experiments/deep_regularization/study.py"]
    source_hashes={str(p.resolve()):sha(p) for p in source_paths}
    for p in source_paths:
        dst=output/"source_snapshot"/p.relative_to(repo)
        dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
    evidence=load_evidence(repo)
    artifact=fit_comparison(evidence["dense_rows"],nested=True)
    upper=paired_cells([r for r in evidence["dense_rows"] if r["region"]=="upper_C"],"upper_C")
    scaling=paired_cells(evidence["scaling_rows"],"larger_scale")
    if Counter(c["task"] for c in upper)!={"ring":9,"xor":9} or Counter(c["task"] for c in scaling)!={"ring":16,"xor":16}:
        raise ValueError("Saved external cohort coverage differs")
    nested=nested_records(artifact)
    upper_records,upper_predictions=external_records(artifact,upper)
    scale_records,scale_predictions=external_records(artifact,scaling)
    reproduction=reproduce_original(artifact,evidence,scale_predictions)
    records={"main_nested_cv":nested,"upper_C":upper_records,"larger_scale":scale_records}
    scores=[]
    for cohort in COHORTS:scores.extend(score_records(records[cohort],cohort))
    summary={"analysis_id":spec["analysis_id"],"status":"complete","scope":spec["scope"],"scores":scores,"records":records,"reproduction":reproduction}
    write(output/"models.json",artifact)
    write(output/"predictions.json",{"upper_C":upper_predictions,"larger_scale":scale_predictions})
    write(output/"records.json",records)
    write(output/"summary.json",summary)
    write(output/"evidence.json",evidence["provenance"])
    make_plots(output,summary);report(output,summary,artifact,spec)
    recheck_sources(evidence["provenance"])
    for name,digest in source_hashes.items():
        if sha(name)!=digest:raise ValueError(f"Analysis source changed during execution: {name}")
    paths=[p for p in output.rglob("*") if p.is_file()]
    write(output/"provenance.json",{"source_files":evidence["provenance"]["source_files"],"analysis_sources":source_hashes,"runtime":{"python":sys.version,"packages":{name:importlib.metadata.version(name) for name in ("numpy","scipy","matplotlib","threadpoolctl")}},"output_hashes":{p.relative_to(output).as_posix():sha(p) for p in paths},"historical_evidence_unchanged":True,"reproduction":reproduction})
    write(output/"completion.json",{"status":"complete","analysis_id":spec["analysis_id"],"provenance_sha256":sha(output/"provenance.json"),"summary_sha256":sha(output/"summary.json"),"summary_markdown_sha256":sha(output/"SUMMARY.md"),"no_new_neural_training":True})
    print(json.dumps({"status":"complete","output":str(output),"scores":scores,"reproduction":reproduction},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root",type=Path,default=SOURCE_ROOT)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    run(args.repository_root.resolve(),args.output.resolve())
