"""Plot accepted Flow Matching and archived benchmark results without refitting."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/studies/flow_dimension_dag_20261204_v1"
REV = "439bbb90a5f05a7f43e836105b49d345607524aa"
ARCHIVE = "docs/ours-vs-lasso/current-dropout"
DIMS = [128, 256, 512, 1024, 2048]
TASKS = {"xor": ("XOR", 2), "ring": ("Ring", 2), "ring+xor": ("Ring + XOR", 4),
         "ring+xor+sum": ("Ring + XOR + Sum", 6)}
NAMES = {
    "flow": "Flow Matching", "lassonet": "LassoNet", "rf": "随机森林", "flex": "LassoFlexNet（本地复现）",
    "on": "旧监督 · 开 dropout", "off": "旧监督 · 关 dropout", "treeshap": "TreeSHAP",
    "cae": "Concrete Autoencoder", "fsnet": "FSNet", "deeppink": "DeepPINK",
    "canceloutsigmoid": "CancelOut (sigmoid)", "canceloutsoftmax": "CancelOut (softmax)",
    "mi": "互信息", "mrmr": "mRMR", "relief": "Relief", "Saliency": "Saliency",
    "IG_noMul": "Integrated Gradients", "DeepLift": "DeepLIFT", "InputXGradient": "Input × Gradient",
    "SmoothGrad": "SmoothGrad", "GuidedBackprop": "Guided Backpropagation", "Deconvolution": "Deconvolution",
    "FeatureAblation": "Feature Ablation", "FeaturePermutation": "Feature Permutation",
    "ShapleyValueSampling": "Shapley Value Sampling",
}
MAIN = ["flow", "lassonet", "rf", "on", "off", "flex"]
PAGES = [
    ("主要基线", MAIN),
    ("神经网络特征选择器", ["flow", "lassonet", "cae", "fsnet", "deeppink", "canceloutsigmoid", "canceloutsoftmax"]),
    ("树模型与传统特征选择器", ["flow", "rf", "treeshap", "mrmr", "mi", "relief"]),
    ("梯度与传播归因", ["flow", "Saliency", "IG_noMul", "DeepLift", "InputXGradient", "SmoothGrad"]),
    ("传播与扰动归因", ["flow", "GuidedBackprop", "Deconvolution", "FeatureAblation", "FeaturePermutation", "ShapleyValueSampling"]),
]
STYLES = [
    ("#006a63", "o", "-"), ("#3359ae", "s", "--"), ("#bf621c", "^", "-."),
    ("#845586", "x", "--"), ("#57697c", "+", ":"), ("#87671a", "v", ":"),
    ("#563e38", "P", "--"),
]
DARK = "#1d2a35"


def archived(path):
    return json.loads(subprocess.check_output(["git", "show", f"{REV}:{path}"], cwd=ROOT))


def load_results():
    points = {}
    history = archived(f"{ARCHIVE}/dimension-benchmark/points.json")
    for row in history:
        key = row["task"], row["method"], row["dimension"]
        assert key not in points
        points[key] = float(row["recall"]) * 100
    assert len(points) == 452
    for dim, folder in [(128, "docs/研究记录 Research Record/20261128-baseline-repairs/128"),
                        (512, "docs/ranking-dashboard/512")]:
        flex = archived(folder + "/summary.json")["lassoflexnet_reimpl_sequential_feasible"]["tasks"]
        for task in TASKS:
            assert flex[task]["n"] == 6
            points[task, "flex", dim] = 100 * flex[task]["recall_at_k"]
    with (OUT / "metrics.csv").open(encoding="utf-8", newline="") as file:
        metrics = list(csv.DictReader(file))
    assert len(metrics) == 22
    dag = {}
    author = set()
    for row in metrics:
        task, dim = row["task"], int(row["dimension"])
        if dim == 2000:
            dag[task] = {m: 100 * float(row[f]) for m, f in
                         [("flow", "mean_recall"), ("on", "old_on"), ("off", "old_off")]}
            continue
        points[task, "flow", dim] = 100 * float(row["mean_recall"])
        if row["source"] == "collaborator":
            author.add((task, dim))
        for method in ("on", "off"):
            value = row[f"old_{method}"]
            if value:
                assert np.isclose(points[task, method, dim], 100 * float(value))
            else:
                assert (task, method, dim) not in points
    assert author == {("ring", 512), ("xor", 512)}
    assert len(points) == 480 and {m for _, m, _ in points} == set(NAMES)
    assert {m for _, methods in PAGES for m in methods} == set(NAMES)
    assert all(0 <= v <= 100 for v in points.values())
    return points, author, dag


def panel_style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#bac5c9")
    ax.tick_params(length=0, pad=5, labelcolor=DARK, labelsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e3e8ea", linewidth=.8)


def dimension_chart(title, methods, points, author):
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8), sharey=True)
    fig.subplots_adjust(left=.084, right=.979, top=.737, bottom=.155, hspace=.50, wspace=.14)
    fig.text(.062, .954, "真特征恢复率随输入维度的变化", size=22, weight="bold", color=DARK)
    fig.text(.064, .911, f"{title}    /    纵轴为平均 Recall@K（%），K 等于该任务的真特征数。",
             size=11.3, color="#465663")
    styles = {m: STYLES[i] for i, m in enumerate(methods)}
    for ax, (task, (name, k)) in zip(axes.flat, TASKS.items()):
        for method in methods:
            color, marker, line = styles[method]
            values = [points.get((task, method, d), np.nan) for d in DIMS]
            is_flow = method == "flow"
            ax.plot(DIMS, values, color=color, ls="none" if method == "flex" else line,
                    lw=2.9 if is_flow else 1.45, zorder=3 if is_flow else 2)
            for d, value in zip(DIMS, values):
                if np.isnan(value):
                    continue
                symbol = "D" if is_flow and (task, d) in author else marker
                ax.plot(d, value, marker=symbol, color=color, ls="none", mfc="none" if is_flow else color,
                        ms=9 if is_flow else 5.4, mew=1.8 if is_flow else 1.1, zorder=5 if is_flow else 4)
        ax.set_xscale("log", base=2)
        ax.set_xlim(112, 2310)
        ax.set_xticks(DIMS, labels=[str(d) for d in DIMS])
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_ylim(-5, 106)
        ax.set_title(f"{name}   ·   K = {k}", loc="left", color=DARK, size=13, weight="bold", pad=8)
        panel_style(ax)
    for ax in axes[-1]:
        ax.set_xlabel("输入特征数", fontsize=10, color=DARK)
    handles = []
    for m in methods:
        color, marker, line = styles[m]
        handles.append(Line2D([], [], color=color, lw=2.8 if m == "flow" else 1.6,
                              ls="none" if m == "flex" else line, marker=marker,
                              mfc="none" if m == "flow" else color, label=NAMES[m]))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.060,.891),
               ncol=4, frameon=False, fontsize=10.3, handlelength=2.6, columnspacing=2.3)
    fig.text(.065, .078, "绿色菱形：茂哥的 512 维 XOR、Ring（三个种子，各六折）。其余绿色圆点：本地单种子六折。",
             size=9.5, color="#465663")
    note = ("旧监督模型缺少 256 维结果；LassoFlexNet 仅有 128、512 维实测点。"
            if methods == MAIN else "外部基线取自原 benchmark，各方法沿用各自的训练配置。")
    fig.text(.065, .043, note + "  跨方案比较采用各自存档的均值。", size=9.5, color="#465663")
    return fig


DAG_SUPPORTS = [("chain", 7), ("chain_fork", 81)]
DAG_COLUMNS = ["chain_top7", "chain_top14", "chain_fork_top81", "chain_fork_top162"]


def dag_budget_results(primary):
    import torch

    freeze_file = OUT / "freeze.json"
    freeze_hash = hashlib.sha256(freeze_file.read_bytes()).hexdigest()
    jobs_data = (OUT / "jobs.json").read_bytes()
    assert hashlib.sha256(jobs_data).hexdigest() == json.loads(freeze_file.read_bytes())["files"]["jobs.json"]
    jobs = [job for job in json.loads(jobs_data) if job["task"] == "dag"]
    assert sorted(j["fold"] for j in jobs) == list(range(6))
    fold_hits = []
    for job in jobs:
        name = job["id"]
        receipt = json.loads((OUT / "folds" / f"{name}.json").read_bytes())
        checkpoint = OUT / "checkpoints" / f"{name}.pt"
        assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == receipt["checkpoint_sha256"]
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert state["identity"] == receipt["id"] == name and state["freeze"] == receipt["freeze"] == freeze_hash
        assert state["case_sha256"] == receipt["case_sha256"] == job["case_sha256"]
        scores = state["scores"].numpy()
        order = np.argsort(-scores, kind="stable")
        original = np.asarray(job["perm"])[order]
        assert len(order) == 2000 and np.all(np.isfinite(scores))
        hits = []
        for task, k in DAG_SUPPORTS:
            saved = receipt["metrics"][task]
            assert order[:k].tolist() == saved["selected"] and saved["k"] == k
            for budget in (k, 2*k):
                assert scores[order[budget-1]] > scores[order[budget]], (name, task, budget)
                hits.append(int(np.count_nonzero(original[:budget] < k)))
            assert hits[-2] == saved["hits"]
        fold_hits.append(hits)

    source = archived(f"{ARCHIVE}/dag-benchmark/plot-data.json")
    assert source["columns"] == DAG_COLUMNS and len(source["benchmark_percent"]) == 21
    values = {name: np.asarray(row) for name, row in source["benchmark_percent"].items()}
    denominators = np.array([7, 7, 81, 81])
    values[NAMES["flow"]] = 100 * np.mean(fold_hits, axis=0) / denominators
    for method, key in [("on", "current_folds"), ("off", "off_folds")]:
        folds = source[key]
        assert sorted(row["fold"] for row in folds) == list(range(6))
        values[NAMES[method]] = 100 * np.mean([row["hits"] for row in folds], axis=0) / denominators
    for i, (task, _) in enumerate(DAG_SUPPORTS):
        for method, previously_reported in primary[task].items():
            assert np.isclose(values[NAMES[method]][2*i], previously_reported)
    return values


def dag_chart(values):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.85), sharey=True)
    fig.subplots_adjust(left=.083, right=.97, top=.71, bottom=.22, wspace=.17)
    fig.text(.063, .92, "DAG：选列预算翻倍后，能多找回多少真特征？", size=20, weight="bold", color=DARK)
    fig.text(.065, .854, "1,000 个样本，2,000 个输入特征。纵轴为六折平均真特征恢复率（%）。", size=10.8, color="#465663")
    featured = {NAMES["flow"]: STYLES[0], "LassoNet": STYLES[1], "Random Forest": STYLES[2],
                NAMES["on"]: STYLES[3], NAMES["off"]: STYLES[4], "TreeSHAP": ("#826622", "v", "--")}
    for i, (ax, (_, k), title) in enumerate(zip(axes, DAG_SUPPORTS, ["Chain", "Chain + Fork"])):
        section = slice(2*i, 2*i+2)
        budgets = [k, 2*k]
        for name, row in values.items():
            if name not in featured:
                ax.plot(budgets, row[section], color="#c6cdd2", lw=.85, marker=".", ms=3.5, zorder=1)
        for name, (color, marker, line) in featured.items():
            flow = name == NAMES["flow"]
            ax.plot(budgets, values[name][section], color=color, marker=marker, ls=line,
                    lw=3 if flow else 1.65, ms=9 if flow else 5.4, markerfacecolor="none" if flow else color,
                    markeredgewidth=1.8 if flow else 1.0, zorder=5 if flow else 3)
        for j, (x, y) in enumerate(zip(budgets, values[NAMES["flow"]][section])):
            ax.annotate(f"{y:.1f}%", (x, y), xytext=(9 if j else -8, 5), textcoords="offset points",
                        ha="left" if j else "right", color=STYLES[0][0], size=10, weight="bold")
        ax.set_title(f"{title}   ·   {k} 个真特征", loc="left", fontsize=13, weight="bold", color=DARK, pad=8)
        ax.set(xticks=budgets, xticklabels=[f"Top-{x}" for x in budgets], xlim=(.80*k, 2.20*k),
               ylim=(-2, 47), yticks=[0, 10, 20, 30, 40])
        ax.set_xlabel("选入的特征数", fontsize=10, color=DARK)
        panel_style(ax)
    handles = [Line2D([], [], color=c, marker=m, ls=s, lw=2, label=NAMES["rf"] if name == "Random Forest" else name)
               for name, (c, m, s) in featured.items()]
    handles.append(Line2D([], [], color="#bdc6cc", lw=1.3, label="其余 18 种外部基线"))
    fig.legend(handles=handles, ncol=4, frameon=False, fontsize=9.5, loc="upper left",
               bbox_to_anchor=(.058,.849), columnspacing=1.8)
    fig.text(.065,.065,"同一面板内，恢复率的分母固定为真特征数。Flow Matching 两点来自同一组六折排名。外部基线沿用原表的预处理和列置换。",
             fontsize=9.4, color="#465663")
    return fig


def main():
    for family in ["Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC", "SimHei"]:
        if family in font_manager.get_font_names():
            break
    else:
        raise RuntimeError("Install a Chinese sans-serif font to render the plot labels")
    plt.rcParams.update({"font.family": family, "axes.unicode_minus": False, "pdf.fonttype": 42})
    points, author, dag = load_results()
    dag_values = dag_budget_results(dag)
    with PdfPages(OUT / "flow_baselines.pdf") as pdf:
        for title, methods in PAGES:
            fig = dimension_chart(title, methods, points, author)
            if methods == MAIN:
                fig.savefig(OUT / "flow_baselines.png", dpi=180)
            pdf.savefig(fig)
            plt.close(fig)
        fig = dag_chart(dag_values)
        fig.savefig(OUT / "flow_baselines_dag.png", dpi=160)
        fig.savefig(OUT / "flow_baselines_dag.pdf")
        with (OUT / "flow_baselines_dag.csv").open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["method", *(f"{column}_percent" for column in DAG_COLUMNS)])
            for name, row in dag_values.items():
                writer.writerow([name, *row])
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    main()
