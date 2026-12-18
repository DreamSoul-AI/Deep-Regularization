"""Recompute dimension and DAG rankings from the accepted saved models."""
from collections import defaultdict
import csv
from io import StringIO
import json
from statistics import mean

import torch
import numpy as np

from .flow_dimension_dag import OLD, OUT, TASKS, atomic, gitfile, read, sha


def csv_text(rows):
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def audit():
    jobs = read(OUT / "jobs.json")
    freeze = read(OUT / "freeze.json")
    key = sha(OUT / "freeze.json")
    for n, h in freeze["files"].items():
        assert sha(OUT/n) == h, n
    status = read(OUT/"run_status.json")
    assert status["status"] == "complete" and status["freeze"] == key
    assert status["accepted"] == status["total"] == len(jobs) == 114
    assert {p.stem for p in (OUT/"checkpoints").glob("*.pt")} == {j["id"] for j in jobs}
    assert {p.stem for p in (OUT/"folds").glob("*.json")} == {j["id"] for j in jobs}
    rows = []
    for j in jobs:
        r = read(OUT/"folds"/(j["id"]+".json"))
        ck = OUT/"checkpoints"/(j["id"]+".pt")
        assert sha(ck) == r["checkpoint_sha256"] and r["freeze"] == key
        state = torch.load(ck, map_location="cpu", weights_only=True)
        assert state["freeze"] == key and state["identity"] == r["id"] == j["id"]
        assert state["case_sha256"] == j["case_sha256"] == r["case_sha256"]
        d = j["d"]
        weights = state["model"]["endpoint.0.weight"][:, :32*d].numpy().reshape(128, d, 32)
        norm = np.sqrt(np.einsum("ijk,ijk->j", weights, weights, dtype=np.float64))
        check_scores = norm * np.abs(state["model"]["gate"].numpy())
        scores = state["scores"].numpy()
        np.testing.assert_allclose(check_scores, scores, rtol=2e-5, atol=1e-6)
        perm = j["perm"]
        for label, true in j["truth"].items():
            k = len(true)
            top = sorted(range(d), key=lambda i: -float(scores[i]))[:k]
            raw = [perm[i] for i in top]
            hits = sum(i < k for i in raw)
            assert sorted(perm[i] for i in true) == list(range(k))
            saved = r["metrics"][label]
            assert saved["selected"] == top and saved["hits"] == hits
            edge = float(scores[top[-1]])
            certain = {p for p, value in zip(perm, scores.tolist()) if value > edge}
            boundary = {p for p, value in zip(perm, scores.tolist()) if value == edge}
            remaining = k - len(certain)
            true_original = set(range(k))
            fixed_hits = len(certain & true_original)
            assert saved["low"] == fixed_hits + max(0, remaining - len(boundary - true_original))
            assert saved["high"] == fixed_hits + min(remaining, len(boundary & true_original))
            assert saved["boundary_tie"] == (remaining < len(boundary))
            independent = {perm[i] for i in np.argsort(-check_scores, kind="stable")[:k]}
            assert certain <= independent <= certain | boundary, (j["id"], label)
            rows.append(dict(source="local", dimension=d, task=label, seed=0, fold=j["fold"], k=k,
                             hits=hits, recall=hits/k, tie_low=saved["low"]/k, tie_high=saved["high"]/k,
                             boundary_tie=saved["boundary_tie"], selected_original=json.dumps(raw)))
    for r in read(OUT/"reference.json")["rows"]:
        scores = r["scores"]
        top = sorted(range(512), key=lambda i: -scores[i])[:2]
        assert set(top) == {0,1} and min(scores[:2]) > max(scores[2:])
        rows.append(dict(source="collaborator", dimension=512, task=r["task"], seed=r["seed"], fold=r["fold"],
                         k=2, hits=2, recall=1., tie_low=1., tie_high=1., boundary_tie=False,
                         selected_original=json.dumps(top)))
    assert len(rows) == 156
    return rows


def plot_dimensions(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dims = [128, 256, 512, 1024, 2048]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    for ax, task in zip(axes.flat, TASKS):
        cells = [next(r for r in summary if (r["dimension"], r["task"]) == (d, task)) for d in dims]
        for field, label, color, marker in [
                ("mean_recall", "Conditional Y, local", "#126e60", "o"),
                ("old_on", "Supervised, dropout on", "#b2672b", "^"),
                ("old_off", "Supervised, dropout off", "#616a7a", "s")]:
            values = [100*r[field] if r[field] is not None and
                      (field != "mean_recall" or r["source"] == "local") else np.nan for r in cells]
            ax.plot(dims, values, marker=marker, color=color, lw=1.8, label=label)
        ref = [r for r in cells if r["source"] == "collaborator"]
        if ref:
            ax.scatter([r["dimension"] for r in ref], [100*r["mean_recall"] for r in ref],
                       marker="D", s=65, facecolors="none", edgecolors="#126e60", lw=2,
                       zorder=5, label="Conditional Y, author")
        ax.set_xscale("log", base=2)
        ax.set_xticks(dims, labels=[str(d) for d in dims])
        ax.set_ylim(-4, 105)
        ax.set_title(f"{task.upper()} (K={TASKS[task]})")
        ax.grid(axis="y", alpha=.22)
    for ax in axes[:,0]:
        ax.set_ylabel("Mean Recall@K (%)")
    for ax in axes[-1]:
        ax.set_xlabel("Original feature dimension")
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0,.09,1,1))
    fig.savefig(OUT/"dimension_recall.png", dpi=160, facecolor="white")
    plt.close(fig)


def main():
    torch.set_num_threads(1)
    rows = audit()
    groups = defaultdict(list)
    for r in rows:
        groups[r["dimension"], r["task"]].append(r)
    old = defaultdict(list)
    for f in ("results.jsonl", "highdim/results.jsonl"):
        for r in map(json.loads, gitfile(OLD, "docs/ours-vs-lasso/current-dropout/"+f).splitlines()):
            for label, cell in r["metrics"].items():
                old[r["dimension"], r["task"] if label == "support" else label, r["arm"]].append(cell["recall"])
    summary = []
    for (d, task), members in sorted(groups.items()):
        def prior(arm):
            previous = old[d, task, arm]
            return mean(previous) if previous else None
        summary.append(dict(dimension=d, task=task, source=members[0]["source"], folds=len(members),
                            mean_recall=mean(m["recall"] for m in members),
                            all_true=sum(m["hits"] == m["k"] for m in members),
                            tied_folds=sum(m["boundary_tie"] for m in members),
                            mean_low=mean(m["tie_low"] for m in members), mean_high=mean(m["tie_high"] for m in members),
                            old_on=prior("on"), old_off=prior("off")))
    assert len(summary) == 22
    atomic(OUT/"fold_metrics.csv", csv_text(rows))
    atomic(OUT/"metrics.csv", csv_text(summary))
    plot_dimensions(summary)
    lines = ["# 维度与 DAG 的特征恢复结果", "", "114 个本地拟合已逐一核对检查点哈希，独立复算 120 个任务折读数。"
             "另复核 36 个作者保存的终点。", "",
             "| 维度 | 任务 | 来源 | 平均 Recall@K | 找齐真列 | 旧版开 dropout | 旧版关 dropout |",
             "|---:|---|---|---:|---:|---:|---:|"]
    def pct(value):
        return "—" if value is None else f"{100*value:.2f}%"
    for r in summary:
        source = "本地" if r["source"] == "local" else "茂哥"
        lines.append(f"| {r['dimension']} | {r['task']} | {source} | {pct(r['mean_recall'])} | "
                     f"{r['all_true']}/{r['folds']} | {pct(r['old_on'])} | {pct(r['old_off'])} |")
    ties = sum(r["boundary_tie"] for r in rows)
    lines += ["", f"表中“找齐真列”表示当折 K 个真特征全部进入前 K 名。156 个读数中有 {ties} 个在第 K 名处并列。"
              "DAG 的两个指标来自同一批六个模型，分别用排名前 7 列评估 chain，用排名前 81 列评估 chain+fork。", "",
              "本地合成数据使用种子 0，每个维度、每种任务各生成一份数据，再做六折。"
              "茂哥的两个 512 维参考点使用种子 7、8、9，各做六折。", "",
              "本地纯 Ring 采用作者的 Ring 正则强度，混合任务和 DAG 沿用 XOR 强度。"
              "旧监督模型使用全部外层训练行，本次条件去噪每折另预留 128 行，实际使用 705 或 706 行。"
              "旧监督结果可用于描述差异，256 维为新增维度。", "",
              "![四个合成任务的特征恢复率](dimension_recall.png)", "",
              "[逐折结果与并列范围](fold_metrics.csv) · [汇总 CSV](metrics.csv) · [冻结协议](PROTOCOL.md)"]
    atomic(OUT/"COMPARISON.md", "\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
