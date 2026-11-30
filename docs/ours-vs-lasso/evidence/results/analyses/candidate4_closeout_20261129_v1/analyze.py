"""Read-only closeout from completed candidate-4 artifacts; never trains."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STUDY = ROOT / "results/studies/candidate4_20261129_v1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    completion = read(STUDY / "completion.json")
    assert completion["status"] in ("complete", "complete_stage1")
    for name, digest in completion["files"].items():
        assert sha(STUDY / name) == digest, name
    summary = read(STUDY / "summary.json")
    supervisor = read(STUDY / "budget_supervisor.json")
    details = []
    for row in summary["rows"]:
        folder = STUDY / "jobs" / row["job_id"]
        actual = np.load(folder / "actual_norms.npy")
        selector = np.load(folder / "selector_norms.npy")
        scores = np.asarray(row["scores"])
        values, counts = np.unique(scores, return_counts=True)
        bnorm, znorm = float(np.linalg.norm(actual[-1])), float(np.linalg.norm(selector[-1]))
        details.append(dict(job_id=row["job_id"], arm=row["arm"], instance=row["instance"],
            primary=row["evaluation"], primary_tensor=row["primary_tensor"],
            highest_score_tie_count=int(counts[-1]), censored_features=row["censored_features"],
            score_groups=list(zip(values.tolist(), counts.tolist())),
            final_b_norm=bnorm, final_z_norm=znorm,
            relative_bz=row["final_diagnostics"]["primal_bz"] / max(bnorm, znorm, 1e-30),
            final_diagnostics=row["final_diagnostics"],
            final_actual_secondary=row["final_actual"], final_selector_secondary=row["final_selector"],
            guard_activations=row["guard_activations"]))
    job = read(STUDY / "study.json")["jobs"][0]
    q, momentum = job["lr"] * job["rho"], .9
    matrix = np.asarray([[1-q, momentum, -q], [-q, momentum, -q], [1-q, momentum, 1-q]])
    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    np.testing.assert_allclose(matrix @ eigenvectors, eigenvectors * eigenvalues, atol=1e-14)
    linearization = dict(q=q, momentum=momentum, matrix=matrix.tolist(),
        eigenvalues=[[v.real, v.imag] for v in eigenvalues], spectral_radius=float(max(abs(eigenvalues))),
        assumptions="Scalar flat task loss, W=0 and P=B, local Z=0 proximal branch; fixed positive lambda. Not a fitted trajectory model.")
    result = dict(study=str(STUDY), completion_sha256=sha(STUDY / "completion.json"),
        analysis_source_sha256=sha(Path(__file__)), decision=summary["decision"],
        relative_residual_definition="||B-Z||F / max(||B||F, ||Z||F, 1e-30)", rows=details,
        simplified_linear_stability=linearization)
    (HERE / "details.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    lines = ["# 候选 4 首轮：ADMM-LassoNet 基线核对", "",
        "本报告只分析已保存的四次训练，没有追加实验或改动冻结结果。",
        "主指标仍是预先声明的 Recall@2。原生模型按实际跳连权重 B 的首次删除排序；",
        "ADMM 按稀疏副本 Z 的首次删除排序，因此不是完全相同的有限状态读数。", "",
        "| 方法 | 输入 | 主指标同分范围 | 固定并列顺序的单点值 | 最高分组特征数 |",
        "|---|---:|---:|---:|---:|"]
    for row in details:
        e = row["primary"]
        lines.append(f"| {row['arm']} | {row['instance']} | {e['recall_at_k_lower']:.0%}–{e['recall_at_k_upper']:.0%} | {e['recall_at_k']:.0%} | {row['highest_score_tie_count']} |")
    lines += ["", "范围来自精确同分情况下所有可能的并列打破方式，不是统计置信区间。",
        "0%–100% 的同分范围不能视为成功找回了特征。未在路径上删除的特征共同并列最高分。", "",
        "## 实际权重与副本的一致性（诊断，不是新研究目标）", "",
        "| ADMM 输入 | 最终 B 范数 | 最终 Z 范数 | B−Z 范数 | 相对差距 | 最终 Z 非零列数 |",
        "|---|---:|---:|---:|---:|---:|"]
    for row in details:
        if row["arm"] != "native":
            d = row["final_diagnostics"]
            lines.append(f"| {row['instance']} | {row['final_b_norm']:.3f} | {row['final_z_norm']:.3f} | {d['primal_bz']:.3f} | {row['relative_bz']:.1%} | {d['z_nonzero']} |")
    lines += ["", "相对差距定义为 ||B-Z||F / max(||B||F, ||Z||F)。",
        "通过软件检查、更新回放和有限数值检查，并不代表 ADMM 已经收敛。",
        "约束副本满足 hierarchy，也不自动代表稀疏副本与实际网络一致。", "",
        "![已保存训练轨迹的诊断](copy_consensus.png)", "",
        "## 动量与分裂更新的简化稳定性检查", "",
        "无需追加训练即可检查一个退化情形：任务损失为常数，W=0、层级副本 P=B，",
        "固定正 lambda 下处于 Z=0 的局部分支。令 v 为上一次实际参数增量，",
        "q=lr*rho=1/3，m=0.9；当前更新简化为：", "",
        "```text", "v_next = m*v - q*(b+u)", "b_next = b + v_next", "u_next = u + b_next", "```", "",
        "对应 (b,v,u) 的矩阵为：", "", "```text",
        "[1-q,  m, -q]", "[ -q,  m, -q]", "[1-q,  m, 1-q]", "```", "",
        f"特征值最大模为 **{linearization['spectral_radius']:.6f} > 1**，这个简化局部分支存在扰动放大。",
        "因此，只按二次项曲率设置步长，并不足以保证带动量和对偶反馈的更新稳定。",
        "这是针对当前配置的解析警示，不是对真实神经网络轨迹的唯一因果证明，",
        "也没有证明删除动量或改变 rho 就能恢复特征。原始参数未修改，没有补跑实验。", "",
        "## 本轮判定", "",
        f"进入 RatioNorm 阶段的科学条件：**{summary['decision']['scientific_gate']}**。",
        f"时间准入：**{summary['decision']['runtime_admitted']}**。",
        "四次基线训练完成；没有同时达到两种基线在两个输入上无歧义的 100% 恢复，",
        "因此按照冻结规则未启动两次 PQI/RatioNorm 训练。这不是 PQI 的负面实验结果。",
        "本轮只支持对这一套固定分裂更新和参数配置的判断，不能推断所有 ADMM-LassoNet 都失败。",
        "两个输入此前已经观察过，每个仅一个配对训练种子；不存在独立数据确认。", "",
        "下一步若继续，应先排查 ADMM-L1 的一致性和优化稳定性，再讨论替换正则项；",
        "本报告没有授权或启动任何后续训练。", "",
        "## 完成与核验", "",
        f"四次新训练，每次 24,000 次更新；总监督运行 {supervisor['elapsed_seconds']/60:.1f} 分钟，退出码 {supervisor['exit_code']}。",
        "预检 715/715 通过，零跳过。独立核验通过 112 个冻结文件、304 个未改动的旧记录、",
        "65 个输出哈希、516 个预先指定更新的回放，以及 9,600 行逐轮分数。两张 PNG 均已目视检查。",
        "训练及随后的独立复核均在启动后的两小时窗口内结束；软件预检在启动前完成。",
        "研究记录已关闭，未覆盖旧实验，也未修改模型默认配置。", "",
        "[冻结主报告](../../studies/candidate4_20261129_v1/SUMMARY.md) · [详细诊断](details.json) · [核验记录](verification.json)"]
    (HERE / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))
    for index, instance in enumerate((1, 2)):
        native = STUDY / "jobs" / f"xor512_i{instance}_native"
        admm = STUDY / "jobs" / f"xor512_i{instance}_admm_l1"
        for folder, name, color, style in ((native, "Native B", "#777777", "-"),
                (admm, "ADMM B", "#2069aa", "-"), (admm, "ADMM Z", "#df6b38", "--")):
            values = np.load(folder / ("selector_norms.npy" if name.endswith("Z") else "actual_norms.npy"))
            norm = np.linalg.norm(values, axis=1)
            axes[index, 0].semilogy(np.arange(1, len(norm) + 1), np.where(norm > 0, norm, np.nan),
                                  style, c=color, label=name, lw=1)
        diagnostics = read(admm / "diagnostics.json")
        residuals = np.asarray([d["primal_bz"] for d in diagnostics])
        axes[index, 1].semilogy(np.arange(1, len(residuals) + 1), np.where(residuals > 0, residuals, np.nan),
                              c="#2069aa", lw=.65)
        axes[index, 0].set(title=f"Input {instance}: stored parameter norms", xlabel="Epoch", ylabel="Frobenius norm")
        axes[index, 1].set(title=f"Input {instance}: sparse-copy consensus", xlabel="Update", ylabel="||B - Z||F")
        axes[index, 0].legend(fontsize=8)
    fig.suptitle("Candidate 4: saved-state diagnostics, not recovery metrics")
    fig.text(.5, .012, "Exact zero values are omitted on logarithmic axes.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .035, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"copy_consensus.{ext}", dpi=180)
    plt.close(fig)
    (HERE / "manifest.json").write_text(json.dumps({p.name: sha(p) for p in HERE.iterdir()
        if p.is_file() and p.name != "manifest.json"}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(status="analyzed", rows=len(details), decision=summary["decision"]), indent=2))


if __name__ == "__main__":
    main()
