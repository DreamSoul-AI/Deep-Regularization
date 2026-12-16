# Deep-Regularization 仓库约定

Research evidence and reproducibility notes. Consult the retained research index and existing execution restrictions below.

## 研发入口

- [项目首页](README.md) 维护用途、安装和使用方式。
- [研发文档导航](docs/README.md) 定位现行设计、计划与历史记录。

## XOR / Ring thread integrated — 2026-09-20

The user requested summarizing this research thread into main. The bounded integration contains documentation and evidence snapshots, not a replacement of main's model implementation. Start with [the thread summary](docs/research/20260920-xor-ring-thread/README.md), [meeting report](docs/research/20260920-xor-ring-thread/MEETING_REPORT.md), and [provenance](docs/research/20260920-xor-ring-thread/PROVENANCE.md).

- New experiments have been paused by the user since 2026-09-18. This documentation integration does not authorize training, inference, tuning, retries, paper rewrites, or default promotion.
- The audited research ledger is 4080 selectors; 24 earlier selected-support refits are separate.
- GRN-FS-Five-v1 and Five-SlowPath-v1 are retained research candidates. Ring gains are established in their stated comparisons, but the original joint non-regression gate and minimality claim remain unmet. High-dimensional XOR and DAG limitations must remain visible.
- Legacy-poly2 (old Ring full polynomial configuration) and WN-legacy (raw-input historical path) are different references. Do not splice their results into one curve or claim exact historical runtime recovery.
- Gate/score theory, A/D controls and passive alternative-score diagnostics were already discussed on 09/06. An active gradient-score feedback algorithm remains unimplemented; distinguish it from completed diagnostics.
- Use Top-k recovery as the primary metric. Preserve dataset identities, pairing limitations, failed screens, and the distinction between retained versions and promoted defaults.
- Source snapshots preserve original bytes and may contain links specific to their original workspace. They are evidence, not runnable main modules. Full checkpoints and runtime artifacts remain in the integration research workspace.

The original research workspace keeps retained research under `research/legacy-migration/`. Do not alter or retire that workspace as incidental cleanup. This main worktree contains a portable report/evidence package with a standard-library verifier; see its README for the verification command.

## Workspace 采用记录

- 来源 [Workspace 098bd2e](https://github.com/DreamSoul-AI/workspace/tree/098bd2eccf23eb1e6d77a3eec6db51e6bc387daf)。采用范围为Learnings 命名与分发、文档规范配置、长作业检查点与恢复、调研、研究计划与研究结论归档。项目专用流程见本文件。


## 本轮文档布局

通用调研、文献调研按各自职责在 `docs/` 下维护，同课题的大纲与正文就近保存；导航见 [研发文档](docs/README.md)。已有设计、两类计划与记录沿现行位置分别维护，不为分类建立空目录。 `docs/research/` 是保留的研究证据包，`docs/ranking-dashboard/`（当前分支存在时）是排名结果与附件，不按调研目录改名。

- 目录职责局部采用 [Workspace 0f8d1f9](https://github.com/DreamSoul-AI/workspace/blob/0f8d1f9f5664ea817099ba5e52cd1e671f61475d/templates/software-engineering/AGENTS.template.md)：移除强制 Search 总目录约定，按实际材料维护入口、目录和引用；保留原整版基线及项目专有约定。
