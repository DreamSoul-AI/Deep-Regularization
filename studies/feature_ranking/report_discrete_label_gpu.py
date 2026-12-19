"""Recompute selected Auto C, paired rankings and GPU classification figures."""

import argparse
import csv
import json
from pathlib import Path

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


ARMS = ('direct_ce','gaussian_endpoint_mse','discrete_posterior_ce')
LABELS = ('CE + ADMM','Gaussian Flow + ADMM','Discrete Flow + ADMM')


def recompute(root):
    rows = []
    protocol = json.loads((root/'protocol.json').read_text(encoding='utf-8'))
    for cell in protocol['cells']:
        with np.load(cell['path'],allow_pickle=False) as case:
            support = case['support'].copy()
        for arm in ARMS:
            p = root/(cell['name']+'__'+arm+'.json')
            record = json.loads(p.read_text(encoding='utf-8'))
            chosen = min(range(len(record['candidates'])),key=lambda j:record['candidates'][j]['validation_loss'])
            assert chosen == record['selected_index']
            candidate = record['candidates'][chosen]
            score = np.asarray(candidate['A'])*np.abs(candidate['gate'])
            assert np.allclose(score,candidate['scores'],atol=2e-7,rtol=1e-6)
            order = np.argsort(-np.asarray(candidate['scores']),kind='stable')
            ranks = (np.argsort(order)[support]+1).tolist()
            assert ranks == candidate['truth_ranks']
            assert sum(v <= 2 for v in ranks) == candidate['top2_hits']
            generated = record['outer_x_only']
            acc = float(np.mean(np.asarray(generated['generated_classes'])==generated['truth_classes']))
            assert abs(acc-generated['x_only_label_accuracy']) < 1e-7
            cost = record['warmup']['seconds']+sum(c['training']['seconds'] for c in record['candidates'])
            rows.append(dict(task=cell['name'].split('-')[0],fold=int(cell['name'].split('fold')[-1]),arm=arm,
                             ranks=ranks,hits=candidate['top2_hits'],c=record['selected_c'],accuracy=acc,
                             warm_ranks=record['warmup']['truth_ranks'],parameters=record['parameter_count'],
                             seconds=cost,source=p.as_posix()))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    rows = recompute(args.input)
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'paired.csv').open('w',encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for task in ('ring','xor'):
        for arm in ARMS:
            subset = [r for r in rows if r['task']==task and r['arm']==arm]
            assert len(subset)==6
            summary.append(dict(task=task,arm=arm,folds=len(subset),both=sum(r['hits']==2 for r in subset),
                                truth_recall=sum(r['hits'] for r in subset)/12,
                                mean_x_only_accuracy=float(np.mean([r['accuracy'] for r in subset])),
                                selected_c=[r['c'] for r in subset],
                                warm_both=sum(all(v<=2 for v in r['warm_ranks']) for r in subset)))
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    fig,axes = plt.subplots(2,2,figsize=(11,7),layout='constrained')
    colors = ('#626b78','#218aab','#c26834')
    for i,task in enumerate(('ring','xor')):
        for j,arm in enumerate(ARMS):
            selected = sorted([r for r in rows if r['task']==task and r['arm']==arm],key=lambda r:r['fold'])
            axes[i,0].bar(np.asarray([r['fold'] for r in selected])+(j-1)*.23,
                          [r['hits'] for r in selected],width=.22,
                          color=colors[j],label=LABELS[j],alpha=.9)
            stat = next(s for s in summary if s['task']==task and s['arm']==arm)
            warm_recall = np.mean([sum(v<=2 for v in r['warm_ranks'])/2 for r in selected])
            axes[i,1].bar(j-.17,100*warm_recall,width=.32,color=colors[j],alpha=.35,
                          label='Y warmup' if j==0 else None)
            axes[i,1].bar(j+.17,100*stat['truth_recall'],width=.32,color=colors[j],
                          label='Selected ADMM endpoint' if j==0 else None)
        axes[i,0].set(title=task.upper()+' — true features in Top-2',xlabel='Fold',ylabel='Number recovered',
                      xticks=range(6),yticks=(0,1,2),ylim=(-.12,2.15))
        axes[i,0].grid(alpha=.2)
        axes[i,1].set(title=task.upper()+' — warmup versus selected endpoint',ylabel='True-feature recall in Top-2 (%)',
                      xticks=range(3),xticklabels=('CE','Gaussian','Discrete'),ylim=(0,110))
        axes[i,1].legend(fontsize=8)
    axes[0,0].legend(fontsize=8)
    fig.suptitle('512 features | 6 paired Fold per task | Auto C | one data/model seed')
    fig.savefig(args.output/'classification-ranking.png',dpi=160)
    fig.savefig(args.output/'classification-ranking.svg')
    plt.close(fig)
    text = ['# 512 维分类标签 Flow 的 GPU 对照','',
            '同一批 Ring、XOR 数据，各六个 Fold。普通 CE、连续高斯标签 Flow、离散类别 Flow 全部保留 gate、原 ADMM 和各自 Auto C。此处只汇报特征排名与标签生成检查，没有选后下游重训。','',
            '| 数据集 | 方法 | 两列真值都进 Top-2 | 真值召回率 |',
            '| --- | --- | ---: | ---: |']
    for s in summary:
        label = LABELS[ARMS.index(s['arm'])]
        text.append(f"| {s['task'].upper()} | {label} | {s['both']}/6 | {100*s['truth_recall']:.1f}% |")
    text.extend(['','![配对分类与排名](classification-ranking.png)','',
                 '左图为每个 Fold 的前二真值数量；右图为 Y 预热末与选中 ADMM 终点的真值召回率。','',
                 '## 标签生成检查','',
                 '| 数据集 | CE 决策准确率 | 连续 Flow 一次生成准确率 | 离散 Flow 一次生成准确率 |',
                 '| --- | ---: | ---: | ---: |'])
    for task in ('ring','xor'):
        accuracies = [100*next(s for s in summary if s['task']==task and s['arm']==arm)['mean_x_only_accuracy'] for arm in ARMS]
        text.append(f'| {task.upper()} | {accuracies[0]:.2f}% | {accuracies[1]:.2f}% | {accuracies[2]:.2f}% |')
    text.extend(['',
                 '此表仅检查训练出的模型能否仅凭 X 给出正确 Y。CE 使用四个时间点平均类别概率的确定性决策；两种 Flow 分别从独立噪声/随机类别出发，生成一次标签。生成随机性和决策规则不同，不能据此宣称某种下游分类器更好。','',
                 'XOR 三组在 Y 预热末均为 0/6 双命中，选中 ADMM 终点均为 6/6。Ring 三组在预热末与终点均为 6/6。这是训练阶段的实测变化，是否来自 ADMM 本身还需与同预算、关闭 ADMM 的继续训练比较。','',
                 '## 配对与选择规则','',
                 '- 原数据 seed 0，模型 seed 0，六个 Fold 属于同一数据集的交叉验证，不是六个独立数据 seed。',
                 '- 每 Fold 拟合 705 或 706 行，内层验证 128 行，外层测试 166 或 167 行，512 列；没有重新生成数据。',
                 '- 共用 X 预训练 1500 步；各目标 Y 预热 3000 步，50% 整列 dropout；每档 ADMM 6000 步，正式阶段无 dropout。',
                 '- Y 预热及 ADMM 的 AdamW 学习率均为常数 0.001；X 预训练保留原有余弦配置。ρ=0.03，每32步及终点更新 Z/u。',
                 '- 每个目标在自己的预热末校准三档 C，最小化该目标的内层验证损失选档。CE 和 MSE 不跨目标比较大小。真值和外层测试不参与 C 选择。',
                 '- 终点直接按 A|g| 排序，没有给排名额外做 soft threshold；Y 的类别入口不加可删 gate。',
                 '- 同一 Fold 共用初始 X 骨干，两个 CE 头的初始化相同；Gaussian 输出1维、CE输出2维，完整参数张量有相应头部尺寸差异。','',
                 '## 逐 Fold 结果','',
                 '| 数据集 | Fold | CE 真值名次 | 连续 Flow 真值名次 | 离散 Flow 真值名次 |',
                 '| --- | ---: | --- | --- | --- |'])
    for task in ('ring','xor'):
        for fold in range(6):
            ranks = [next(r for r in rows if r['task']==task and r['fold']==fold and r['arm']==arm)['ranks'] for arm in ARMS]
            text.append(f"| {task.upper()} | {fold} | {ranks[0]} | {ranks[1]} | {ranks[2]} |")
    text.extend(['','## 当前候选结构','',
                 '本轮采用论文对齐候选中的原32通道普通 MLP。尚未比较 G/Q、AdaLN 或其他新骨干，也没有将该候选提升为项目默认。','',
                 '```mermaid','flowchart TD',
                 '  X["X：B × 512"] --> S["逐列7个高斯响应 + 原值：B × 512 × 8"]',
                 '  T["时间 t：B × 1"] --> L["四路局部时间基"]',
                 '  S --> B["空间与时间相乘：B × 512 × 32"]',
                 '  L --> B',
                 '  B --> G["每列乘一个 gate，共512个"]',
                 '  G --> F["展开为 B × 16384"]',
                 '  T --> E["全局时间编码：B × 16"]',
                 '  Y["当前离散类别 Y_t"] --> C["二分类编码：B × 1；不删 Y"]',
                 '  F --> P["拼接：B × 16401"]',
                 '  E --> P','  C --> P',
                 '  P --> M["MLP：16401 → 128 → 128 → 128 → 128 → 2"]',
                 '  M --> O["干净类别后验概率"]','```','',
                 '这是条件生成 Y，不生成 X。训练的当前类别 Y_t 来自真实 Y 与随机源类别之间的概率混合，类别状态始终离散；推理从随机类别出发，仅给 X。',
                 '[Meta 离散概率路径](https://facebookresearch.github.io/flow_matching/generated/flow_matching.path.MixtureDiscreteProbPath.html) · [论文](https://arxiv.org/abs/2407.15595)','',
                 '## 复核依据与边界','',
                 '[完整配对表](paired.csv) · [复算汇总](summary.json) · [可编辑图](classification-ranking.svg)。原始训练协议、每档 JSON、选中模型与退出码位于本轮 `.tmp` 运行根目录。CPU 仅做汇总绘图，训练和接口更新对照均用 GPU。',
                 '本轮为二分类、512维、单数据seed的配对验证，不能据此外推多分类、2048维、真实数据或稳定优于连续 Flow。两个旧理论继续暂停。'])
    (args.output/'report.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(json.dumps(dict(verified_rows=len(rows),summary=summary),ensure_ascii=False))


if __name__ == '__main__':
    main()
