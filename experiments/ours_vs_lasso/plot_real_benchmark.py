"""Plot verified binary Feature-Selection-Benchmark results from the saved predictions."""
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
import numpy as np
from report_real_benchmark import metrics


ROOT = Path(__file__).resolve().parents[2] / 'docs/ours-vs-lasso/real-benchmark'
DATA = ('arcene', 'madelon', 'dexter', 'dorothea', 'gisette')
COLORS = ['#007769', '#B34D1C', '#445D91']
INK = '#162F43'
MUTED = '#4D6477'


def read():
    with (ROOT / 'scores.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    scores, ranks, counts = [], [], []
    for d in DATA:
        valid = [r for r in rows if r['dataset'] == d and r['status'] == 'scored']
        counts.append(len(valid))
        local = [next(r for r in valid if r['source'] == 'local' and r['method'].startswith(name))
                 for name in ('Ours', 'LassoFlexNet')]
        values, positions = [], []
        for i, name in enumerate(('flow', 'flex', 'rf')):
            base = ROOT / 'evidence' / f'{d}-{name}'
            meta = json.loads(base.with_suffix('.json').read_text(encoding='utf-8'))
            assert meta['profile'] == 'reduced' and meta['test_hash'] == local[0]['test_labels_sha256']
            with np.load(str(base) + '-pred.npz') as pred:
                y, p = pred['y'], pred['prob']
                auc, ap = metrics(y, p)
                score = np.sqrt(auc * ap)
            assert abs(score - meta['score']) < 1e-6
            if i < 2:
                r = local[i]
                assert abs(score - float(r['score'])) < 1e-6
                rank = 1 + sum(float(v['score']) > float(r['score']) for v in valid)
                assert rank == int(r['rank']) and len(valid) == int(r['number_scored'])
                positions.append(rank)
                score = float(r['score'])
            values.append(score)
        scores.append(values)
        ranks.append(positions)
    return np.array(scores).T, np.array(ranks).T, counts


def main():
    scores, ranks, counts = read()
    print('Our score minus Flex and RF:', scores[0] - scores[1:], 'mean rank:', ranks.mean(axis=1))
    fonts = {f.name for f in fontManager.ttflist}
    family = next(name for name in ('Microsoft YaHei', 'Noto Sans CJK SC', 'SimHei', 'PingFang SC')
                  if name in fonts)
    mpl.rcParams.update({'font.family': family, 'pdf.fonttype': 42, 'font.size': 11,
                         'text.color': INK, 'axes.unicode_minus': False})
    fig = plt.figure(figsize=(11, 8.8), facecolor='white')
    fig.text(.049, .953, '真实数据上的特征选择表现', fontsize=21, weight='bold')
    fig.text(.049, .913, 'Feature-Selection-Benchmark   /   5 个二分类数据集   /   统一用 500 棵树的随机森林评估',
             color=MUTED, fontsize=11)
    a = fig.add_axes([.132, .585, .829, .235])
    b = fig.add_axes([.132, .158, .829, .227])
    x = np.arange(len(DATA))
    for ax in (a, b):
        ax.set_xlim(-.20, 4.20)
        ax.set_xticks(x, [d.upper() for d in DATA])
        ax.tick_params(length=0, pad=7, labelcolor=MUTED, labelsize=10.5)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#DFE7EC', lw=.9)
    a.set_ylim(.816, 1.009)
    a.set_yticks([.84, .88, .92, .96, 1.0])
    b.set_ylim(23.5, -.5)
    b.set_yticks([1, 5, 10, 15, 20])
    fig.text(.049, .856, 'A    综合分数  ↑', weight='bold', fontsize=13)
    fig.text(.049, .415, 'B    排名  ·  越靠上越好', weight='bold', fontsize=13)
    labels = ['我们的方法', 'LassoFlexNet', 'RF 选列']
    for i in (2, 1, 0):
        style = dict(color=COLORS[i], lw=[2.6, 2, 1.9][i], ls=['-', '--', ':'][i],
                     marker=['o', 's', 'D'][i], ms=[7, 8, 10][i], mew=1.5,
                     mfc='white' if i else COLORS[i], mec=COLORS[i], zorder=5-i)
        a.plot(x, scores[i], label=labels[i], **style)
        if i < 2:
            b.plot(x, ranks[i], **style)
            for j, rank in enumerate(ranks[i]):
                shift = 12 if rank < ranks[1-i, j] else -13
                b.annotate(str(rank), (j, rank), xytext=(0, shift), textcoords='offset points',
                           color=COLORS[i], va='center', ha='center', weight='bold', fontsize=10,
                           bbox=dict(facecolor='white', edgecolor='none', pad=.55))
        y = .516 - i * .028
        fig.text(.105, y, labels[i], color=COLORS[i], ha='right', va='center', fontsize=10)
        for j, value in enumerate(scores[i]):
            pos = .132 + .829 * (j + .20) / 4.4
            fig.text(pos, y, f'{value:.5f}', ha='center', va='center', color=COLORS[i],
                     weight='bold' if value == max(scores[:, j]) else 'normal', fontsize=10)
    lines, names = a.get_legend_handles_labels()
    fig.legend(lines[::-1], names[::-1], bbox_to_anchor=(.96, .885), loc='upper right',
               frameon=False, ncol=3, columnspacing=1.65, handlelength=3, fontsize=11)
    b.set_xticks(x, [f'{d.upper()}\n{n} 种方法' for d, n in zip(DATA, counts)])
    fig.text(.049, .057, 'A   分数为 AUROC 与平均精确率的几何平均。三种方法都用相同的 75% 训练样本选列。',
             color=MUTED, fontsize=10)
    fig.text(.049, .026, 'B   两种本地方法与全量训练样本选列的归档基线共同排名。同预算 RF 仅作对照，不重复计入排名。',
             color=MUTED, fontsize=10)
    for ext in ('png', 'pdf'):
        fig.savefig(ROOT / f'comparison.{ext}', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
