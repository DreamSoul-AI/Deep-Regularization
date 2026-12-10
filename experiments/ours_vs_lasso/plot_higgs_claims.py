"""Plot the two readings of the same four ICML scores, using verified Higgs predictions."""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[2] / 'docs/ours-vs-lasso/neurips23-higgs'


def plot(rows):
    assert len(rows) == 6 and [r['printed'] for r in rows[2:4]] == [r['printed'] for r in rows[4:]]
    fonts = {f.name for f in fontManager.ttflist}
    family = next(f for f in ('Microsoft YaHei', 'Noto Sans CJK SC', 'SimHei', 'PingFang SC') if f in fonts)
    ink, note, teal, rust = '#172F44', '#4B6374', '#00766A', '#AE4724'
    mpl.rcParams.update({'font.family': family, 'pdf.fonttype': 42})
    fig = plt.figure(figsize=(12, 6.4), facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 100), ylim=(100, 0))
    ax.axis('off')

    def label(x, y, s, size=10.5, color=ink, anchor='center', bold=False):
        ax.text(x, y, s, ha=anchor, va='center', color=color, fontsize=size,
                weight='bold' if bold else 'normal')

    def axis_x(value):
        return 60 + 1240 * value

    label(3.6, 6.6, 'Higgs 98k   /   我们与 LassoFlexNet 论文值的差距', 18, ink, 'left', True)
    label(3.6, 13.5, 'Flow + gate + ADMM 选 28 列后训练 MLP，比较对象为论文端到端模型。差值均为我们减去论文值。', 11, note, 'left')
    for i, y in enumerate((36, 54, 72)):
        ax.add_patch(Rectangle((3.1, y-8.4), 93.8, 16.8, fc=('#F1F5F8', '#EDF6F5', '#F1F5F8')[i], ec='none'))
    for x, s in [(10.4, '新增特征'), (21.4, '论文值'), (31.5, '我们 AUROC'),
                 (54, 'AUROC 差值'), (74, '差值'), (83.7, '准确率'), (92.6, '差值¹')]:
        label(x, 20.5, s, 10.8, ink, bold=True)
    for x, s in [(10.4, '占总输入比例'), (21.4, '原表'), (31.5, '10 次均值'),
                 (74, 'AUROC'), (83.7, '我们'), (92.6, '百分点')]:
        label(x, 25.3, s, 8.7, note)
    for tick in (-.015, -.010, -.005, 0, .005):
        x = axis_x(tick)
        ax.plot([x, x], [27.6, 80.4], lw=1.2 if tick == 0 else .7,
                color='#6A8394' if tick == 0 else '#CEDBE1')
        label(x, 25.3, '0' if tick == 0 else f'{tick:+.3f}', 8.1, note)
    for i, r in enumerate(rows):
        y = 32 + 18 * (i // 2) + 8 * (i % 2)
        delta, sd = r['delta_if_auc'], r['flow']['auroc_sd']
        c = teal if delta >= 0 else rust
        assert 37 < axis_x(delta-sd) < axis_x(delta+sd) < 69
        ax.errorbar(axis_x(delta), y, xerr=1240*sd, fmt='o', color=c, ecolor=c,
                    elinewidth=1.65, capsize=3.4, markersize=6.5)
        label(4.2, y, r['label'], 10.7, ink, 'left')
        label(21.4, y, f"{r['printed']:.3f}", 11)
        label(31.5, y, f"{r['flow']['auroc']:.4f}", 11, ink, bold=True)
        label(74, y, f'{delta:+.4f}', 11, c, bold=True)
        label(83.7, y, f"{r['flow']['accuracy_pct']:.2f}%", 10.7)
        label(92.6, y, f"{r['delta_if_accuracy_pp']:+.2f}", 10.7)
    label(3.6, 85.5, '表 7 对应独立高斯。表 8 只有两个数，加噪副本和二阶乘积是对这两个数的两种解释。', 10.3, ink, 'left', True)
    label(3.6, 90.7, '圆点按 AUROC 解释论文值，横线表示本地 10 个 MLP 种子的均值 ± 1 个样本标准差。零线右侧表示本地均值更高。', 9.6, note, 'left')
    label(3.6, 95.6, '¹ 若按表注将论文值解释为准确率，则看最右一列。各组固定一次选列，未复现论文的 100 次超参数搜索。', 9.6, note, 'left')
    for ext in ('png', 'pdf'):
        fig.savefig(ROOT / f'claim-gaps.{ext}', dpi=155)
    plt.close(fig)


if __name__ == '__main__':
    data = json.loads((ROOT / 'claims/summary.json').read_text(encoding='utf-8'))
    plot(data['results'])
