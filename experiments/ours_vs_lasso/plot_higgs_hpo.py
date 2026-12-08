"""Render verified Higgs results with separate full-pipeline and fixed-ranking contrasts."""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[2] / 'docs/ours-vs-lasso/neurips23-higgs'


def plot(rows):
    assert len(rows) == 6
    fonts = {f.name for f in fontManager.ttflist}
    family = next(f for f in ('Microsoft YaHei', 'Noto Sans CJK SC', 'SimHei', 'PingFang SC') if f in fonts)
    ink, note, teal, blue, orange = '#122F43', '#476279', '#007568', '#3D6695', '#B05428'
    mpl.rcParams.update({'font.family': family, 'pdf.fonttype': 42})
    fig = plt.figure(figsize=(13.2, 6.45), facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 100), ylim=(100, 0))
    ax.axis('off')

    def label(x, y, s, size=10.3, color=ink, align='center', bold=False):
        ax.text(x, y, s, ha=align, va='center', color=color, fontsize=size,
                weight='bold' if bold else 'normal')

    def mark(x, y, color, shape):
        ax.plot(x, y, marker=shape, color=color, markersize=7.6 if shape == '|' else 5.9,
                mew=1.9 if shape == '|' else 1.1, zorder=4)

    def xpos(v):
        assert .77 < v < .83
        return 17.4 + 500*(v-.775)

    label(3.3, 6.6, 'Higgs 98k   /   等预算调参后的特征选择表现', 18.5, ink, 'left', True)
    label(3.3, 13.6, '原始 28 列扩展为 56 或 112 列。每种设置分别搜索 100 次，用验证集选定配置，再用 10 个种子复评。', 10.9, note, 'left')
    label(3.3, 21.4, 'A    完整管线的测试 AUROC', 12.8, ink, 'left', True)
    label(70.9, 21.4, 'B    固定选列种子后的 AUROC 变化', 12.3, ink, 'left', True)
    for x, color, m, s in [(4.1, blue, 's', '全列 MLP'), (14.5, teal, 'o', 'Flow 选列 + MLP'),
                           (30.1, orange, '|', 'NeurIPS 最佳 MLP')]:
        mark(x, 27.4, color, m)
        label(x+1.1, 27.4, s, 9.3, note, 'left')
    label(70.9, 27.4, '相对原正则和默认 MLP 的差值', 9.4, note, 'left')
    for j in range(3):
        ax.add_patch(Rectangle((3.1, 38.4+14.6*j), 93.8, 13.6, fc=('#F2F6F9', '#EDF6F5', '#F2F6F9')[j], ec='none'))
    ax.plot([69, 69], [19.1, 81], lw=1, color='#CAD6DF')
    label(3.8, 34.6, '新增特征占比', 10.1, ink, 'left', True)
    for t in (.78, .79, .80, .81, .82):
        x = xpos(t)
        ax.plot([x, x], [38.4, 81.2], lw=.65, color='#CEDAE3')
        label(x, 34.6, f'{t:.2f}', 9.3, note)
    for x, head in [(46.4, '全列'), (55.1, '选 28 列'), (64, '选列增益'),
                    (74.1, '只换 MLP'), (83.4, '只换正则'), (92.5, '两者都换')]:
        label(x, 34.6, head, 10, ink, bold=True)
    for i, r in enumerate(rows):
        y = 41.9 + 14.6*(i//2) + 6.6*(i%2)
        a, f = r['all']['auc'], r['flow']['auc']
        label(3.8, y, r['label'], 10.4, ink, 'left')
        ax.plot([xpos(a), xpos(f)], [y, y], lw=1.9, color='#9FB9C7', zorder=2)
        mark(xpos(a), y, blue, 's')
        mark(xpos(f), y, teal, 'o')
        mark(xpos(r['paper_best']), y, orange, '|')
        label(46.4, y, f'{a:.4f}', 10.5, blue)
        label(55.1, y, f'{f:.4f}', 10.5, teal, bold=True)
        c = r['cross']
        both = c['chosen_chosen']['auc'] - c['base_default']['auc']
        for x, value in [(64, f-a), (74.1, r['mlp_gain_base']), (83.4, r['penalty_gain_default']), (92.5, both)]:
            label(x, y, f'{value:+.4f}', 10.3, (teal if value > 0 else orange) if x == 64 else ink, bold=x == 64)
    label(3.4, 86.9, 'A   全列与选列管线分别调参。每个种子都重新拟合选择器和下游网络。橙色短线为 NeurIPS 2023 表 1–3 中同条件的最佳 MLP 报告值。', 9.7, note, 'left')
    label(3.4, 92.5, 'B   固定选择器种子 1，交叉组合两种正则强度与两套 MLP 参数，只改变下游初始化。两处调整可能相互影响，单项增益不一定相加。', 9.7, note, 'left')
    for ext in ('png', 'pdf'):
        fig.savefig(ROOT / f'tuned-comparison.{ext}', dpi=145)
    plt.close(fig)


if __name__ == '__main__':
    plot(json.loads((ROOT / 'tuned/summary.json').read_text(encoding='utf-8'))['results'])
