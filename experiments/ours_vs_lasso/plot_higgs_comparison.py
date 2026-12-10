"""Render the verified paper and local Higgs numbers on one page."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.patches import Rectangle

from compare_higgs import LABELS, ROOT, collect


def plot(n, l, rows):
    fonts = {f.name for f in fontManager.ttflist}
    family = next(name for name in ('Microsoft YaHei', 'Noto Sans CJK SC', 'SimHei', 'PingFang SC')
                  if name in fonts)
    ink, teal, note = '#142E41', '#006E61', '#486175'
    mpl.rcParams.update({'font.family': family, 'pdf.fonttype': 42, 'text.color': ink})
    fig = plt.figure(figsize=(10.9, 9.7), facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(100, 0)
    ax.axis('off')
    positions = [45.5, 59.8, 74.1, 88.4]

    def label(x, y, txt, size=11, bold=False, color=ink, align='left'):
        ax.text(x, y, txt, fontsize=size, color=color, ha=align, va='center',
                weight='bold' if bold else 'normal')

    def band(y, h, fill):
        ax.add_patch(Rectangle((3.5, y-h/2), 93, h, color=fill, lw=0))

    label(4.5, 4.5, 'Higgs 98k   /   论文与本地复现', 19, True)
    label(4.5, 9.1, '新增 28 或 84 列，扩展后共 56 或 112 列。下游 MLP 在同一批 19,610 个测试样本上评估。', 10.4, color=note)
    band(14.5, 4.7, ink)
    label(5, 14.5, '方法', 11, True, 'white')
    for x, t in zip(positions, ['随机 50%', '随机 75%', '二阶 50%', '二阶 75%']):
        label(x, 14.5, t, 11, True, 'white', 'center')
    paper = [(k.replace('No FS + MLP', '全列 MLP').replace(' + ', ' → '), n[k][:2] + n[k][4:])
             for k in ('No FS + MLP', 'LassoNet + MLP', 'Deep Lasso + MLP')]
    paper.append(('LassoFlexNet 端到端', l['LassoFlexNet']))
    y = 19.25
    for s, heading in enumerate(['A    论文报告值    ·    前三行来自 NeurIPS 2023，末行来自 ICML 2026',
                                 'B    本地测试准确率', 'C    本地测试 AUROC']):
        band(y, 3.85, '#EAF0F5')
        label(5, y, heading, 10.6, True)
        y += 3.78
        if s == 0:
            body = paper
        else:
            body = [(LABELS[k], [case[k][:, s-1].mean() for case in rows])
                    for k in ('flow', 'mlp', 'univariate', 'all', 'native')]
        for idx, (name, vals) in enumerate(body):
            ours = s > 0 and idx == 0
            if ours:
                band(y, 3.45, '#E6F6F0')
            color = teal if ours else ink
            label(5, y, name, 10.8, ours, color)
            for j, (x, v) in enumerate(zip(positions, vals)):
                val = [f'{v:.3f}', f'{v:.2f}%', f'{v:.4f}'][s]
                ambiguous = s == 0 and idx == 3 and j >= 2
                label(x, y, val + (' *' if ambiguous else ''), 11, ours,
                      '#A04C18' if ambiguous else color, 'center')
            ax.hlines(y + 1.72, 3.5, 96.5, color='#DAE4EB', lw=.6)
            y += 3.47
        y += .72
    label(4.5, 86.8, '论文表注将分类指标写为准确率，NeurIPS 二分类代码返回 AUROC。论文行单独列出，不参与本地排名。', 10, color=note)
    label(4.5, 90.6, '本地选列方法均取前 28 列，MLP 数值为 3 个下游种子的平均值。端到端模型每组拟合 1 次，自行决定非零列数。', 10, color=note)
    label(4.5, 94.4, '*  ICML 表 8 对新增特征的描述有歧义，两个数值按原表保留，无法确认是否与本地二阶乘积同条件。', 10, color='#A04C18')
    label(4.5, 98, '来源    Cherepanova et al. (2023)  表 1、3     /     Lui et al. (2026)  表 7、8     /     本地固定配置试跑', 9.4, color=note)
    for ext in ('png', 'pdf'):
        fig.savefig(ROOT / f'higgs-comparison.{ext}', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    _, n, l, rows, _ = collect()
    plot(n, l, rows)
