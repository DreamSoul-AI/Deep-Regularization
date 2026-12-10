"""Plot paired changes in Higgs test accuracy relative to using all columns."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
import numpy as np

from report_neurips23_higgs import METHODS, ROOT, verify


def main():
    fonts = {f.name for f in fontManager.ttflist}
    family = next(name for name in ('Microsoft YaHei', 'Noto Sans CJK SC', 'SimHei', 'PingFang SC')
                  if name in fonts)
    ink, muted = '#162F43', '#4D6477'
    mpl.rcParams.update({'font.family': family, 'pdf.fonttype': 42, 'font.size': 11,
                         'text.color': ink, 'axes.unicode_minus': False})
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10.5, 5.3))
    fig.subplots_adjust(left=.078, right=.972, bottom=.215, top=.733, wspace=.12)
    fig.text(.044, .903, 'Higgs 98k   /   选出 28 列后，测试准确率变化了多少？',
             weight='bold', fontsize=17)
    fig.text(.044, .838, '与保留全部列的同种子 MLP 相比，单位为百分点', color=muted)
    reference = {}
    for ax, noise, title in zip(axes, ['random_feats', 'secondorder_feats'],
                                ['独立高斯噪声', '二阶乘积特征']):
        values = np.array([[verify(ROOT / 'evidence' / f'{noise}-{p}-{m}.json', reference)[0][:, 0]
                            for m in METHODS] for p in (50, 75)])
        delta = values[:, :2] - values[:, 2:3]
        ax.set_title(title, fontsize=12.5, weight='bold', pad=11)
        ax.axhline(0, color='#7890A0', lw=1.25, zorder=1)
        ax.grid(axis='y', color='#DFE7EC', lw=.8)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, labelcolor=muted)
        ax.set_xticks([0, 1], ['50%   /   56 列', '75%   /   112 列'])
        ax.set_xlim(-.36, 1.36)
        for i, (color, marker, label) in enumerate([('#007769', 'o', '我们的方法'),
                                                   ('#B34D1C', 's', '单变量 F 检验')]):
            xs = np.array([0, 1])
            means = delta[:, i].mean(axis=1)
            low, high = delta[:, i].min(axis=1), delta[:, i].max(axis=1)
            ax.errorbar(xs, means, yerr=[means - low, high - means], capsize=4, ms=5.6, lw=2,
                        elinewidth=1.15, ls=['-', '--'][i], marker=marker, color=color,
                        mec='white', mew=.65, label=label, zorder=4-i)
            for x, val in zip(xs, means):
                dx = -24 if x == 0 else 24
                dy = 6 if val > delta[x, 1-i].mean() else -6
                ax.annotate(f'{val:+.2f}', (x, val), xytext=(dx, dy), textcoords='offset points',
                            ha='center', va='center', weight='bold', fontsize=10, color=color,
                            bbox=dict(fc='white', ec='none', pad=.5))
    low, high = axes[0].get_ylim()
    axes[0].set_ylim(min(-.65, low - .34), high + .37)
    axes[0].yaxis.set_major_locator(mpl.ticker.MultipleLocator(1))
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper right', bbox_to_anchor=(.978, .89),
               frameon=False, ncol=2, columnspacing=1.45, handlelength=2.8)
    fig.text(.044, .094, '横轴为新增列占比与总输入列数。点为 3 个下游种子的平均差，竖线为最小到最大差值。',
             color=muted, fontsize=10)
    fig.text(.044, .039, '每个设置只训练一次选择器，所有方法共用同一数据划分。二阶乘积特征可能含有预测信息。',
             color=muted, fontsize=10)
    for ext in ('png', 'pdf'):
        fig.savefig(ROOT / f'accuracy-change.{ext}', dpi=165)
    plt.close(fig)


if __name__ == '__main__':
    main()
