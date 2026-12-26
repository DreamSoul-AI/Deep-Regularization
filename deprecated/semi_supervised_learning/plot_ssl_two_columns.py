"""Render the post-training exposure audit, without re-fitting or selecting a model."""
import argparse
from pathlib import Path

from . import ssl_two_columns as study
from .report_ssl_two_columns import boundary_diagnostic, load, require

import numpy as np


def draw(run, report, font, source=study.ORIGINAL):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt, colors, font_manager
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, Patch

    font_manager.fontManager.addfont(font)
    plt.rcParams['font.family'] = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams['axes.unicode_minus'] = False
    target = report / 'boundary.png'
    if target.exists():
        raise FileExistsError(target)
    diag = load(report / 'boundary.json')
    require(diag == boundary_diagnostic(run, source), 'Boundary data changed')
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 6.7))
    fig.subplots_adjust(left=.05, right=.95, top=.75, bottom=.15, wspace=.2)
    fig.text(.5, .94, '普通分类容易错在哪里，FixMatch 又补了哪些点？',
             ha='center', fontsize=18, color='#172F46')
    inputs = study.all_inputs(source)
    for ax, task, label in zip(axes, study.TASKS, ['Ring', 'XOR']):
        mistakes, hits = [], np.zeros((64, 64))
        for case, x, y, split in inputs:
            if case['task'] != task:
                continue
            with np.load(run / (case['name'] + '.npz'), allow_pickle=False) as d:
                test = split['test']
                mistakes.append(x[test][d['logits'][0].argmax(1) != y[test]])
                samples = d['pool'][d['gen_draws'][d['gen_accepted']]]
                hits += np.histogram2d(*samples.T, bins=64, range=[[-1, 1], [-1, 1]])[0]
        errors = np.concatenate(mistakes)
        detail = diag[task]
        require(len(errors) == detail['error']['n'] and hits.sum() == detail['accepted']['n'], task)
        cmap = colors.LinearSegmentedColormap.from_list('density', ['#e2f4f5', '#7dcac8', '#137975'])
        ax.imshow(np.ma.masked_equal(hits.T, 0), origin='lower', extent=(-1,1,-1,1),
                  norm=colors.LogNorm(vmin=1, vmax=max(hits.max(),2)), cmap=cmap, interpolation='nearest')
        style = dict(color='#21394e', linestyle='--', linewidth=1.1)
        if task == 'ring':
            for r in (.4698, .9302):
                ax.add_patch(Circle((0,0), r, fill=False, **style))
        else:
            ax.axvline(0, **style)
            ax.axhline(0, **style)
        ax.scatter(*errors.T, s=12, c='#de4326', edgecolors='white', linewidths=.3, zorder=3)
        ax.set(xlim=(-1,1), ylim=(-1,1), xticks=[-1,0,1], yticks=[-1,0,1], xlabel='X1', ylabel='X2')
        ax.tick_params(length=0, pad=4, colors='#435768')
        for edge in ax.spines.values():
            edge.set_color('#baccd5')
        ax.set_title(f"{label}     错 {len(errors)} / 3,000    接受 {int(hits.sum()):,} 次", fontsize=12, pad=10)
    fig.legend(handles=[Line2D([], [], marker='o', lw=0, color='#de4326', label='全标签普通分类的测试错误'),
                        Patch(color='#46a4a1', label='被接受的合成样本'),
                        Line2D([], [], **style, label='真实分类边界')],
               loc='upper center', bbox_to_anchor=(.5,.904), ncol=3, frameon=False, fontsize=11)
    fig.text(.5,.027,'每图汇总 3 个 seed、18 个 Fold。颜色越深，重复接受次数越多。色阶在各任务内单独计算。',
             ha='center', fontsize=10, color='#435768')
    fig.savefig(target, dpi=140, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ('run','report','font'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--source', type=Path, default=study.ORIGINAL)
    draw(**vars(parser.parse_args()))
