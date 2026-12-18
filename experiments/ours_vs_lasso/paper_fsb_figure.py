"""Feature recovery. One curve per Table 1 method, drawn only at complete six-fold cells."""
import csv
from hashlib import sha256
import json
import math

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from paper_fsb_widths import OUT, PAPER, RECOVERY_GROUPS, METHODS, p


# The line pattern and symbol repeat the family encoding in grayscale.
STYLES = {
    'Filter': ('#007C72', 'o', (0, (4, 2))),
    'Tree': ('#1865AD', 's', '-'),
    'Attribution': ('#71559F', '^', (0, (1, 1.5))),
    'Knockoff': ('#536170', 'x', (0, (2, 2))),
    'Sparse skip': ('#BD7200', 'D', (0, (5, 1.5, 1, 1.5))),
    'Input layer': ('#76932B', 'v', (0, (3, 1.5))),
    'Generative': ('#C32F49', 'P', (0, (1.5, 1.5))),
}


def series(folder):
    path = folder / 'cells.csv'
    manifest = json.loads((folder / 'verified.json').read_bytes())
    assert sha256(path.read_bytes()).hexdigest() == manifest['files'][path.name]
    cells = {}
    with path.open(encoding='utf8', newline='') as src:
        for row in csv.DictReader(src):
            if row['task'] == 'all':
                continue
            key = row['task'], row['method'], int(row['d'])
            assert int(row['planned']) == 6 and key not in cells
            if int(row['valid']) == 6:
                value = 100 * float(row['mean'])
                assert 0 <= value <= 100
                cells[key] = value
            else:
                cells[key] = math.nan
    assert set(cells) == {(t, m, d) for t in p.TASKS for m in METHODS for d in p.WIDTHS}
    return cells


def style(family, ours=False):
    color, marker, dash = STYLES[family]
    if ours:
        return dict(color=color, lw=1.8, marker='o', ms=4.5, mec='white', mew=.65,
                    solid_capstyle='round', zorder=9)
    return dict(color=color, lw=.85, ls=dash, marker=marker, ms=2.85, mec=color,
                mew=.68, mfc='white', zorder=3)


def draw(folder=OUT, dest=PAPER / 'assets' / 'recovery-families.pdf'):
    """Write a self-contained vector figure. Gaps stay missing, even between two valid cells."""
    values = series(folder)
    assert list(STYLES) == [g for g, _ in RECOVERY_GROUPS]
    titles = {'xor': 'XOR', 'ring': 'Ring', 'ring+xor': 'Ring + XOR',
              'ring+xor+sum': 'Ring + XOR + Sum'}
    with mpl.rc_context({'font.family':'sans-serif', 'font.sans-serif':['DejaVu Sans'],
                         'font.size':8, 'pdf.fonttype':42, 'text.color':'#182332',
                         'xtick.color':'#314356', 'ytick.color':'#314356'}):
        fig = Figure(figsize=(6.75, 2.22))
        axes = fig.subplots(1, 4, sharey=True)
        fig.subplots_adjust(left=.08, right=.98, bottom=.175, top=.705, wspace=.155)
        for ax, (task, title) in zip(axes, titles.items()):
            ax.set_title(title, fontsize=8.6, weight='bold', pad=5)
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis='y', color='#D4DBE2', lw=.5)
            ax.set_xticks(range(5), p.WIDTHS)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.set(xlim=(-.30, 4.30), ylim=(-5, 105))
            ax.tick_params(length=0, pad=2, labelsize=7.2)
            ties = {}
            for family, members in RECOVERY_GROUPS:
                for method in members:
                    y = [values[task, method, d] for d in p.WIDTHS]
                    ours = method=='chosen'
                    line = style(family, ours)
                    line['marker'] = None
                    ax.plot(range(5), y, **line)
                    for x, val in enumerate(y):
                        if math.isfinite(val):
                            ties.setdefault((x, val), {})[family, ours] = None
            # One marker per family at an exact tie. Move markers horizontally
            # only, leaving all line vertices at their true input dimensions.
            for (x, val), groups in ties.items():
                ordered = list(groups)
                center = (len(ordered)-1)/2
                step = min(.17, .50 / max(1, len(ordered)-1))
                if ('Generative', True) in groups:
                    ordered.remove(('Generative', True))
                    center = len(ordered)//2
                    ordered.insert(center, ('Generative', True))
                for i, (family, ours) in enumerate(ordered):
                    point = style(family, ours)
                    point.update(ls='none', clip_on=False, zorder=12 if ours else 10)
                    if len(groups)>3 and not ours:
                        point['ms'] = 2.0
                    ax.plot(x + (i - center)*step, val, **point)
        axes[0].set_ylabel('Recall@k (%)', labelpad=3)
        fig.text(.53, .004, 'Input dimension', ha='center', va='bottom')
        keys = [Line2D([], [], label=g, **style(g)) for g in STYLES]
        keys += [Line2D([], [], label='Flow (ours)', **style('Generative', True))]
        legend = fig.legend(handles=[keys[i] for i in (0,4,1,5,2,6,3,7)], ncol=4,
                            bbox_to_anchor=(.041, .999, .932, 0), mode='expand',
                            loc='upper left', borderaxespad=0, handlelength=2.3,
                            handletextpad=.55, frameon=False, labelspacing=.42)
        legend.get_texts()[-1].set_weight('bold')
        fig.savefig(dest, metadata={'CreationDate':None, 'Title':'Feature recovery by selector family'})


if __name__ == '__main__':
    draw()
