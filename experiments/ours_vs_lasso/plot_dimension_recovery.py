"""Plot verified paired dropout results against neural feature-selection baselines."""
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
if __package__:
    from .neural_baselines import REFERENCE_METHODS, SYNTHETIC_TASKS as TASKS, local_flex_points
else:
    from neural_baselines import REFERENCE_METHODS, SYNTHETIC_TASKS as TASKS, local_flex_points

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / 'docs/ours-vs-lasso/current-dropout'
HIST = ROOT / 'docs/记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/fefedf0d9c39bbd7f591.json'
REV = '555ba11e8872bd6618cd721bd3b08f7128db9e6b'
DIMS = [128, 256, 512, 1024, 2048]
STYLES = {
    'on': ('Ours + dropout', '#007560', 'o', '-'),
    'off': ('Ours without dropout', '#ae3254', 'x', '--'),
    'lassonet': ('LassoNet', '#676b72', 's', '--'),
    'flex': ('LassoFlexNet (local)', '#80868b', 'd', ':'),
}


def benchmark_points():
    archived = json.loads(HIST.read_bytes())['plot_rows']
    groups = {}
    for row in archived:
        if row.get('family') in ('attribution', 'embedded_or_filter') and row['origin'] == 'historical_unpaired':
            groups.setdefault(row['source_file'], []).append(row)
    assert len(groups) == 84
    values = {}
    for source, rows in groups.items():
        raw = subprocess.check_output(['git', 'show', REV + ':' + source], cwd=ROOT).decode()
        lines = [line for line in raw.splitlines() if line.strip()]
        header = lines[0].split('\t')
        records = {fields[0]: fields for fields in (line.split() for line in lines[1:])}
        for row in rows:
            task, method, dim = row['task'].replace('_', '+'), row['method'], row['p']
            row_id, column = row['source_row'], row['source_column']
            assert source == f'Feature-Selection-Benchmark/results/{method}-{task}-1000.txt'
            assert row_id == f'{task}_{dim}_1000' and column.endswith('_bestK')
            value = float(records[row_id][header.index(column)])
            assert abs(value - row['recall']) < 1e-12 and 0 <= value <= 1
            key = (task, method, dim)
            assert key not in values
            values[key] = value
    methods = {m for _, m, _ in values}
    assert len(methods) == 21 and {'rf','lassonet','treeshap'} <= methods
    assert set(values) == {(t, m, d) for t in TASKS for m in methods for d in DIMS}
    return values


def ours_points(folder, dimensions):
    summary = json.loads((folder / 'summary.json').read_bytes())
    assert json.loads((folder / 'verification.json').read_bytes())['status'] == 'passed'
    rows = [json.loads(line) for line in (folder / 'results.jsonl').read_bytes().splitlines()]
    values = {}
    for dim in dimensions:
        for task, (_, k) in TASKS.items():
            target, = [r for r in summary['table'] if (r['dimension'], r['task']) == (dim, task)]
            rows_here = [r for r in rows if (r['dimension'], r['task']) == (dim, task)]
            assert len(rows_here) == 12 and k == target['k']
            index = {(r['arm'], r['fold']): r for r in rows_here}
            for arm in ('on', 'off'):
                hits = []
                for fold in range(6):
                    row = index[arm, fold]
                    control = index['off', fold]
                    assert row['case_sha256'] == control['case_sha256']
                    support = row['metrics']['support']
                    assert support['truth'] == control['metrics']['support']['truth'] and support['k'] == k
                    count = len(set(support['selected']).intersection(support['truth']))
                    assert count == support['hits']
                    hits.append(count)
                value = sum(hits) / (6 * k)
                assert hits == target['fold_hits'][arm] and abs(value - target['recall'][arm]) < 1e-12
                values[task, arm, dim] = value
    return values


def draw(values, path):
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.75), sharex=True, sharey=True)
    fig.subplots_adjust(left=.083, right=.975, top=.81, bottom=.15, hspace=.45, wspace=.16)
    fig.text(.083, .946, 'Feature recovery across input dimensions', size=20, weight='bold', color='#192f3a')
    fig.text(.083, .902, '1,000 samples per task   /   Six-fold mean recall at the true feature count',
             size=11, color='#405564')
    background = sorted({m for _, m, _ in values} - STYLES.keys())
    handles = {}
    for (task, (title, k)), ax in zip(TASKS.items(), axes.flat):
        for method in background:
            line, = ax.plot(DIMS, [100 * values[task, method, d] for d in DIMS],
                            color='#89939e' if method in REFERENCE_METHODS else '#b0b9c3',
                            ls='--' if method in REFERENCE_METHODS else '-', lw=1.05,
                            alpha=.72, marker='.', ms=3, zorder=1)
            handles['reference' if method in REFERENCE_METHODS else 'others'] = line
        for method, (_, color, marker, style) in reversed(STYLES.items()):
            ds = [d for d in DIMS if (task, method, d) in values]
            ours = method in ('on', 'off')
            line, = ax.plot(ds, [100 * values[task, method, d] for d in ds],
                            color=color, ls=style, marker=marker, ms=9 if ours else 5,
                            lw=2.5 if ours else 1.55, markeredgewidth=1.9 if ours else .9,
                            markerfacecolor='none' if ours else color,
                            zorder=4 if ours else 2)
            handles[method] = line
        ax.set_xscale('log', base=2)
        ax.set(xticks=DIMS, xticklabels=DIMS, xlim=(110, 2420), ylim=(-6, 106), yticks=[0, 25, 50, 75, 100])
        ax.tick_params(length=0, pad=5, labelbottom=True)
        ax.grid(axis='y', color='#e8ecee')
        ax.set_axisbelow(True)
        ax.spines[['top', 'left', 'right']].set_visible(False)
        ax.spines['bottom'].set_color('#aebbc3')
        ax.set_title(f'{title}   ·   Top {k}', loc='left', size=12, weight='bold', color='#233842')
    for ax in axes[:, 0]:
        ax.set_ylabel('Recovery (%)')
    fig.text(.53, .076, 'Input dimensions', ha='center', fontsize=10)
    keys = [*STYLES, 'others', 'reference']
    labels = [style[0] for style in STYLES.values()] + ['15 other neural methods', '5 non-NN references']
    fig.legend([handles[key] for key in keys], labels, loc='center', bbox_to_anchor=(.53, .855),
               ncol=6, frameon=False, fontsize=8, columnspacing=1.0)
    fig.text(.083, .035, 'Ours measured at 128, 512, 1024 and 2048. External baselines are historical, unpaired runs.',
             size=9, color='#405564')
    fig.savefig(path, dpi=170, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    dest = DOC / 'dimension-benchmark'
    values = benchmark_points()
    values.update(ours_points(DOC, (128, 512)))
    values.update(ours_points(DOC / 'highdim', (1024, 2048)))
    assert len(values) == 452
    draw({**values, **local_flex_points(ROOT)}, dest / 'dimension-recovery.png')
    data = [dict(task=t, method=m, dimension=d, recall=v) for (t, m, d), v in sorted(values.items())]
    (dest / 'points.json').write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
