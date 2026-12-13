"""Check and compare the fixed-C residual study against previously audited A/B runs."""
import argparse
import csv
from pathlib import Path
from statistics import mean

from . import compare_flow_layerscale as run
from .report_flow_fixed_backbones import check_result, CELLS, NAMES
import numpy as np

PREVIOUS = Path('docs/研究记录 Research Record/20261213-flow-fixed-backbones/paired.csv')
ARMS = 'ABGHI'
BASELINE = {'A': 'A', 'B': 'A', 'G': 'B', 'H': 'B', 'I': 'H'}
LABELS = ['A   AdaLN', 'B   单层残差', 'G   单层 + LayerScale', 'H   双层 FFN 残差', 'I    FFN + LayerScale']


def collect(root, partial=False):
    run.check_prior()
    manifest = run.base.read(root / 'manifest.json')
    assert manifest['source'] == run.base.stamp(Path(run.__file__))
    assert manifest['prior'] == run.base.stamp(run.PRIOR / 'manifest.json')
    assert manifest['c'] == run.base.C and manifest['init'] == run.INIT
    with PREVIOUS.open(encoding='utf-8-sig') as f:
        previous = {(int(r['dim']), r['task'], int(r['seed']), int(r['fold']), r['arm']): r
                    for r in csv.DictReader(f) if r['arm'] in 'AB'}
    assert len(previous) == 48
    rows, scales = [], []
    for dim, task in CELLS:
        for seed in (7, 8, 9):
            for key, case, _, _, identity in run.base.cases(task, seed, dim):
                fold = identity['fold']
                for arm in ARMS:
                    path = root / f'{dim}-{key}-{arm}.json'
                    if arm in 'AB':
                        ref = previous[dim, task, seed, fold, arm]
                        path = Path(ref['path'])
                        assert run.base.stamp(path) == ref['sha256']
                    elif partial and not path.exists():
                        continue
                    r = run.base.read(path)
                    assert r['c'] == run.base.C and all(r['identity'][k] == v for k,v in identity.items())
                    if arm == 'A' and dim == 512:
                        assert r['model'] == 'joint'
                    else:
                        assert r['arm'] == arm and r['dim'] == dim
                    check_result(r, case['permutation'])
                    tags = dict(dim=dim, task=task, seed=seed, fold=fold, arm=arm)
                    if arm in 'GI':
                        values = np.asarray(r['final_scales'])
                        assert values.shape == (3, 128) and np.isfinite(values).all()
                        for i, s in enumerate(values, start=1):
                            assert s.std() > 0
                            scales.append(dict(**tags, block=i, lo=s.min(), hi=s.max(), avg=s.mean(),
                                               std=s.std(), negative=int(sum(s < 0)),
                                               mean_abs_change=np.abs(s - run.INIT).mean()))
                    elif arm == 'H':
                        assert r['final_scales'] == []
                    points = r['points']
                    hits = [int(max(p['ranks'][:2]) <= 2) for p in points]
                    start = next((p['step'] for i,p in enumerate(points) if all(hits[i:])), None)
                    rows.append(dict(**tags, c=r['c'], warm_x1=r['warm']['truth_ranks'][0],
                                     warm_x2=r['warm']['truth_ranks'][1], warm=hits[0],
                                     x1=r['final']['truth_ranks'][0], x2=r['final']['truth_ranks'][1],
                                     hit=hits[-1], any_hit=max(hits), sustained_from=start,
                                     dev=r['final']['dev'], active_z=points[-1]['active_z'],
                                     data_sha256=identity['data_sha256'], split_sha256=identity['split_sha256'],
                                     path=path.as_posix(), sha256=run.base.stamp(path)))
    return rows, scales


def group(rows, dim, task, arm):
    return [r for r in rows if (r['dim'], r['task'], r['arm']) == (dim, task, arm)]


def summarize(rows):
    result = []
    for dim, task in CELLS:
        for arm in ARMS:
            current = group(rows, dim, task, arm)
            ref = group(rows, dim, task, BASELINE[arm])
            assert len(current) == len(ref) == 6
            assert all((r['seed'], r['fold']) == (b['seed'], b['fold']) for r,b in zip(current, ref))
            diffs = [r['hit'] - b['hit'] for r,b in zip(current, ref)]
            hits = sum(r['hit'] for r in current)
            result.append(dict(dim=dim, task=task, arm=arm, warm=sum(r['warm'] for r in current),
                               hit=hits, ref=BASELINE[arm], gained=diffs.count(1), lost=diffs.count(-1),
                               never=sum(1 - r['any_hit'] for r in current),
                               dropped=sum(r['any_hit'] - r['hit'] for r in current),
                               sustained_from=max(r['sustained_from'] for r in current) if hits==6 else None,
                               dev=mean(r['dev'] for r in current)))
    return result


def plot(rows, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    plt.rcParams['font.family'] = 'Microsoft YaHei'
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 6.85), sharey=True)
    fig.subplots_adjust(left=.19, right=.96, top=.78, bottom=.16, hspace=.6, wspace=.22)
    fig.text(.025, .92, '双层 FFN 和逐通道缩放能否找回两列真值？', fontsize=17, weight='bold', color='#152e42')
    fig.text(.025, .855, '每列固定一个 seed 和 Fold。数字为两列中较差的名次，绿色的 2 表示同时命中。',
             fontsize=11, color='#425d71')
    for ax, (dim,task), name in zip(axes.flat, CELLS, NAMES):
        data = np.array([[max(r['x1'], r['x2']) for r in group(rows,dim,task,arm)] for arm in ARMS])
        ax.imshow(data == 2, cmap=ListedColormap(['#fae2d1','#086d60']), vmin=0, vmax=1, aspect='auto')
        for (i,j), rank in np.ndenumerate(data):
            ax.text(j, i, str(rank), ha='center', va='center', fontsize=11,
                    weight='bold', color='white' if rank==2 else '#813310')
        for i, count in enumerate((data==2).sum(axis=1)):
            ax.text(5.7, i, f'{count}/6', ha='left', va='center', color='#173f51', weight='bold')
        ax.set_title(name, loc='left', pad=9, weight='bold', color='#152e42')
        ax.set_xticks(range(6), [f'{seed} / {fold}' for seed in (7,8,9) for fold in (0,1)])
        ax.set_yticks(range(5), LABELS)
        ax.set_xticks(np.arange(.5,5), minor=True)
        ax.set_yticks(np.arange(.5,4), minor=True)
        ax.grid(which='minor', color='white', linewidth=1.8)
        ax.tick_params(which='both', length=0, pad=6)
        ax.spines[:].set_visible(False)
    fig.text(.025, .035, '固定正则系数 C = 0.02193535。B 与 G、H 与 I 分别只改变是否使用 LayerScale。',
             color='#425d71')
    fig.savefig(out / 'comparison.png', dpi=155)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.9), sharey=True)
    fig.subplots_adjust(left=.10, right=.97, top=.76, bottom=.22, wspace=.1)
    fig.text(.025, .91, '1024 维    /    训练后的逐通道残差缩放', fontsize=16, weight='bold', color='#152e42')
    for ax, task in zip(axes, ('ring', 'xor')):
        ax.axvline(0, color='#a9b7c2', lw=1)
        ax.axvline(run.INIT, color='#d06428', lw=1.5, ls='--')
        for k, (arm, color) in enumerate([('G','#086d60'), ('I','#4267a8')]):
            values = np.array([run.base.read(Path(r['path']))['final_scales']
                               for r in group(rows,1024,task,arm)])
            for i in range(3):
                y = 5 - 3*k - i
                q = np.percentile(values[:,i,:], [5,25,50,75,95])
                ax.plot(q[[0,4]], [y,y], lw=1.8, color=color)
                ax.plot(q[[1,3]], [y,y], lw=9, color=color, solid_capstyle='butt')
                ax.scatter(q[2], y, color='white', s=16, zorder=3)
        ax.set_yticks(range(5,-1,-1), [f'{a}    第 {i} 层' for a in 'GI' for i in (1,2,3)])
        ax.set_xlim(-.16,.49)
        ax.set_ylim(-.55,5.55)
        ax.set_title(task.upper() if task=='xor' else 'Ring', loc='left', fontsize=13)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
    fig.text(.025, .072, '橙线为初始值 0.1。细线显示第 5 至第 95 百分位，粗线显示中间 50%，白点为中位数。', color='#425d71')
    fig.text(.025, .019, '每行汇总 6 次训练各 128 个通道。G 为单层残差，I 为双层 FFN 残差。', color='#425d71')
    fig.savefig(out / 'scales.png', dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--check-progress', action='store_true')
    args = parser.parse_args()
    rows, scales = collect(args.root, args.check_progress)
    print('Verified', len(rows), 'runs including 48 reused controls')
    if args.check_progress:
        return
    if not args.out:
        parser.error('--out required')
    assert len(rows) == 120 and len(scales) == 144
    summary = summarize(rows)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, records in [('paired', rows), ('summary', summary), ('scales', scales)]:
        with (args.out / f'{name}.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(records)
    plot(rows, args.out)


if __name__ == '__main__':
    main()
