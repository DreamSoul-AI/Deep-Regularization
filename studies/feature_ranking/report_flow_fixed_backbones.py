"""Offline checks and paired ranking plots for the six fixed-C backbones."""
import argparse
import csv
from pathlib import Path
from statistics import mean, median

from .compare_flow_fixed_backbones import BASE, C, HISTORY, LABEL, POST, REF, cases, read, stamp
import numpy as np

CELLS = [(d, task) for d in (512, 1024) for task in ('ring', 'xor')]
NAMES = ['512 Ring', '512 XOR', '1024 Ring', '1024 XOR']
ARMS = ['A   AdaLN', 'B   + Residual', 'C   SwiGLU', 'D   RMSNorm', 'E   Time MLP', 'F   H3-style']


def check_result(raw, perm):
    points = raw['points']
    assert [p['step'] for p in points] == [0, *sorted(POST)]
    for q, p in [(raw['warm'], points[0]), (raw['final'], points[-1])]:
        scores = np.asarray(q['scores'])
        assert scores.shape == perm.shape and np.isfinite(scores).all() and min(scores) >= 0
        assert np.isfinite(q['dev']) and not q['truth_score_tie']
        order = np.argsort(-scores, kind='stable')
        ranks = np.argsort(order) + 1
        idx = np.argsort(perm)[np.array(p['ids']) - 1]
        assert list(ranks[idx]) == p['ranks'] and p['ranks'][:2] == q['truth_ranks']
        assert list(perm[order[:2]] + 1) == q['top2_features']
        assert list(scores[idx]) == p['score'] and max(scores[perm >= 2]) == p['score'][2]
    for p in points:
        assert p['ids'][:2] == [1, 2] and 2 < p['ids'][2] <= len(perm)
        assert np.allclose(np.abs(p['g']) * p['a'], p['score'], rtol=1e-6, atol=1e-10)
        assert (min(p['score'][:2]) > p['score'][2]) == (max(p['ranks'][:2]) <= 2)
        if p['step']:
            threshold = np.clip(C / (np.array(p['a']) + 1e-8), 1e-8, .5) / .03
            assert np.allclose(threshold, p['threshold'], rtol=1e-6)


def archived_auto(old, perm):
    candidates = old['candidates']
    assert len(candidates) == 3
    selected = min(range(3), key=lambda i: candidates[i]['validation_mse'])
    assert old['selected'] == selected
    fields = dict(selected=selected+1)
    for i, q in enumerate(candidates, start=1):
        scores = np.asarray(q['scores'])
        assert scores.shape == perm.shape and np.isfinite(scores).all()
        ranks = np.argsort(np.argsort(-scores, kind='stable'))[np.argsort(perm)[:2]] + 1
        assert list(ranks) == q['truth_ranks']
        for name, value in zip(('c','dev','x1','x2'), (q['c'],q['validation_mse'],*ranks)):
            fields[f'{name}_{i}'] = value
    return fields


def collect(root, previous_csv, partial):
    manifest = read(root / 'manifest.json')
    assert manifest['source'] == stamp(Path(__file__).with_name('compare_flow_fixed_backbones.py'))
    assert manifest['arms'] == LABEL and manifest['prior'] == read(REF / 'manifest.json')
    assert manifest['prior']['c'] == C
    with previous_csv.open(encoding='utf-8-sig', newline='') as f:
        known = {(r['task'], int(r['seed']), int(r['fold']), r['model']): r['sha256']
                 for r in csv.DictReader(f)}
    rows, trace, historical = [], [], []
    for dim, task in CELLS:
        for seed in (7, 8, 9):
            for key, case, _, _, identity in cases(task, seed, dim):
                fold = identity['fold']
                for arm in LABEL:
                    reused = dim == 512 and arm in BASE
                    path = (REF / f'{key}-{BASE[arm]}.json' if reused else
                            root / f'{dim}-{key}-{arm}.json')
                    if partial and not path.exists():
                        continue
                    raw = read(path)
                    assert raw['c'] == C and all(raw['identity'][k] == v for k, v in identity.items())
                    sha = stamp(path)
                    if reused:
                        assert raw['model'] == BASE[arm] and sha == known[task, seed, fold, BASE[arm]]
                    else:
                        assert raw['arm'] == arm and raw['dim'] == dim
                        if arm in BASE:
                            src = HISTORY[arm] / f'{key}-{BASE[arm]}.json'
                            old = read(src)
                            assert old['identity'] == identity
                            assert old['warmup']['scores'] == raw['warm']['scores']
                            assert old['warmup']['validation_mse'] == raw['warm']['dev']
                            historical.append(dict(task=task, seed=seed, fold=fold, arm=arm,
                                                   **archived_auto(old, case['permutation']),
                                                   fixed_c=C, fixed_dev=raw['final']['dev'],
                                                   fixed_x1=raw['final']['truth_ranks'][0],
                                                   fixed_x2=raw['final']['truth_ranks'][1],
                                                   path=src.as_posix(), sha256=stamp(src)))
                    check_result(raw, case['permutation'])
                    tags = dict(dim=dim, task=task, seed=seed, fold=fold, arm=arm)
                    points = raw['points']
                    hits = []
                    for p in points:
                        hit = int(max(p['ranks'][:2]) <= 2)
                        hits.append(hit)
                        trace.append(dict(**tags, step=p['step'], hit=hit, x1=p['ranks'][0],
                                          x2=p['ranks'][1], rival=p['ids'][2], active_z=p['active_z'],
                                          score_gap=min(p['score'][:2]) - p['score'][2]))
                    warm, final = raw['warm'], raw['final']
                    a, b = final['truth_ranks']
                    rows.append(dict(**tags, c=C, warm_x1=warm['truth_ranks'][0],
                                     warm_x2=warm['truth_ranks'][1], warm=hits[0], x1=a, x2=b,
                                     hit=hits[-1], worst_rank=max(a,b), dev=final['dev'],
                                     warm_dev=warm['dev'], any_hit=max(hits), gap=trace[-1]['score_gap'],
                                     active_z=points[-1]['active_z'], reused=int(reused),
                                     data_sha256=identity['data_sha256'], split_sha256=identity['split_sha256'],
                                     path=path.as_posix(), sha256=sha))
    return rows, trace, historical


def summarize(rows):
    summary = []
    for dim, task in CELLS:
        cell = [r for r in rows if (r['dim'], r['task']) == (dim, task)]
        ref = {(r['seed'], r['fold']): r['hit'] for r in cell if r['arm'] == 'A'}
        for arm in LABEL:
            group = [r for r in cell if r['arm'] == arm]
            assert len(group) == len(ref) == 6
            diffs = [r['hit'] - ref[r['seed'], r['fold']] for r in group]
            summary.append(dict(dim=dim, task=task, arm=arm, warm=sum(r['warm'] for r in group),
                                hit=sum(r['hit'] for r in group), gain_vs_A=diffs.count(1),
                                loss_vs_A=diffs.count(-1), dev=mean(r['dev'] for r in group),
                                recovered=sum(r['hit'] and not r['warm'] for r in group),
                                lost_after_hit=sum(r['any_hit'] - r['hit'] for r in group),
                                never_hit=sum(1 - r['any_hit'] for r in group),
                                median_worst_rank=median(r['worst_rank'] for r in group)))
    return summary

def plot(summary, trace, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    plt.rcParams['font.family'] = 'Microsoft YaHei'
    fig, axes = plt.subplots(1, 2, figsize=(11.3, 5.5), sharey=True)
    fig.subplots_adjust(left=.15, right=.98, wspace=.1, top=.76, bottom=.17)
    fig.text(.02, .925, '固定 C 下，两列真值同时进入前二的次数', fontsize=17, weight='bold', color='#142f45')
    fig.text(.02, .86, '每格 6 次配对  /  3 个数据 seed × 2 个 Fold     ·     颜色越深，命中越多',
             fontsize=11, color='#455b70')
    colors = LinearSegmentedColormap.from_list('hits', ['#f2f4f8','#a6ddd3','#006755'])
    for ax, name, title in zip(axes, ('warm','hit'), ('联合预热结束','固定 C 训练 6,000 步后')):
        data = np.array([r[name] for r in summary]).reshape(4, 6).T
        ax.imshow(data, cmap=colors, vmin=0, vmax=6, aspect='auto')
        for (i,j), n in np.ndenumerate(data):
            ax.text(j, i, f'{n}/6', ha='center', va='center', fontsize=12,
                    color='white' if n >= 5 else '#142f45', weight='bold')
        ax.set_title(title, pad=12, fontsize=13, color='#142f45')
        ax.set_xticks(range(4), NAMES)
        ax.set_yticks(range(6), ARMS)
        ax.set_xticks(np.arange(.5,4), minor=True)
        ax.set_yticks(np.arange(.5,6), minor=True)
        ax.grid(which='minor', color='white', linewidth=3)
        ax.tick_params(length=0, which='both', pad=7, labelsize=10)
        ax.spines[:].set_visible(False)
    fig.text(.02, .033, '共用相同样本划分和评分规则。预热时随机遮掉 50% 的 X 列，正式训练时关闭。', color='#455b70')
    fig.savefig(out / 'comparison.png', dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 7.6), sharey=True)
    fig.subplots_adjust(left=.105, right=.98, wspace=.09, top=.78, bottom=.145)
    fig.text(.025, .93, '1024 维主对照    /    每个 Fold 的真值排名变化',
             fontsize=17, weight='bold', color='#142f45')
    fig.text(.025, .87, '行标为组别、seed 和 Fold。深绿表示两列都进入前二，灰色表示至少漏掉一列。',
             fontsize=11, color='#455b70')
    keys = [(a,s,f) for a in 'ABC' for s in (7,8,9) for f in (0,1)]
    steps = [0, *sorted(POST)]
    ticks = [0, 512, 1504, 3008, 4512, 6000]
    for ax, task, title in zip(axes, ('ring','xor'), ('Ring','XOR')):
        cells = [r for r in trace if r['dim'] == 1024 and r['task'] == task]
        data = []
        for key in keys:
            track = [r for r in cells if (r['arm'],r['seed'],r['fold']) == key]
            assert [r['step'] for r in track] == steps
            data.append([r['hit'] for r in track])
        cmap = matplotlib.colors.ListedColormap(['#e5eaf0','#006755'])
        ax.imshow(data, cmap=cmap, vmin=0, vmax=1, aspect='auto', interpolation='nearest')
        ax.set_title(title, fontsize=14, color='#142f45', pad=10)
        ax.set_xticks([steps.index(t) for t in ticks], ['预热末', *ticks[1:]])
        ax.set_yticks(range(18), [f'{a}    {s} / {f}' for a,s,f in keys])
        ax.set_xticks(np.arange(.5,len(steps)-1), minor=True)
        ax.set_yticks(np.arange(.5,17), minor=True)
        ax.grid(which='minor', color='white', linewidth=.7)
        for line in (5.5,11.5):
            ax.axhline(line, color='white', linewidth=4)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, which='both', pad=6, labelsize=10)
    fig.text(.025, .035, '横轴按观测点等距排列，各点间训练步数不同。A 为原 AdaLN，B 加残差，C 改用 SwiGLU。',
             color='#455b70')
    fig.savefig(out / 'trajectories.png', dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--previous-csv', type=Path,
                        default=Path('docs/研究记录 Research Record/20261213-flow-fixed-c-512/paired.csv'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--check-progress', action='store_true')
    args = parser.parse_args()
    rows, trace, historical = collect(args.root, args.previous_csv, args.check_progress)
    print('Verified', len(rows), 'including reused', sum(r['reused'] for r in rows))
    if args.check_progress:
        for dim, task in CELLS:
            for arm in LABEL:
                group = [r for r in rows if (r['dim'], r['task'], r['arm']) == (dim, task, arm)]
                if group:
                    print(dim, task, arm, sum(r['warm'] for r in group), '->',
                          sum(r['hit'] for r in group), '/', len(group))
        return
    if args.out is None:
        parser.error('--out required')
    assert len(rows) == 144 and sum(r['reused'] for r in rows) == len(historical) == 24
    summary = summarize(rows)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, records in [('paired',rows), ('trace',trace), ('summary',summary),
                          ('auto1024',historical)]:
        with (args.out / f'{name}.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(records)
    plot(summary, trace, args.out)


if __name__ == '__main__':
    main()
