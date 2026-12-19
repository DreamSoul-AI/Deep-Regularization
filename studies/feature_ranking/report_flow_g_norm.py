"""Verify fixed-C ranking pairs and plot the single-layer G ablations."""
import argparse
import csv
from pathlib import Path
from statistics import mean

from . import compare_flow_g_norm as run
from . import compare_flow_g_time_only as direct
from .report_flow_fixed_backbones import check_result, CELLS, NAMES
from .report_flow_layerscale import group, PREVIOUS
import numpy as np

RECORDS = PREVIOUS.parent.parent / '20261213-flow-swiglu-layerscale/paired.csv'
LABELS = {'G': 'AdaLN', 'N': 'AdaRMSNorm', 'O': 'AdaLN + 时间门',
          'P': 'AdaRMSNorm + 时间门', 'Q': 'P 去掉 LayerScale', 'J': 'AdaLN + SwiGLU'}
CONTRASTS = [('G','N'), ('G','O'), ('G','P'), ('G','J'), ('O','P'), ('N','P'), ('P','Q'), ('G','Q')]


def collect(root, direct_root, partial=False, adaln_root=None):
    run.check_prior()
    m = run.base.read(root / 'manifest.json')
    assert m['source'] == run.base.stamp(Path(run.__file__))
    assert m['prior'] == run.base.stamp(run.PRIOR / 'manifest.json')
    assert m['c'] == run.base.C and m['init'] == run.INIT and m['arms'] == run.ARMS
    qmeta = run.base.read(direct_root / 'manifest.json')
    assert qmeta['source'] == run.base.stamp(Path(direct.__file__))
    assert qmeta['prior'] == run.base.stamp(root / 'manifest.json')
    assert qmeta['init'] == m['init'] and qmeta['times'] == direct.TIMES and qmeta['c'] == m['c']
    if adaln_root:
        from . import compare_flow_g_adaln_direct as adaln
        rmeta = run.base.read(adaln_root / 'manifest.json')
        assert rmeta['source'] == run.base.stamp(Path(adaln.__file__))
        assert rmeta['prior'] == run.base.stamp(direct_root / 'manifest.json')
        assert rmeta['arm'] == 'R' and rmeta['init'] == m['init']
        assert rmeta['times'] == direct.TIMES and rmeta['c'] == m['c']
    old = {}
    with RECORDS.open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row['arm'] in 'GJ':
                old[int(row['dim']), row['task'], int(row['seed']), int(row['fold']), row['arm']] = row
    assert len(old) == 48
    rows = []
    for dim, task in CELLS:
        for seed in (7, 8, 9):
            for key, case, _, _, identity in run.base.cases(task, seed, dim):
                fold = identity['fold']
                for arm in (*LABELS, 'R') if adaln_root else LABELS:
                    ref = old.get((dim, task, seed, fold, arm))
                    path = Path(ref['path']) if ref else root / f'{dim}-{key}-{arm}.json'
                    if arm == 'Q':
                        path = direct_root / f'{dim}-{key}-Q.json'
                    elif arm == 'R':
                        path = adaln_root / f'{dim}-{key}-R.json'
                    if not ref and partial and not path.exists():
                        continue
                    raw = run.base.read(path)
                    sha = run.base.stamp(path)
                    if ref:
                        assert sha == ref['sha256']
                    assert raw['c'] == m['c'] and all(raw['identity'][k] == v for k,v in identity.items())
                    assert raw['arm'] == arm and raw['dim'] == dim
                    check_result(raw, case['permutation'])
                    if arm in ('Q', 'R'):
                        if arm == 'Q':
                            assert raw['p_sha256'] == run.base.stamp(root / f'{dim}-{key}-P.json')
                        else:
                            assert raw['G_sha256'] == old[dim,task,seed,fold,'G']['sha256']
                            assert raw['Q_sha256'] == run.base.stamp(direct_root / f'{dim}-{key}-Q.json')
                        gate = np.asarray(raw['final_time_gate'])
                        assert gate.shape == (3,len(direct.TIMES),128) and np.isfinite(gate).all()
                        assert 'final_scales' not in raw
                    else:
                        scales = np.asarray(raw['final_scales'])
                        assert scales.shape == (3,128) and np.isfinite(scales).all()
                        assert (scales.std(axis=1) > 0).all()
                    p = raw['points']
                    hits = [int(max(q['ranks'][:2]) <= 2) for q in p]
                    start = next((q['step'] for i,q in enumerate(p) if all(hits[i:])), None)
                    rows.append(dict(dim=dim, task=task, seed=seed, fold=fold, arm=arm,
                                     c=raw['c'], warm=hits[0], warm_x1=p[0]['ranks'][0], warm_x2=p[0]['ranks'][1],
                                     hit=hits[-1], x1=p[-1]['ranks'][0], x2=p[-1]['ranks'][1],
                                     any_hit=max(hits), sustained_from=start, dev=raw['final']['dev'],
                                     data_sha256=identity['data_sha256'], split_sha256=identity['split_sha256'],
                                     path=path.as_posix(), sha256=sha))
    return rows


def summarize(rows, labels=LABELS):
    summary = []
    for dim, task in CELLS:
        for arm in labels:
            data = group(rows, dim, task, arm)
            assert [(r['seed'],r['fold']) for r in data] == [(s,f) for s in (7,8,9) for f in (0,1)]
            hits = sum(r['hit'] for r in data)
            ref = None if arm == 'G' else 'G'
            delta = [r['hit'] - b['hit'] for r,b in zip(data, group(rows, dim, task, ref))]
            summary.append(dict(dim=dim, task=task, arm=arm, warm=sum(r['warm'] for r in data),
                                hit=hits, ref=ref, gained=delta.count(1) if ref else None,
                                lost=delta.count(-1) if ref else None,
                                never=sum(1-r['any_hit'] for r in data),
                                dropped=sum(r['any_hit']-r['hit'] for r in data),
                                sustained_from=max(r['sustained_from'] for r in data) if hits==6 else None,
                                dev=mean(r['dev'] for r in data)))
    return summary


def compare(rows, contrasts=CONTRASTS):
    paired = []
    for dim, task in CELLS:
        for ref, arm in contrasts:
            pairs = list(zip(group(rows,dim,task,ref), group(rows,dim,task,arm)))
            assert len(pairs) == 6
            assert all(a['data_sha256'] == b['data_sha256'] and a['split_sha256'] == b['split_sha256']
                       for a,b in pairs)
            diff = [b['hit'] - a['hit'] for a,b in pairs]
            paired.append(dict(dim=dim, task=task, ref=ref, arm=arm, gained=diff.count(1),
                               lost=diff.count(-1), delta=sum(diff),
                               mse_delta=mean(b['dev']-a['dev'] for a,b in pairs)))
    return paired


def plot(summary, out, labels=LABELS):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    plt.rcParams['font.family'] = 'Microsoft YaHei'
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6 if 'R' in labels else 5.1), sharey=True)
    fig.subplots_adjust(left=.22, right=.97, top=.77, bottom=.17, wspace=.1)
    fig.text(.03,.92,'以 G 为基线    /    归一化与时间残差门对特征排名的影响',
             fontsize=17, weight='bold', color='#15324a')
    direct_arms = 'R 和 Q' if 'R' in labels else '仅 Q'
    fig.text(.03,.854,f'固定单层残差。{direct_arms} 去掉独立 LayerScale。每格使用 3 个数据 seed，各 2 个 Fold。',
             fontsize=11, color='#425d71')
    for ax, key, title, palette in zip(axes, ('hit','dev'), ('终点命中次数，越高越好','验证去噪 MSE，越低越好'),
                                       (['#f4f6fa','#95d5c6','#006553'],['#f1f5fb','#b2cae9','#4773ae'])):
        data = np.array([r[key] for r in summary]).reshape(4,len(labels)).T
        top = 6 if key=='hit' else data.max()
        cmap = LinearSegmentedColormap.from_list(key,palette)
        ax.imshow(data, cmap=cmap, vmin=0, vmax=top, aspect='auto')
        for (i,j), value in np.ndenumerate(data):
            txt = f'{int(value)}/6' if key=='hit' else f'{value:.3f}'
            ax.text(j,i,txt,ha='center',va='center',fontsize=11,weight='bold',
                    color='white' if value/top > .8 else '#163848')
        ax.set_title(title, fontsize=13, pad=12, color='#15324a')
        ax.set_xticks(range(4),NAMES)
        ax.set_yticks(range(len(labels)),[f'{a}   {name}' for a,name in labels.items()])
        ax.set_xticks(np.arange(.5,3),minor=True)
        ax.set_yticks(np.arange(.5,len(labels)-1),minor=True)
        ax.grid(which='minor',color='white',linewidth=1.8)
        for edge in ([2.5,5.5] if 'R' in labels else [.5,4.5]):
            ax.axhline(edge,color='white',linewidth=5)
        ax.tick_params(which='both',length=0,pad=6,labelsize=10)
        ax.spines[:].set_visible(False)
    fig.text(.03,.045,'正则系数固定为 0.02193535。以左图排名为主，右图只用于辅助解释。J 是上轮已核对的单层对照。',
             color='#425d71')
    fig.savefig(out / 'comparison.png',dpi=150)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--direct-root', required=True, type=Path)
    parser.add_argument('--adaln-root', type=Path, help='Include G with a direct time gate (R)')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--check-progress', action='store_true')
    args = parser.parse_args()
    rows = collect(args.root, args.direct_root, args.check_progress, args.adaln_root)
    print('Verified',len(rows),'including 48 reused controls')
    if args.check_progress:
        return
    if not args.out:
        parser.error('--out required')
    labels, contrasts = LABELS, CONTRASTS
    if args.adaln_root:
        labels = {'G': 'AdaLN + LayerScale', 'R': 'AdaLN + 直接时间门', 'O': 'AdaLN + 双重缩放',
                  'N': 'AdaRMSNorm + LayerScale', 'Q': 'AdaRMSNorm + 直接时间门',
                  'P': 'AdaRMSNorm + 双重缩放', 'J': LABELS['J']}
        contrasts = CONTRASTS + [('G','R'), ('O','R'), ('Q','R')]
    assert len(rows) == 24 * len(labels)
    summary = summarize(rows, labels)
    paired = compare(rows, contrasts)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, data in [('paired',rows),('summary',summary),('contrasts',paired)]:
        with (args.out / f'{name}.csv').open('w',encoding='utf-8',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(data)
    plot(summary,args.out,labels)


if __name__ == '__main__':
    main()
