"""Verify ranking and summarize gate responses with the trained weights held fixed."""
import argparse
import csv
from pathlib import Path
from statistics import median

from . import compare_flow_g_weight_norm as run

LABELS = ('前置 LayerNorm', '无激活归一化', 'WeightNorm')


def collect(root):
    meta = run.protocol()
    manifest = root / 'manifest.json'
    assert run.base.read(manifest) == meta
    stamp = run.base.stamp(manifest)
    ranks, probes = [], []
    for name, _, case, _, _, identity in run.cases():
        ref = meta['references'][name]
        old = run.base.read(Path(ref['path']))
        perm = case['permutation']
        run.prior.check_result(old, perm)
        for arm in run.ARMS:
            path = root / f'{name}-{arm}.json'
            raw = run.base.read(path)
            assert raw['identity'] == identity and raw['arm'] == arm and raw['c'] == meta['c']
            assert raw['reference'] == ref['sha256'] and raw['manifest_sha256'] == stamp
            run.prior.check_result(raw, perm)
            warm, final = raw['warm'], raw['final']
            ranks.append(dict(**identity, arm=arm, rank_x1=final['truth_ranks'][0],
                              rank_x2=final['truth_ranks'][1], hit=int(final['top2_hits']==2),
                              validation_mse=final['dev'],
                              score_replay_exact=(warm['scores']==old['warm']['scores']
                                                  and final['scores']==old['final']['scores']) if arm=='layer-norm' else '',
                              final_score_replay_delta=max(abs(a-b) for a,b in zip(final['scores'],
                                                         old['final']['scores'], strict=True)) if arm=='layer-norm' else '',
                              source=path.as_posix(), source_sha256=run.base.stamp(path)))
            measured = {(p['norm'],p['feature']):p for p in raw['probe']}
            assert set(measured) == {(norm,col) for norm in ('on','off') for col in raw['probe_features']}
            for col in raw['probe_features']:
                on, off = measured['on',col], measured['off',col]
                assert on['fitted_gate']==off['fitted_gate']
                assert all(p[k]>=0 for p in (on,off)
                           for k in ('rms_half','rms_zero','rms_fitted_to_zero'))
                fields = {f'{p["norm"]}_{k}':p[k] for p in (on,off)
                          for k in ('rms_half','rms_zero','rms_fitted_to_zero')}
                probes.append(dict(**identity, arm=arm, feature=col, truth=int(col in (1,2)),
                                   strongest_reference_noise=int(col==raw['strongest_reference_noise']),
                                   gate=on['fitted_gate'], **fields))
    assert len(ranks)==len(list(root.glob('*seed*.json')))==18
    return ranks, probes


def summarize(ranks, probes):
    stats = []
    for arm in run.ARMS:
        group = [r for r in ranks if r['arm']==arm]
        truth = [p for p in probes if p['arm']==arm and p['truth']]
        noise = [p for p in probes if p['arm']==arm and p['strongest_reference_noise']]
        assert len(group)==len(noise)==6 and len(truth)==12
        row = dict(arm=arm,n=6,hits=sum(r['hit'] for r in group),
                   median_validation_mse=median(r['validation_mse'] for r in group))
        for label, selected in [('truth',truth),('reference_noise',noise)]:
            for gate in ('half','zero','fitted_to_zero'):
                for norm in ('on','off'):
                    field=f'{norm}_rms_{gate}'
                    row[f'{label}_{field}'] = median(p[field] for p in selected)
                row[f'{label}_{gate}_on_smaller'] = sum(p[f'on_rms_{gate}'] < p[f'off_rms_{gate}'] for p in selected)
        stats.append(row)
    return stats


def plot(out, stats, probes):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams['font.family'] = 'Microsoft YaHei'
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.4,4.4), gridspec_kw={'width_ratios':[.8,1.2]})
    fig.subplots_adjust(left=.08,right=.96,top=.77,bottom=.21,wspace=.35)
    fig.text(.08,.90,'1024 Ring：归一化、gate 响应与特征排名',fontsize=17,weight='bold')
    hits=[s['hits'] for s in stats]
    left.bar(range(3), hits, color=['#385a78','#218675','#ab6848'], width=.52)
    for i, h in enumerate(hits):
        left.text(i,h+.1,f'{h}/6',ha='center',weight='bold')
    left.set_ylim(0,6.8)
    left.set_xticks(range(3),LABELS,rotation=16)
    left.set_ylabel('两列真值都进前二的 Fold 数')
    left.set_title('分别训练三种模型',loc='left',fontsize=11)
    for i, arm in enumerate(run.ARMS):
        pairs=[p for p in probes if p['arm']==arm and p['truth']]
        for j, p in enumerate(pairs):
            x = (j-5.5)*.012
            on, off = p['on_rms_zero'], p['off_rms_zero']
            if min(on,off) > 0:
                ratio=on/off
                right.plot(i+x,ratio,'o',color='#a55d44' if ratio>1 else '#126c5d',alpha=.7)
    right.axhline(1,color='#71889b',ls='--',lw=1)
    right.set_xticks(range(3),LABELS,rotation=16)
    right.set_ylabel('预测变化之比（开 LayerNorm / 关）')
    right.set_yscale('log')
    right.set_title('固定各自权重，真值列 gate 从 1 到 0',loc='left',fontsize=11)
    for axis in (left,right):
        axis.spines[['top','right']].set_visible(False)
        axis.grid(axis='y',alpha=.16)
    fig.text(.08,.048,'右图每点是一列真值在一个 Fold 上的对照。低于 1 表示开 LayerNorm 时预测变化更小。',fontsize=9)
    fig.savefig(out/'ranking-and-gate.png',dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ranks, probes = collect(args.root)
    stats = summarize(ranks, probes)
    for filename, rows in [('ranking',ranks),('gate-probe',probes),('summary',stats)]:
        with (args.out/f'{filename}.csv').open('w', encoding='utf8', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    plot(args.out, stats, probes)
    for row in stats:
        print(row)


if __name__ == '__main__':
    main()
