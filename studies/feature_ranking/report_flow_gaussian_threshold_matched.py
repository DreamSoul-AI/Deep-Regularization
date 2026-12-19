"""Verify all paired runs and summarize threshold and learning divergence."""
import argparse
import csv
from pathlib import Path

import torch
import numpy as np

from . import compare_flow_gaussian_threshold_matched as run
from .report_flow_response_threshold import final_streak


def collect(root):
    manifest = root/'manifest.json'
    meta = run.base.read(manifest)
    assert meta==run.protocol()
    stamp = run.base.stamp(manifest)
    rows,points = [],[]
    for name,case,_,_,identity in run.cases():
        path = root/f'{name}.json'
        raw = run.base.read(path)
        assert raw['identity']==identity and raw['dim']==run.DIM and raw['manifest_sha256']==stamp
        seven,four,matched = raw['arms']
        assert tuple(a['arm'] for a in raw['arms'])==run.ARMS
        schedule = np.array(raw['schedule'])
        assert schedule.shape==(188,) and np.isfinite(schedule).all() and schedule.min()>0
        cohort = 'existing' if identity['seed'] in run.OLD_SEEDS else 'new'
        if cohort=='existing':
            prior7,prior4 = run.references(meta['refs'][name])
            assert prior7==seven and prior4==four
            np.testing.assert_array_equal(schedule,seven['schedule'])
        else:
            np.testing.assert_array_equal(schedule,[p['median'] for p in seven['updates']])
        assert four['probes'][0]==matched['probes'][0]
        assert four['points'][0]['g']==matched['points'][0]['g']
        assert four['points'][0]['ranks']==matched['points'][0]['ranks']
        mm = matched['updates']
        assert len(mm)==188 and max(p['ratio_error'] for p in mm)<1e-5
        np.testing.assert_allclose([p['median'] for p in mm],schedule,rtol=1e-6,atol=0)
        sha = run.base.stamp(path)
        for arm in raw['arms']:
            key = arm['arm']
            r = arm['final']
            for kind in ('effective','gate'):
                rank = r[kind]
                assert run.prior.paired.ranking(np.array(rank['scores']),case['permutation'])==rank
            np.testing.assert_allclose(r['effective']['scores'],np.array(r['a'])*r['gate']['scores'],rtol=1e-6)
            tr = arm['points']
            assert tuple(p['step'] for p in tr)==run.STEPS
            probes = {p['step']:p for p in arm['probes']}
            assert tuple(probes)==run.PROBES
            common = dict(**identity,cohort=cohort,arm=key)
            probe_margin = []
            for p in tr:
                step = p['step']
                known = probes.get(step)
                truth = noise = None
                if known is not None:
                    truth = float(np.mean(known['truth']['deltas']))
                    noise = max(abs(np.mean(n['deltas'])) for n in known['noise'])
                    probe_margin.append(truth-noise)
                points.append(dict(**common,step=step,g1=p['g'][0],g2=p['g'][1],rank1=p['ranks'][0],rank2=p['ranks'][1],
                                   track_threshold_median=p.get('median',p.get('threshold_median')),
                                   active_z=p.get('active_z'),truth_delta_mse=truth,strongest_noise_delta_mse=noise))
            assert tr[-1]['ranks']==r['effective']['truth_ranks']
            gate_start = final_streak([min(abs(g) for g in p['g'])>.1 for p in tr])
            probe_start = final_streak(np.array(probe_margin)>.1)
            ranks = r['effective']['truth_ranks']
            rows.append(dict(**common,rank1=ranks[0],rank2=ranks[1],hit=int(max(ranks)<=2),
                             gate_hit=int(max(r['gate']['truth_ranks'])<=2),
                             first_z=tr[1]['active_z'],final_z=tr[-1]['active_z'],dev=r['dev'],
                             gate_persistent=None if gate_start is None else tr[gate_start]['step'],
                             probe_persistent=None if probe_start is None else run.PROBES[probe_start],
                             truth_delta_mse=points[-1]['truth_delta_mse'],probe_margin=probe_margin[-1],
                             out_of_bounds=max((p['outside_original_bounds'] for p in mm),default=0) if key=='four-matched' else 0,
                             source=path.as_posix(),sha256=sha))
    assert len(rows)==36 and len(points)==36*len(run.STEPS)
    return rows,points


def summarize(rows):
    results = []
    for cohort in ('existing','new','all'):
        group = [r for r in rows if cohort=='all' or r['cohort']==cohort]
        by_arm = {arm:{(r['seed'],r['fold']):r for r in group if r['arm']==arm} for arm in run.ARMS}
        assert all(rows.keys()==by_arm['seven'].keys() for rows in by_arm.values())
        for arm,table in by_arm.items():
            successes = {key for key,r in table.items() if r['hit']}
            results.append(dict(cohort=cohort,arm=arm,folds=len(table),top2=len(successes),
                                first_all_z_zero=sum(r['first_z']==0 for r in table.values()),
                                learned_pair=sum(r['probe_margin']>.1 for r in table.values()),
                                versus_four_gain=sum(not by_arm['four'][key]['hit'] for key in successes),
                                versus_four_loss=sum(r['hit'] and key not in successes for key,r in by_arm['four'].items()),
                                recovered_seven_only=sum(by_arm['seven'][key]['hit'] and not by_arm['four'][key]['hit'] for key in successes),
                                kept_four_only=sum(by_arm['four'][key]['hit'] and not by_arm['seven'][key]['hit'] for key in successes)))
    return results


def draw(points, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams['font.family']='Microsoft YaHei'
    colors, labels = ('#126883','#ad5935','#3a8249'), ('七高斯原组','四高斯原组','四高斯对齐阈值')
    for cohort,title in [('existing','原六个 Fold'),('new','新增六个 Fold')]:
        group = [r for r in points if r['cohort']==cohort and r['truth_delta_mse'] is not None]
        fig,axes = plt.subplots(2,3,figsize=(12,6),sharex=True,sharey=True)
        fig.subplots_adjust(left=.075,right=.98,top=.76,bottom=.13,hspace=.32,wspace=.16)
        fig.text(.075,.91,f'2048 XOR  /  {title}',weight='bold',fontsize=17)
        fig.text(.075,.85,'真值对置换的 MSE 增量减去最强噪声对的绝对增量')
        folds = sorted({(r['seed'],r['fold']) for r in group})
        for axis,(seed,fold) in zip(axes.flat,folds,strict=True):
            axis.set_title(f'seed {seed} / Fold {fold}',loc='left',fontsize=10,weight='bold')
            for arm,c,l in zip(run.ARMS,colors,labels,strict=True):
                data = [p for p in group if (p['seed'],p['fold'],p['arm'])==(seed,fold,arm)]
                axis.plot([p['step'] for p in data],[p['truth_delta_mse']-p['strongest_noise_delta_mse'] for p in data],
                          color=c,label=l,marker='o',markersize=2.5,lw=1.2)
            axis.axhline(.1,ls=':',color='#718296',lw=.8)
            axis.set_xticks([0,2000,4000,6000])
            axis.grid(alpha=.15)
            axis.spines[['top','right']].set_visible(False)
        handles,names = axes[0,0].get_legend_handles_labels()
        fig.legend(handles,names,loc='upper right',bbox_to_anchor=(.98,.915),ncol=3,frameon=False)
        fig.text(.075,.045,'横轴是 ADMM 步数。0 对应 Y 预热末，虚线用于标记持续高于噪声的效应。',fontsize=9)
        fig.savefig(out/f'{cohort}-permutation.png',dpi=155)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rows,points = collect(args.root)
    summary = summarize(rows)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,data in [('summary',summary),('ranking',rows),('trajectory',points)]:
        with (args.out/f'{name}.csv').open('w',encoding='utf8',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=data[0])
            writer.writeheader()
            writer.writerows(data)
    draw(points,args.out)
    for row in summary:
        print(row)


if __name__=='__main__':
    main()
