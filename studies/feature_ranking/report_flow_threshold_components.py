"""Check both threshold interventions and recompute six-Fold XOR rankings."""
import argparse
import csv
from pathlib import Path

import torch
import numpy as np

from . import compare_flow_threshold_components as run
from .report_flow_frozen_a import first_window

LABELS = {'live':'实时 A','median-only':'只变中位数','ratios-only':'只变列间比例'}
COLORS = {'live':'#176683','median-only':'#ac5c26','ratios-only':'#368047'}


def recovery(trace):
    strength = np.abs(trace).min(axis=1)
    dipped = np.flatnonzero(strength < .1)
    if not len(dipped):
        return None
    start = dipped[0]+1
    windows = np.lib.stride_tricks.sliding_window_view(strength > .1,128)
    valid = np.flatnonzero(windows[start:].all(axis=1))
    return int(start+valid[0]+1) if len(valid) else None


def collect(root):
    meta = run.base.read(root/'manifest.json')
    assert meta==run.protocol()
    sha = run.base.stamp(root/'manifest.json')
    rows, points = [], []
    for name,dim,case,_,_,identity in run.prior.paired.cases():
        if identity['task']!='xor':
            continue
        path = root/f'{name}.json'
        q = run.base.read(path)
        assert q['dim']==dim and q['identity']==identity and q['manifest_sha256']==sha
        assert q['reference']==meta['refs'][name]['sha256']
        assert tuple(a['arm'] for a in q['arms'])==run.ARMS
        live = q['arms'][0]['points'][1:]
        live_gate = np.array(q['arms'][0]['gate_trace'])
        old = run.base.read(Path(meta['refs'][name]['path']))
        assert q['arms'][0]['final']==old['arms'][0]['final']
        file_hash = run.base.stamp(path)
        for a in q['arms']:
            arm = a['arm']
            assert tuple(p['step'] for p in a['points'])==run.prior.STAGE_STEPS
            final = a['final']
            for key in ('effective','gate'):
                rank = final[key]
                assert run.prior.paired.ranking(np.array(rank['scores']),case['permutation'])==rank
            np.testing.assert_allclose(final['effective']['scores'],np.array(final['a'])*final['gate']['scores'],rtol=1e-6)
            trace,task,admm = [np.array(a[key]) for key in ('gate_trace','task_grad','admm_grad')]
            assert trace.shape==task.shape==admm.shape==(6000,2)
            assert all(np.isfinite(v).all() for v in (trace,task,admm))
            medians = [p['median'] for p in a['points'][1:]]
            if arm=='median-only':
                np.testing.assert_allclose(medians,[p['median'] for p in live],rtol=1e-6)
                assert max(p['ratio_error'] for p in a['points'][1:]) < 5e-5
            elif arm=='ratios-only':
                np.testing.assert_allclose(medians,q['warm_median'],rtol=1e-6)
                assert max(p['ratio_error'] for p in a['points'][1:]) > .01
            x1,x2 = final['effective']['truth_ranks']
            g1,g2 = final['gate']['truth_ranks']
            below = np.flatnonzero(np.abs(trace).min(axis=1)<=.1)
            stable_to_end = int(below[-1]+2) if len(below) and below[-1]<len(trace)-1 else None
            rows.append(dict(**identity,arm=arm,x1=x1,x2=x2,g1=g1,g2=g2,hit=int(max(x1,x2)<=2),
                             gate_hit=int(max(g1,g2)<=2),
                             first_recovery=recovery(trace),stable_to_end=stable_to_end,
                             first_top2=next((p['step'] for p in a['points'] if max(p['ranks'])<=2),None),
                             first_sustained_difference=first_window(np.max(np.abs(trace-live_gate),axis=1)),
                             warm_median=q['warm_median'],final_median=medians[-1],
                             max_columns_above_original_cap=max(p['above_original_cap'] for p in a['points'][1:]),
                             source=path.as_posix(),sha256=file_hash))
            previous = 0
            for p in a['points']:
                step = p['step']
                row = dict(**identity,arm=arm,step=step,median=p.get('median',q['warm_median']),
                           ratio_spread=p.get('q10_q90_ratio'),active_z=p.get('active_z'))
                for k in ('g','a','ranks','threshold','truth_scores','z','center'):
                    for j in range(2):
                        row[f'{k}_x{j+1}'] = p[k][j] if k in p else None
                for k,array in [('task_grad',task),('admm_grad',admm)]:
                    for j in range(2):
                        row[f'{k}_x{j+1}'] = array[previous:step,j].mean() if step else None
                if step:
                    np.testing.assert_array_equal(trace[step-1],p['g'])
                points.append(row)
                previous = step
    assert len(rows)==18 and len(points)==18*len(run.prior.STAGE_STEPS)
    return rows,points


def draw(points,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams['font.family']='Microsoft YaHei'
    fig,axes=plt.subplots(2,3,figsize=(12,6.7),sharex=True,sharey=True)
    fig.subplots_adjust(left=.08,right=.97,top=.77,bottom=.14,hspace=.34,wspace=.18)
    fig.text(.08,.92,'2048 XOR  /  拆开阈值中位数与列间比例',weight='bold',fontsize=17)
    fig.text(.08,.865,'每格为一个 Fold，纵轴是两列真值中较小的 gate 绝对值。')
    folds=sorted({(r['seed'],r['fold']) for r in points})
    for axis,(s,f) in zip(axes.flat,folds,strict=True):
        axis.set_title(f'seed {s} / Fold {f}',loc='left',fontsize=11,weight='bold')
        for arm in run.ARMS:
            group=[p for p in points if (p['seed'],p['fold'],p['arm'])==(s,f,arm)]
            axis.plot([p['step'] for p in group],[min(abs(p['g_x1']),abs(p['g_x2'])) for p in group],
                      color=COLORS[arm],label=LABELS[arm],lw=1.15)
        axis.axhline(.1,ls=':',color='#718296',lw=.8)
        axis.grid(alpha=.15)
        axis.spines[['top','right']].set_visible(False)
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper right',bbox_to_anchor=(.97,.85),ncol=3,frameon=False)
    fig.text(.08,.05,'横轴为 ADMM 步数，0 为 Y 预热末。0.1 虚线用于判断两列 gate 是否持续回升。')
    fig.savefig(out/'gate-recovery.png',dpi=155)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    rows,points=collect(args.root)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,data in [('ranking',rows),('trajectory',points)]:
        with (args.out/f'{name}.csv').open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(data)
    draw(points,args.out)
    for row in rows:
        print(row['seed'],row['fold'],row['arm'],(row['x1'],row['x2']),
              'recovery',row['first_recovery'],'first top2',row['first_top2'],
              'divergence',row['first_sustained_difference'],
              'out-of-range columns',row['max_columns_above_original_cap'])
    for arm in run.ARMS:
        group=[r for r in rows if r['arm']==arm]
        print(arm,'top2',sum(r['hit'] for r in group),'gate-only',sum(r['gate_hit'] for r in group))


if __name__=='__main__':
    main()
