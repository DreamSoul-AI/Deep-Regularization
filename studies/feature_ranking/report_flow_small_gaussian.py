"""Verify paired results for fewer Gaussian responses and direct concatenation."""
import argparse
import csv
from pathlib import Path
from statistics import median

import torch
import numpy as np

from . import compare_flow_small_gaussian as run

ARMS = (*run.CONTROLS,*run.ARMS)
LABELS = ('8 路 / 投到 4 路','8 路 / 直拼','4 路 / 投到 4 路','4 路 / 直拼')
FOLDS = [(s,f) for s in (7,8,9) for f in (0,1)]


def collect(root):
    manifest = root/'manifest.json'
    meta = run.base.read(manifest)
    assert meta == run.protocol()
    stamp = run.base.stamp(manifest)
    rows = []
    for name,dim,case,_,_,identity in run.cases():
        for arm in ARMS:
            ref = meta['references'][name].get(arm)
            path = Path(ref['path']) if ref else root/f'{name}-{arm}.json'
            raw = run.base.read(path)
            sha = run.base.stamp(path)
            assert raw['dim']==dim and raw['identity']==identity and raw['arm']==arm and raw['c']==meta['c']
            if ref:
                assert ref['sha256']==sha
                run.archive.prior.check_result(raw,case['permutation'])
                final = raw['final']
                gate = None
                a = None
            else:
                assert raw['manifest_sha256']==stamp
                final = raw['final']['effective']
                gate = raw['final']['gate']
                for score in (final,gate):
                    assert run.fit.ranking(np.asarray(score['scores']),case['permutation'])==score
                np.testing.assert_allclose(final['scores'],np.asarray(gate['scores'])*raw['final']['a'],rtol=1e-6)
                assert raw['points'][-1]['ranks'][:2]==final['truth_ranks']
                assert raw['points'][-1]['gate_ranks']==gate['truth_ranks']
                a = median(raw['warm']['a'])
            x1,x2 = final['truth_ranks']
            gx1,gx2 = gate['truth_ranks'] if gate else (None,None)
            rows.append(dict(**identity,arm=arm,x1=x1,x2=x2,hit=int(max(x1,x2)<=2),
                             gate_x1=gx1,gate_x2=gx2,gate_hit=int(max(gx1,gx2)<=2) if gate else None,
                             warm_median_a=a,median_warm_nominal_threshold=meta['c']/meta['rho']/a if a else None,
                             first_z=raw['points'][1]['active_z'],final_z=raw['points'][-1]['active_z'],
                             mse=raw['final']['dev'],path=path.as_posix(),sha256=sha))
    assert len(rows)==48 and len(list(root.glob('*seed*.json')))==24
    return rows


def summarize(rows):
    result = []
    for task in ('ring','xor'):
        for arm in ARMS:
            group = sorted((r for r in rows if r['task']==task and r['arm']==arm),key=lambda r:(r['seed'],r['fold']))
            assert [(r['seed'],r['fold']) for r in group]==FOLDS
            result.append(dict(task=task,arm=arm,n=6,hits=sum(r['hit'] for r in group),
                               gate_hits=sum(r['gate_hit'] for r in group) if arm in run.ARMS else None,
                               median_worse_rank=median(max(r['x1'],r['x2']) for r in group),
                               median_dev=median(r['mse'] for r in group),
                               median_first_z=median(r['first_z'] for r in group),
                               median_final_z=median(r['final_z'] for r in group)))
    return result


def plot(rows,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams['font.family']='Microsoft YaHei'
    fig,axes=plt.subplots(1,2,figsize=(11.4,4.8))
    fig.subplots_adjust(left=.16,right=.954,top=.76,bottom=.17,wspace=.42)
    fig.text(.055,.91,'2048 维：每列 8 路或 4 路，投影还是直拼？',
             color='#173650',fontsize=17,weight='bold')
    fig.text(.055,.835,'格内是两列真值中靠后的名次，右侧是同时进前二的次数。',color='#405e76')
    lookup={(r['task'],r['arm'],r['seed'],r['fold']):max(r['x1'],r['x2']) for r in rows}
    for ax,task in zip(axes,('ring','xor'),strict=True):
        ax.set_title('Ring' if task=='ring' else 'XOR',loc='left',pad=10,weight='bold')
        data=np.array([[lookup[task,arm,s,f] for s,f in FOLDS] for arm in ARMS])
        colors=[[[.78,.92,.86] if v<=2 else [.98,.89,.78] if v<=10 else [.95,.75,.70]
                 for v in group] for group in data]
        ax.imshow(colors,aspect='auto')
        for (i,j),v in np.ndenumerate(data):
            ax.text(j,i,str(v),ha='center',va='center',fontsize=10,weight='bold' if v==2 else 'normal')
        for i,h in enumerate((data<=2).sum(axis=1)):
            ax.text(5.57,i,f'{h}/6',va='center',weight='bold')
        ax.set_yticks(range(4),LABELS)
        ax.set_xticks(range(6),[f'{s}/{f}' for s,f in FOLDS])
        ax.set_xticks(np.arange(.5,5.6),minor=True)
        ax.set_yticks(np.arange(.5,3),minor=True)
        ax.grid(which='minor',color='white',lw=1.4)
        ax.axhline(1.5,color='white',lw=4)
        ax.set_xlim(-.5,6.15)
        ax.spines[:].set_visible(False)
        ax.tick_params(which='both',length=0,pad=5)
    fig.text(.055,.05,'横轴为 seed / Fold。各组固定原 C，终点按 A×gate 排。',color='#405e76')
    fig.savefig(out/'ranking.png',dpi=155)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    rows=collect(args.root)
    stats=summarize(rows)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,data in [('paired',rows),('summary',stats)]:
        with (args.out/f'{name}.csv').open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(data)
    plot(rows,args.out)
    for row in stats:
        print(row)


if __name__=='__main__':
    main()
