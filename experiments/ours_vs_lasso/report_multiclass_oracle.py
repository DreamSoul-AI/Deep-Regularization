"""Verify per-example predictions, selection provenance, and the reported Table 7 numbers."""
import argparse
from pathlib import Path

import numpy as np

import paper_table3
from multiclass_oracle import OUT, DATASETS, mc, comparison
from multiclass_p0 import write_csv


def plot_reference(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(9.5,5.2),sharex=True,layout='constrained')
    methods=[('flow','Flow-selected / MLP','#186756'),('oracle','Original columns / MLP','#4e4e4e'),
             ('direct_flow','Flow direct','#5281aa'),('lassoflexnet','Published LassoFlexNet','#a95938'),
             ('best_published','Published column best','#8e5323')]
    for ax,row in zip(axes.flat,rows):
        ax.axvline(100*row['oracle'],ls='--',color='#7d7d7d',lw=1,alpha=.75)
        for pos,(key,label,color) in enumerate(methods):
            acc=100*row[key]
            ax.scatter(acc,pos,color=color,s=28)
            ax.annotate(f'{acc:.2f}',(acc,pos),xytext=(5,0),textcoords='offset points',
                        ha='left',va='center',fontsize=8,color=color)
        ax.set_title(row['dataset'])
        ax.set_yticks(range(len(methods)),[m[1] for m in methods],fontsize=8)
        ax.set_ylim(len(methods)-.5,-.5)
        ax.set_xlim(29,79)
        ax.set_xticks([30,40,50,60,70])
        ax.grid(axis='x',alpha=.13)
        ax.spines[['top','left','right']].set_visible(False)
        ax.tick_params(axis='y',length=0)
    fig.supxlabel('Test accuracy (%)    /    50% Gaussian noise')
    fig.savefig(OUT/'oracle.png',dpi=180)
    fig.savefig(OUT/'oracle.svg')
    plt.close(fig)


def paper_panel():
    rows,_=paper_table3.inputs()
    panel=[row for row in rows if row['table']==7 and row['pct']==50]
    assert len(panel)==21
    return panel


def audit(ds,panel):
    folder=OUT/ds/'seed-0'
    rec=mc.read(folder/'result.json')
    lock=mc.read(folder/'selection.json')
    k=rec['k']
    with np.load(mc.OUT/ds/'split.npz') as z:
        y=z['labels'][z['test']]
        yval=z['labels'][z['val']]
    with np.load(folder/'trace.npz') as z:
        assert z['scores'].shape==(37,2*k)
        np.testing.assert_array_equal(z['scores'],np.abs(z['gate'])*z['column_norm'])
        j=int(np.argmin(z['val_loss']))
        order=np.argsort(-z['scores'][j],kind='stable')
        assert z['scores'][j,order[k-1]]>z['scores'][j,order[k]]
        np.testing.assert_array_equal(np.sort(order[:k]),lock['columns'])
        assert z['step'][j]==lock['best_step']==rec['best_step']
        noise=int((order[:k]>=k).sum())
    with np.load(folder/'predictions.npz') as z,np.load(OUT/ds/'oracle-predictions.npz') as o:
        assert z['flow'].shape==z['direct'].shape==o['test'].shape==y.shape
        assert rec['flow']==np.mean(z['flow']==y) and rec['oracle']==np.mean(o['test']==y)
        assert rec['direct']==np.mean(z['direct']==y) and rec['direct_val']==np.mean(z['direct_val']==yval)
        assert rec['n_noise']==noise and rec['n']==len(y)
        paired=comparison(z['flow'],o['test'],y)
        assert all(rec[a]==b for a,b in paired.items())
        if noise==0:
            np.testing.assert_array_equal(z['flow'],o['test'])
            np.testing.assert_array_equal(z['flow_val'],o['val'])
    code,name=paper_table3.DS[ds]
    published={r['method']:r['values'][code] for r in panel}
    top=max(published.values())
    return dict(dataset=name,k=k,noise=noise,n_test=len(y),checkpoint=rec['best_step'],
                flow=rec['flow'],oracle=rec['oracle'],lassoflexnet=published['LassoFlexNet'],
                best_published=top,best_method=' / '.join(m for m,v in published.items() if v==top),
                direct_flow=rec['direct'],local_paired_p=paired['paired_p'],
                oracle_minus_flow_pp=100*(rec['oracle']-rec['flow']),
                lassoflexnet_minus_oracle_pp=100*(published['LassoFlexNet']-rec['oracle']),
                best_minus_oracle_pp=100*(top-rec['oracle'])),order


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--pdfs',nargs=2,type=Path)
    args=parser.parse_args()
    if args.pdfs:
        papers,_=paper_table3.inputs()
        paper_table3.verify_pdfs(args.pdfs,papers)
    panel=paper_panel()
    rows=[]
    for ds in DATASETS:
        row,order=audit(ds,panel)
        rows.append(row)
        print(row['dataset'], 'FW/OR/LF/BEST/E2E',*[round(100*row[c],3) for c in
              ('flow','oracle','lassoflexnet','best_published','direct_flow')], 'k/noise',row['k'],row['noise'],
              'oracle - flow pp',round(row['oracle_minus_flow_pp'],3),'p',round(row['local_paired_p'],5))
        if ds=='eye':
            print('Eye zero-based columns 16 and 18, final ranks',*[int(np.flatnonzero(order==i)[0]+1) for i in (16,18)])
    write_csv(OUT/'comparison.csv',rows)
    plot_reference(rows)
