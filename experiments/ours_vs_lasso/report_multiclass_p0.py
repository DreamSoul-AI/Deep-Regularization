"""Verify the P0 endpoints against frozen labels and summarize the paired diagnostics."""
from itertools import combinations

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from multiclass_p0 import OUT, mc, write_csv


def paired_tests():
    rows = []
    for ds, arms in [('gesture',['original','standard','no_jitter']),('eye',['denoise','direct_ce'])]:
        with np.load(mc.OUT/ds/'split.npz') as z:
            truth = z['labels'][z['test']]
        correct = {}
        for arm in arms:
            meta = mc.read(OUT/f'{ds}-{arm}.json')
            with np.load(OUT/f'{ds}-{arm}.npz') as z:
                scores, cols = z['scores'], z['selected']
                assert np.isfinite(scores).all() and len(set(cols))==meta['k']
                assert set(cols)==set(np.argsort(-scores)[:meta['k']])
                assert (cols<meta['k']).sum()==meta['selected_original']
                correct[arm] = z['test_pred']==truth
                assert correct[arm].mean()==meta['test_accuracy']
        for first, second in combinations(arms, 2):
            gain = int((~correct[first] & correct[second]).sum())
            loss = int((correct[first] & ~correct[second]).sum())
            rows.append(dict(dataset=ds, first=first, second=second, n=len(truth),
                             gain=gain, loss=loss, p_exact=float(binomtest(gain,gain+loss).pvalue)))
    write_csv(OUT/'paired-tests.csv', rows)


def traces_and_ranks():
    s = pd.read_csv(OUT/'eye-signal.csv')
    fig, axes = plt.subplots(2,3,figsize=(11.4,6.0),sharex=True,layout='constrained')
    plt.rcParams['svg.fonttype'] = 'none'
    styles = [('low','Low-cardinality original','#356cab'),('other','Other original','#219180'),
              ('noise','Gaussian noise','#be5b40')]
    for i,(arm,label) in enumerate([('denoise','Conditional denoising'),('direct_ce','Direct cross-entropy')]):
        t = pd.read_csv(OUT/f'eye-{arm}-trace.csv')
        assert t.label_step.tolist()==list(range(0,9001,250))
        assert np.isfinite(t.select_dtypes('number')).all().all()
        with np.load(OUT/f'eye-{arm}.npz') as z:
            idx, scores = z['selected'], z['scores']
        rank = np.argsort(np.argsort(-scores))+1
        if arm=='denoise':
            np.testing.assert_array_equal(rank,s.flow_rank)
        s[arm+'_rank'] = rank[s.column]
        for g,_,_ in styles:
            assert all(t[g+'_top26'].between(0,(s.group==g).sum()))
            assert t.iloc[-1][g+'_top26']==s.group.iloc[idx].eq(g).sum()
        assert (t[[g+'_top26' for g,_,_ in styles]].sum(axis=1)==26).all()
        best=t.loc[t.val_loss.idxmin()]
        x=t.label_step/1000
        loss, gate, count = axes[i]
        loss.plot(x,t.train_loss,color='#888888',label='Training')
        loss.plot(x,t.val_loss,color='#392e65',label='Validation')
        loss.scatter(best.label_step/1000,best.val_loss,color='#392e65',s=19,zorder=3)
        loss.set_ylabel('Endpoint MSE' if i==0 else 'Cross-entropy')
        for g,name,color in styles:
            gate.plot(x,t[g+'_gate'],color=color,label=name)
            count.plot(x,t[g+'_top26'],color=color)
        count.set_ylim(-.8,27)
        for ax,title in zip(axes[i],['Loss','Mean absolute gate','Columns in top 26']):
            ax.set_title(label+' / '+title,fontsize=10)
            ax.axvline(3,color='#767676',ls='--',lw=.9)
            ax.grid(axis='y',alpha=.18)
            ax.spines[['top','right']].set_visible(False)
            ax.set_xticks([0,1.5,3,4.5,6,7.5,9])
            if i==1:
                ax.set_xlabel('Label-training steps (thousands)')
    axes[0,0].legend(frameon=False,fontsize=8)
    axes[0,1].legend(frameon=False,fontsize=8)
    fig.suptitle('Eye Movements · 50% Gaussian noise    |    ADMM begins at 3,000 steps',fontsize=13)
    fig.savefig(OUT/'eye-trajectories.png',dpi=190)
    fig.savefig(OUT/'eye-trajectories.svg')
    plt.close(fig)
    s.drop(columns=['denoise_rank']).to_csv(OUT/'eye-columns.csv',index=False)
    scales=pd.read_csv(OUT/'scales.csv')
    assert len(scales)==14 and set(scales.dataset)==set(mc.NAMES)
    assert all(set(g.fraction)=={.50,.75} for _,g in scales.groupby('dataset'))


if __name__ == '__main__':
    paired_tests()
    traces_and_ranks()
    print('Verified five endpoints, paired predictions, signal rankings, 74 checkpoints and 14 input audits.')
