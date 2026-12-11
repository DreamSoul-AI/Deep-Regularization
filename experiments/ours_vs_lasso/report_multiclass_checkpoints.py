"""Summarize paired checkpoint outcomes, factor contrasts and the input-shape check."""
from itertools import combinations

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr
from scipy.stats import binomtest, kurtosis, skew
from sklearn.preprocessing import StandardScaler

from multiclass_checkpoints import OUT, TAG, mc, write_json
from multiclass_p0 import write_csv
from multiclass_full import data_for
from multiclass_p0 import CASE

DEFAULT = 'drop_off_admm_on'


def pair(old, new, labels):
    right = old==labels
    new_right = new==labels
    gain = int((~right & new_right).sum())
    loss = int((right & ~new_right).sum())
    assert gain-loss == int(new_right.sum())-int(right.sum())
    return dict(gained=gain,lost=loss,delta_pp=100*(gain-loss)/len(labels),
                p_exact=float(binomtest(gain,gain+loss).pvalue) if gain+loss else 1.)


def verify_family(ds, prep):
    with np.load(mc.OUT/ds/'split.npz') as z:
        labels=z['labels'][z['test']]
        val=z['labels'][z['val']]
    folder=OUT/ds/prep
    arms = {}
    initial = None
    rows, paired = [], []
    for path in sorted(folder.glob('drop*')):
        lock = mc.read(path/'selection.json')
        k=lock['k']
        with np.load(path/'trace.npz') as z:
            assert np.array_equal(z['step'],np.arange(0,9001,250))
            assert z['scores'].shape == (37,2*k)
            assert np.array_equal(z['scores'],np.abs(z['gate'])*z['column_norm'])
            assert (np.diff(np.sort(z['scores'])[:,[-k-1,-k]],axis=1)>0).all()
            assert np.array_equal(np.sort(z['selected'],axis=1),
                                  np.sort(np.argsort(z['scores'],axis=1)[:,-k:],axis=1))
            if initial is None:
                initial={key:z[key][:13].copy() for key in z.files}
            for key in z.files:
                np.testing.assert_array_equal(initial[key],z[key][:13])
            best=int(np.argmin(z['val_loss']))
            assert lock['best_step']==int(z['step'][best])
            with np.load(path/'predictions.npz') as p:
                for res in mc.read(path/'result.json'):
                    j=36 if res['which']=='terminal' else best
                    name=res['which']
                    assert res['original']==(z['selected'][j]<k).sum() and res['step']==z['step'][j]
                    pred=p[name+'_test']
                    assert res['correct']==(pred==labels).sum() and res['n']==len(labels)
                    assert res['mlp_val']==(p[name+'_val']==val).mean()
                    arms[path.name,name]=pred.copy()
                    rows.append(dict(dataset=ds,preprocessing=prep,schedule=path.name,**res))
    assert len(arms)==(5 if ds=='eye' else 2)
    for one,two in combinations(arms,2):
        if one[1]!=two[1] and one[0]!=two[0]:
            continue
        paired.append(dict(dataset=ds,preprocessing=prep,first='/'.join(one),second='/'.join(two),
                           **pair(arms[one],arms[two],labels)))
    return rows,paired


def gate_diagnostic():
    path=OUT/'eye'/'original'/DEFAULT
    with np.load(path/'trace.npz') as z:
        best=int(np.argmin(z['val_loss']))
        assert z['step'][best]==2500
        gate0,gate1=np.abs(z['gate'][[best,-1]])
        norm0,norm1=z['column_norm'][[best,-1]]
        def noise(g,n):
            return int((np.argsort(-(g*n))[:26]>=26).sum())
        early=set(z['selected'][best])
        final=set(z['selected'][-1])
        groups={'all_original':np.arange(26),'all_noise':np.arange(26,52),
                'outgoing_original':sorted(j for j in early-final if j<26),
                'incoming_noise':sorted(j for j in final-early if j>=26)}
        data={}
        for group,idx in groups.items():
            data[group]=dict(n=len(idx),median_gate_ratio=float(np.median(gate1[idx]/gate0[idx])),
                             median_norm_ratio=float(np.median(norm1[idx]/norm0[idx])),
                             median_score_ratio=float(np.median((gate1*norm1)[idx]/(gate0*norm0)[idx])))
        result=dict(both_early=noise(gate0,norm0),terminal_gate_early_norm=noise(gate1,norm0),
                    early_gate_terminal_norm=noise(gate0,norm1),both_terminal=noise(gate1,norm1),
                    changes=data)
        write_json(OUT/'eye-score-decomposition.json',result)


def shapes():
    modules=mc.upstream(mc.REPO,mc.DATA)
    old,x,y,info,norm,_=data_for('gesture',CASE,modules)
    raw={'train':x['train']}
    ds=modules[0]['TabularDataset'](raw,None,y,info,norm,'indices',0,None)
    normal=mc.preprocess(modules[0],x,y,info,norm)['train'].numpy()
    rows=[]
    for label,mat in [('original',normal),('internal_standard',StandardScaler().fit_transform(normal)),
                      ('no_jitter',ds.normalize(raw,noise=0)['train'])]:
        for group,a in [('original',mat[:,:old['k']]),('noise',mat[:,old['k']:])]:
            a=a.astype('float64')
            std=a.std(axis=0)
            z=np.sort((a-a.mean(axis=0))/std,axis=0)
            grid=np.arange(1,len(z)+1)[:,None]/len(z)
            cdf=ndtr(z)
            ks=np.maximum((grid-cdf).max(0),(cdf-grid+1/len(z)).max(0))
            rows.append(dict(selector_input=label,columns=group,sd_median=float(np.median(std)),
                             abs_skew_median=float(np.median(np.abs(skew(a,axis=0)))),
                             excess_kurtosis_median=float(np.median(kurtosis(a,axis=0))),
                             standardized_ks_median=float(np.median(ks))))
    write_csv(OUT/'gesture-shape.csv',rows)


def figure():
    fig,ax=plt.subplots(2,4,figsize=(15.2,6.5),sharex=True,layout='constrained')
    settings=[
        ('Eye Movements', 'eye', [('original',DEFAULT,'Drop off / ADMM on'),
          ('original','drop_off_admm_off','Drop off / ADMM off'),
          ('original','drop_on_admm_on','Drop on / ADMM on'),
          ('original','drop_on_admm_off','Drop on / ADMM off')]),
        ('Gesture','gesture',[('original',DEFAULT,'Benchmark input'),('standard',DEFAULT,'Internal scaling')]),
        ('Helena','helena',[('original',DEFAULT,'Benchmark input')]),
        ('Jannis','jannis',[('original',DEFAULT,'Benchmark input')])]
    colors=['#254f82','#b45a37','#398374','#956f9e']
    for j,(label,ds,variants) in enumerate(settings):
        for (prep,arm,name),color in zip(variants,colors):
            with np.load(OUT/ds/prep/arm/'trace.npz') as z:
                x=z['step']/1000
                k=z['selected'].shape[1]
                orig=(z['selected']<k).sum(1)
                best=int(np.argmin(z['val_loss']))
                for i,ys in enumerate((z['val_loss'],orig)):
                    ax[i,j].plot(x,ys,color=color,label=name,lw=1.8)
                    if arm==DEFAULT:
                        ax[i,j].scatter(x[best],ys[best],color=color,s=28,zorder=3)
        ax[0,j].set_title(label)
        ax[0,j].legend(fontsize=8,frameon=False)
        ax[1,j].set_ylim(-.8,k+1)
        ax[1,j].set_xlabel('Label-training steps (thousands)')
        for row in ax[:,j]:
            row.set_xticks([0,1.5,3,4.5,6,7.5,9])
            row.axvline(3,color='#777777',ls='--',lw=.8)
            row.grid(axis='y',alpha=.17)
            row.spines[['top','right']].set_visible(False)
    ax[0,0].set_ylabel('Selector validation MSE')
    ax[1,0].set_ylabel('Original columns selected')
    fig.savefig(OUT/'checkpoints.png',dpi=170)
    fig.savefig(OUT/'checkpoints.svg')
    plt.close(fig)


def post_results(ds,prep):
    path=OUT/ds/prep/DEFAULT
    with np.load(mc.OUT/ds/'split.npz') as z:
        y=z['labels'][z['test']]
    lock=mc.read(path/'post-admm-selection.json')
    with np.load(path/'trace.npz') as z:
        idx=np.flatnonzero(z['step']>=3250)
        j=idx[np.argmin(z['val_loss'][idx])]
        assert lock['step']==z['step'][j] and lock['selected']==z['selected'][j].tolist()
    with np.load(path/'post-admm-predictions.npz') as new, np.load(path/'predictions.npz') as old:
        return dict(dataset=ds,preprocessing=prep,step=lock['step'],original=lock['original'],
                    correct=int((new['test']==y).sum()),n=len(y),accuracy=float((new['test']==y).mean()),
                    **pair(old['terminal_test'],new['test'],y))


def canonical_results(ds,prep):
    path=OUT/ds/prep/DEFAULT
    with np.load(mc.OUT/ds/'split.npz') as z:
        y=z['labels'][z['test']]
    rows=[]
    with np.load(path/'canonical.npz') as z, np.load(path/'trace.npz') as tr:
        lock=mc.read(path/'post-admm-selection.json')
        k=tr['selected'].shape[1]
        sets={'terminal':tr['selected'][-1], 'minimum':tr['selected'][np.argmin(tr['val_loss'])],
              'post_admm':lock['selected'], 'original_columns':np.arange(k)}
        for arm,cols in sets.items():
            np.testing.assert_array_equal(z[arm+'_cols'],np.sort(cols))
            pred=z[arm+'_test']
            rows.append(dict(dataset=ds,preprocessing=prep,which=arm,accuracy=float((pred==y).mean()),
                             **pair(z['terminal_test'],pred,y)))
            for other in sets:
                if np.array_equal(z[other+'_cols'],z[arm+'_cols']):
                    np.testing.assert_array_equal(z[other+'_test'],pred)
    return rows


if __name__=='__main__':
    rows,pairs,post,canonical=[],[],[],[]
    for ds,prep in [('eye','original'),('gesture','original'),('gesture','standard'),
                    ('helena','original'),('jannis','original')]:
        r,p=verify_family(ds,prep)
        rows.extend(r)
        pairs.extend(p)
        post.append(post_results(ds,prep))
        if ds in ('eye','gesture'):
            canonical.extend(canonical_results(ds,prep))
    write_csv(OUT/'results.csv',rows)
    write_csv(OUT/'paired.csv',pairs)
    write_csv(OUT/'post-admm.csv',post)
    write_csv(OUT/'canonical.csv',canonical)
    gate_diagnostic()
    shapes()
    figure()
    print('Checked all eight training trajectories, locked checkpoints, ranks and paired predictions.')
