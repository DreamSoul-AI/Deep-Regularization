"""Recompute all endpoint comparisons using immutable predictions, no GPU or training."""
import argparse
import csv
from pathlib import Path

import torch
import numpy as np
from . import ssl_label_grid as g
from . import report_few_noise_ssl as old
from .report_ssl_two_columns import require
from .report_consistency_two_columns import count_row
from .report_softmatch_two_columns import near
from .prepare_ssl_label_grid import OLD

s = g.s
TASKS = s.TASKS
METHODS = g.METHODS


def collect(folder, prior):
    meta = old.read(folder/'complete.json')
    require(meta['manifest']==g.MANIFEST and meta['train']==s.sha(Path(g.__file__)) and
            meta['kernel']==s.sha(Path(g.few.__file__)) and meta['model']==s.sha(Path(s.__file__))
            and tuple(meta['arms'])==METHODS and meta['conditions']==[list(p) for p in g.NEW],
            'Final protocol changed')
    redacted={(r['name'],r['k']):r for r in g.inputs(s.SHARED.resolve())}
    index={(r['name'],r['k'],r['d']):r for r in meta['records']}
    require(len(index)==len(meta['records'])==1404,'Missing or repeated new case')
    earlier,_,_=old.collect(prior)
    rows=[dict(r,source='previous') for r in earlier if r['method'] in METHODS]
    require(len(rows)==972,'Missing previous case')
    audits=[]
    original={(r['name'],r['k'],r['noise']+2):r for r in old.read(prior/'complete.json')['records']}
    for c,xy,y,split in s.all_inputs():
        name,t,seed,fold=[c[z] for z in ('name','task','seed','fold')]
        test=split['test']
        nb=near(t,xy[test])
        base=s.case_seed(c)
        ordered=np.random.default_rng(base).permutation(split['train'])
        init,draws,rand={},{},set()
        with np.load(s.ORIGINAL/'cases'/(name+'.npz'),allow_pickle=False) as a:
            x=a['x'][:,:128].copy()
        for k in g.BUDGETS:
            li,ui=ordered[:k],ordered[k:]
            inputs=redacted[name,k]
            require(inputs['source']==c['sha256'] and inputs['seed']==base and
                    inputs['labeled']==s.fingerprint(li) and inputs['hidden']==s.fingerprint(ui),name)
            with np.load(s.SHARED/g.INPUTS/inputs['file'],allow_pickle=False) as a:
                for key,expected in [('x',x[li]),('aux',x[ui]),('y',y[li]),('test',x[test])]:
                    require(np.array_equal(a[key],expected),name+' '+key)
            single=int(len(np.unique(y[li]))==1)
            audits.append(dict(task=t,seed=seed,fold=fold,k=k,unlabeled=len(ui),positive=int(y[li].sum()),
                               single=single,near_labels=int(near(t,xy[ordered])[:k].sum()),sha=inputs['sha']))
            for d in g.WIDTHS:
                if (k,d)==(70,2):
                    continue
                r=(original if (k,d) in OLD else index)[name,k,d]
                tr=r['trace']
                require(init.setdefault(d,tr['init'])==tr['init'] and
                        draws.setdefault(k,(tr['labeled'],tr['hidden']))==(tr['labeled'],tr['hidden']),
                        name+' initialization or draws')
                rand.add(tr['random_xy'])
                if (k,d) in OLD:
                    continue
                file=folder/r['result']
                require(all(r[key]==v for key,v in inputs.items()) and r['output']==s.sha(file),name+' inputs')
                with np.load(file,allow_pickle=False) as data:
                    z=data['logits']
                    ls=data['losses']
                    require(z.shape==(3,len(test),2) and ls.shape==(1200,7) and np.isfinite(ls).all()
                            and np.ptp(ls[0,:3])<1e-6 and np.all(np.ptp(ls[:,:3],axis=0)>0)
                            and np.all((ls[:,5:]>=0)&(ls[:,5:]<=1)),name+' step trace')
                pred=dict(zip(METHODS,z,strict=True))
                for arm in METHODS:
                    metrics=count_row(t,seed,fold,y[test],pred,arm,nb)
                    rows.append(dict(k=k,noise=d-2,d=d,**metrics,single=single,vat_fallback='',source='new'))
        require(len(rand)==1 and len(init)==len(g.WIDTHS),'Width pairing')
        for d,h in init.items():
            require(s.fingerprint(torch.nn.utils.parameters_to_vector(g.initial(base,d)).numpy())==h,'Init')
    require(len(rows)==len({(r['task'],r['k'],r['d'],r['method'],r['seed'],r['fold']) for r in rows})==5184,
            'All 48 conditions expected per task')
    rows.sort(key=lambda r:(r['task'],r['k'],r['d'],METHODS.index(r['method']),r['seed'],r['fold']))
    return rows,audits


def summary(rows):
    table=[]
    for task in TASKS:
        for k in g.BUDGETS:
            for d in g.WIDTHS:
                sub=[r for r in rows if (r['task'],r['k'],r['d'])==(task,k,d)]
                ref=[r for r in sub if r['method']=='plain']
                for arm in METHODS:
                    part=[r for r in sub if r['method']==arm]
                    a=old.calc(part,ref)
                    del a['vat_fallback_pct']
                    a['nll_diff']=a['nll']-float(np.mean([r['nll'] for r in ref]))
                    a['both_classes']=sum(1-r['single'] for r in part)
                    table.append(dict(task=task,k=k,d=d,method=arm,**a))
    return table


def stats(table):
    for t in TASKS:
        for arm in METHODS[1:]:
            for sub,keep in [('all',lambda r:True),('new',lambda r:(r['k'],r['d']) not in OLD),
                             ('k<=10',lambda r:r['k']<=10),('wide',lambda r:r['d']>=32)]:
                a=[r for r in table if r['method']==arm and r['task']==t and keep(r)]
                def avg(key):
                    return round(float(np.mean([r[key] for r in a])),3)
                print(t,arm,sub,len(a),'avg gain',avg('gain_pp'),'two classes',avg('gain_both_classes_pp'),
                      'boundary delta/288',avg('near_gain'),'pass',sum(r['meets_rule'] for r in a))
    for r in table:
        if r['meets_rule']:
            print('pass',r['task'],r['k'],r['d'],r['method'],
                  [round(r[q],3) for q in ('accuracy','gain_pp','seed0','seed1','seed2','nll_diff','near_gain','gain_both_classes_pp')])
    for t in TASKS:
        print(t,'class coverage', [r['both_classes'] for r in table if r['task']==t and r['method']=='plain' and r['d']==2])
        for k in g.BUDGETS:
            print(k,' '.join(f"{r['accuracy']:.1f}" for r in table if r['task']==t and r['method']=='plain' and r['k']==k))


def draw(table, font, path):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt, font_manager
    from matplotlib.patches import Rectangle
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),
                         'axes.unicode_minus':False})
    fig, axs = plt.subplots(2,3,figsize=(14,8.6))
    fig.subplots_adjust(left=.081,right=.983,top=.816,bottom=.097,hspace=.34,wspace=.17)
    fig.text(.042,.935,'标签减少、输入维度上升，半监督还能带来多少提升？',fontsize=19,color='#142f46')
    fig.text(.042,.888,'每行是带标签样本数，每列是总维度。左图为普通监督准确率（%），中、右图为相对监督增益（百分点）。',
             fontsize=11.5,color='#354b61')
    for i,t in enumerate(TASKS):
        for j,m in enumerate(METHODS):
            ax=axs[i,j]
            ax.set_xlim(0,6)
            ax.set_ylim(8,0)
            ax.set_xticks(np.arange(6)+.5,g.WIDTHS)
            ax.set_yticks(np.arange(8)+.5,g.BUDGETS)
            ax.xaxis.tick_top()
            ax.tick_params(length=0,labelsize=10,colors='#28485b')
            ax.spines[:].set_visible(False)
            title=('Ring' if i==0 else 'XOR')+'    '+['普通监督','FixMatch','SoftMatch'][j]
            ax.set_title(title,fontsize=13,loc='left',pad=10,color='#162e45')
            for row,k in enumerate(g.BUDGETS):
                for col,d in enumerate(g.WIDTHS):
                    r, = [r for r in table if (r['task'],r['method'],r['k'],r['d'])==(t,m,k,d)]
                    v = r['gain_pp'] if j else r['accuracy']
                    if j:
                        color = '#007f73' if v>0 else '#be462b'
                        alpha = min(.88, .035 + abs(v)*.36)
                        label = f'{v:+.1f}' if abs(v)>=.05 else '0.0'
                    else:
                        color = '#185e93'
                        alpha = max(.08,min(.9, .08+(v-50)*.019))
                        label = f'{v:.1f}'
                    ax.add_patch(Rectangle((col+.01,row+.015),.98,.97,facecolor=color,alpha=alpha))
                    ax.text(col+.5,row+.5,label,ha='center',va='center',fontsize=10.5,
                            color='white' if alpha>.55 else '#102b41')
    fig.text(.045,.038,'每格 3 个数据 seed × 6 Fold。绿色表示准确率上升，橙色表示下降。仅前两列与类别有关，其他列为原始无关列。',
             color='#425966',fontsize=11)
    with path.open('xb') as out:
        fig.savefig(out,format='png',dpi=110)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--prior',type=Path,required=True)
    p.add_argument('--output',type=Path)
    p.add_argument('--font',type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    rows,audits=collect(args.run,args.prior)
    table=summary(rows)
    stats(table)
    if args.output:
        if args.font:
            draw(table,args.font,args.output/'final-grid.png')
        for r in rows:
            del r['vat_fallback']
        for name,values in [('summary',table),('folds',rows),('coverage',audits)]:
            with (args.output/f'final-grid-{name}.csv').open('x',encoding='utf-8',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(values[0]))
                writer.writeheader()
                writer.writerows(values)


if __name__=='__main__':
    main()
