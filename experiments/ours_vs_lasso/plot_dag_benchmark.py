"""Plot the published DAG benchmark table beside the saved current-method ranks."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
if __package__:
    from .neural_baselines import REFERENCE_METHODS
else:
    from neural_baselines import REFERENCE_METHODS

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / 'docs/ours-vs-lasso/current-dropout'
DEST = DOC / 'dag-benchmark'
REV = '555ba11e8872bd6618cd721bd3b08f7128db9e6b'
TABLE = 'Feature-Selection-Benchmark/tables/table-dag-1000.tex'
OURS = 'Ours + dropout'
FEATURED = {'LassoNet': ('#696c72','s','--'), 'CancelOut (softmax)': ('#85919b','D',':'),
            'CancelOut (sigmoid)': ('#454f58','^','-.'), OURS: ('#006657','o','-')}


def benchmark_table():
    raw = subprocess.check_output(['git','show',f'{REV}:{TABLE}'], cwd=ROOT)
    methods = {}
    for line in raw.decode().splitlines():
        values = [v.strip() for v in line.split('&')]
        if len(values) == 7 and values[1].replace('.','',1).isdigit():
            name = values[0].replace(r'$\times$', '×')
            assert name not in methods
            methods[name] = [float(v) for v in values[1:5]]
    assert len(methods) == 21 and set(FEATURED) - {OURS} <= methods.keys()
    return methods, hashlib.sha256(raw).hexdigest()


def from_checkpoints(arm='on'):
    import torch
    torch.set_num_threads(1)
    records = [json.loads(s) for s in (DOC/'results.jsonl').read_bytes().splitlines()]
    folds = []
    for row in records:
        if (row['task'], row['arm']) != ('dag',arm):
            continue
        path = ROOT / row['checkpoint']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row['checkpoint_sha256']
        payload = torch.load(path,map_location='cpu',weights_only=True)
        assert payload['arm']==arm and payload['identity']==row['case_sha256']
        state = payload['state']
        weights = state['model']
        scores = (weights['gate'] * torch.cat([weights['linear.weight'], weights['square_weight']]).norm(dim=0)).abs()
        assert torch.equal(scores,state['scores']) and torch.isfinite(scores).all()
        order = torch.argsort(scores,descending=True,stable=True)
        entry = dict(fold=row['fold'],checkpoint_sha256=row['checkpoint_sha256'], hits=[])
        for key in ('chain','chain_fork'):
            stored = row['metrics'][key]
            k = stored['k']
            assert k == (7 if key == 'chain' else 81)
            assert order[:k].tolist()==stored['selected']
            for budget in (k,2*k):
                assert scores[order[budget-1]]>scores[order[budget]]>=0
                entry['hits'].append(len(set(order[:budget].tolist()) & set(stored['truth'])))
            assert entry['hits'][-2] == stored['hits']
        folds.append(entry)
    assert sorted(r['fold'] for r in folds)==list(range(6))
    return folds


def checked_means(folds):
    return [100 * sum(r['hits'][i] for r in folds)/(6*k) for i,k in enumerate([7,7,81,81])]


def plot(data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    methods = data['benchmark_percent']
    own = checked_means(data['current_folds'])
    fig, axes = plt.subplots(1,2,figsize=(9.4,4.5),sharey=True)
    fig.subplots_adjust(left=.085,right=.97,top=.77,bottom=.23,wspace=.13)
    fig.text(.085,.94,'DAG feature recovery as the selection budget doubles',
             fontsize=17,weight='bold',color='#172c36')
    fig.text(.085,.875,'1,000 samples   /   2,000 features   /   six-fold mean recall',fontsize=10.5,color='#435760')
    for index,(ax,title,k) in enumerate(zip(axes,['Chain','Chain + fork'],[7,81])):
        sl = slice(2*index,2*index+2)
        for name,values in methods.items():
            if name not in FEATURED:
                ref = name in REFERENCE_METHODS.values()
                ax.plot([0,1],values[sl],color='#939ea9' if ref else '#c3cbd0',
                        ls='--' if ref else '-',linewidth=1,marker='.',markersize=5,zorder=1)
        for name,(color,marker,style) in FEATURED.items():
            ys = own[sl] if name==OURS else methods[name][sl]
            ax.plot([0,1],ys,label=name,color=color,linestyle=style,marker=marker,
                    linewidth=2.9 if name==OURS else 1.7,markersize=8 if name==OURS else 5,zorder=4)
        for x,value in enumerate(own[sl]):
            ax.annotate(f'{value:.1f}%',(x,value),xytext=((-7 if x==0 else 7),5),
                        textcoords='offset points',ha='right' if x==0 else 'left',fontsize=9,
                        weight='bold',color=FEATURED[OURS][0])
        ax.set_title(title,loc='left',fontweight='bold',fontsize=12)
        ax.set(xlim=(-.28,1.28),ylim=(-1,46),xticks=[0,1],xticklabels=[f'Top {k}',f'Top {2*k}'],
               yticks=[0,10,20,30,40])
        ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
        ax.grid(axis='y',color='#e5eaed')
        ax.spines[['top','right','left']].set_visible(False)
        ax.spines['bottom'].set_color('#bdc9ce')
        ax.tick_params(length=0,pad=5)
    axes[0].set_ylabel('Labeled features recovered')
    handles = [Line2D([],[],color=c,marker=m,ls=s,linewidth=2,label=name)
               for name,(c,m,s) in reversed(list(FEATURED.items()))]
    handles.append(Line2D([],[],color='#b5bfc6',label='Other 13 neural baselines'))
    handles.append(Line2D([],[],color='#939ea9',ls='--',label='5 non-NN references'))
    fig.legend(handles=handles,ncol=3,loc='lower center',bbox_to_anchor=(.5,.065),
               frameon=False,fontsize=8,columnspacing=1.4)
    fig.text(.085,.044,'Published benchmark values; preprocessing and feature permutations differ from ours.',
             fontsize=9,color='#45575e')
    fig.savefig(DEST/'dag-recovery.png',dpi=190,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh',action='store_true',help='Read the original Git table and the paired local checkpoints')
    args=parser.parse_args()
    path=DEST/'plot-data.json'
    if args.refresh:
        DEST.mkdir(exist_ok=True)
        methods,table_sha = benchmark_table()
        data=dict(benchmark_commit=REV,benchmark_table=TABLE,benchmark_sha256=table_sha,
                  columns=['chain_top7','chain_top14','chain_fork_top81','chain_fork_top162'],
                  benchmark_percent=methods,current_folds=from_checkpoints(),off_folds=from_checkpoints('off'))
        path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    data=json.loads(path.read_bytes())
    plot(data)
    print('Current method (%):',checked_means(data['current_folds']))
