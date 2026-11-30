"""Four synthetic tasks: verified current dropout scores and original benchmark curves."""
import csv
import io
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT/'docs/ours-vs-lasso/current-dropout'
HIST = ROOT/'docs/research/20260920-xor-ring-thread/sources/fefedf0d9c39bbd7f591.json'
REV = '555ba11e8872bd6618cd721bd3b08f7128db9e6b'
TASKS = {'xor':'XOR', 'ring':'Ring', 'ring+xor':'Ring + XOR', 'ring+xor+sum':'Ring + XOR + Sum'}
DIMS = [128,256,512,1024,2048]
STYLES = {'rf':('Random Forest','#b75b1a','^','--'), 'treeshap':('TreeSHAP','#2471a3','d',':'),
          'lassonet':('LassoNet','#85589a','s','--'), 'on':('Ours + dropout','#00745c','o','-')}


def points():
    old = json.loads(HIST.read_bytes())['plot_rows']
    current = json.loads((DOC/'summary.json').read_bytes())
    rows = [json.loads(s) for s in (DOC/'results.jsonl').read_bytes().splitlines()]
    values = {}
    sources = set()
    for task in TASKS:
        for method in ('rf','lassonet','treeshap'):
            source = f'Feature-Selection-Benchmark/results/{method}-{task}-1000.txt'
            raw = subprocess.check_output(['git','show',REV+':'+source],cwd=ROOT).decode()
            records = {r['Dataset']:r for r in csv.DictReader(io.StringIO(raw),delimiter='\t')}
            sources.add(source)
            for dim in DIMS:
                r, = [r for r in old if r['task']==task.replace('+','_') and r['method']==method and r['p']==dim]
                row_id = f'{task}_{dim}_1000'
                assert r['source_file']==source and r['source_row']==row_id and r['source_column'].endswith('_bestK')
                v = float(records[row_id][r['source_column']])
                assert abs(r['recall']-v)<1e-12
                values[task,method,dim] = v
        for dim in (128,512):
            summary, = [r for r in current['table'] if r['dimension']==dim and r['task']==task]
            folds = [r for r in rows if (r['dimension'],r['arm'],r['task'])==(dim,'on',task)]
            assert sorted(r['fold'] for r in folds)==list(range(6))
            k = summary['k']
            hits = sum(len(set(r['metrics']['support']['selected']) & set(r['metrics']['support']['truth'])) for r in folds)
            v = hits/(6*k)
            assert abs(summary['recall']['on']-v)<1e-12
            values[task,'on',dim] = v
    assert len(values)==68 and len(sources)==12
    return values


def draw(values, path):
    fig, axes = plt.subplots(2,2,figsize=(10.3,6.85),sharex=True,sharey=True)
    fig.subplots_adjust(left=.083,right=.975,top=.82,bottom=.215,hspace=.35,wspace=.16)
    fig.text(.083,.944,'Feature recovery across input dimensions',size=19,weight='bold',color='#192f3a')
    fig.text(.083,.89,'1,000 samples per task   /   Six-fold mean recall at the true feature count',size=11,color='#405564')
    for (task,title),ax in zip(TASKS.items(),axes.flat):
        for method,(label,color,marker,style) in STYLES.items():
            ds = [p for p in DIMS if (task,method,p) in values]
            current = method == 'on'
            ax.plot(ds,[100*values[task,method,p] for p in ds],color=color,ls=style,
                    marker=marker,ms=9 if current else 5,lw=2.8 if method=='on' else 1.6,
                    markerfacecolor='none' if current else color,markeredgewidth=2 if current else 1,
                    zorder=4 if current else 2)
        ax.set_xscale('log',base=2)
        ax.set(xticks=DIMS,xticklabels=DIMS,xlim=(110,2420),ylim=(-6,106),yticks=[0,25,50,75,100])
        ax.tick_params(length=0,pad=5,labelbottom=True)
        ax.grid(axis='y',color='#e0e6e9')
        ax.set_axisbelow(True)
        ax.spines[['top','left','right']].set_visible(False)
        ax.spines['bottom'].set_color('#aebbc3')
        ax.set_title(f'{title}   ·   Top {dict(xor=2,ring=2).get(task,4 if task=="ring+xor" else 6)}',
                     loc='left',size=12,weight='bold',color='#233842')
    for ax in axes[:,0]:
        ax.set_ylabel('Recovery (%)')
    fig.text(.535,.135,'Input dimensions',ha='center',fontsize=10)
    handles = [Line2D([],[],label=STYLES[m][0],color=STYLES[m][1],marker=STYLES[m][2],ls=STYLES[m][3],
                      markerfacecolor='none' if m=='on' else STYLES[m][1],lw=2)
               for m in ('on','rf','lassonet','treeshap')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.062),ncol=4,frameon=False,fontsize=9)
    fig.text(.083,.035,'Markers show measured dimensions. Ours: 128 and 512 only. External curves: historical benchmark runs.',
             size=9,color='#405564')
    fig.savefig(path,dpi=170,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    dest = DOC/'dimension-benchmark'
    dest.mkdir(exist_ok=True)
    values = points()
    draw(values,dest/'dimension-recovery.png')
    data = [dict(task=t,method=m,dimension=d,recall=v) for (t,m,d),v in sorted(values.items())]
    (dest/'points.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
