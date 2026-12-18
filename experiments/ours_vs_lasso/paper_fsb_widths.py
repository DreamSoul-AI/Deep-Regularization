"""Recompute Table 1 using frozen records and closed FSB extensions only."""
from pathlib import Path
from collections import defaultdict
from fractions import Fraction
from statistics import mean, stdev
import argparse
import csv
import io
import json
import numpy as np
import fsb_panel as p
from report_fsb_baselines import ARCHIVE_SHA, score

PAPER=p.ROOT/'docs/ours-vs-lasso/paper'
OUT=p.ROOT/'results/analyses/fsb_widths_20261217'
OLD=OUT.parent/'fsb_baselines_20261216'
METHODS={
    'mi':'Mutual information','mrmr':'mRMR','relief':'Relief','rf':'Random forest','treeshap':'TreeSHAP',
    'Deconvolution':'Deconvolution','DeepLift':'DeepLift','FeatureAblation':'Feature ablation',
    'FeaturePermutation':'Feature permutation','GuidedBackprop':'Guided backprop.',
    'IG_noMul':'Integrated gradients','InputXGradient':r'Input $\times$ gradient','Saliency':'Saliency',
    'ShapleyValueSampling':'Shapley sampling','SmoothGrad':'SmoothGrad','cae':'Concrete AE (labels)',
    'canceloutsigmoid':'CancelOut (sigmoid)','canceloutsoftmax':'CancelOut (softmax)',
    'deeppink':'DeepPINK','fsnet':'FsNet','lassonet':'LassoNet','flex':'Local LassoFlexNet',
    'MM-S':'MarkerMap supervised','MarkerMap':'MarkerMap joint','MM-U':'MarkerMap reconstr.',
    'GlobalGate':'GlobalGate','ConcreteVAE':'ConcreteVAE','CAE-linear':'Linear CAE (reconstr.)',
    'CGDFS':'CGDFS','chosen':r'\textbf{Flow (ours)}'}
LABELS={'MM-S','MarkerMap','CGDFS','chosen'}
ADDED=list(METHODS)[22:]
# Presentation order only. METHODS and ADDED also determine the audit order.
RECOVERY_GROUPS=(
    ('Filter', ('mi','mrmr','relief')),
    ('Tree', ('rf','treeshap')),
    ('Attribution', ('Deconvolution','DeepLift','GuidedBackprop','IG_noMul',
                     'InputXGradient','Saliency','SmoothGrad','FeatureAblation',
                     'FeaturePermutation','ShapleyValueSampling')),
    ('Knockoff', ('deeppink',)),
    ('Sparse skip', ('lassonet','flex')),
    ('Input layer', ('canceloutsigmoid','canceloutsoftmax','MM-S','cae','fsnet','CAE-linear')),
    ('Generative', ('MarkerMap','MM-U','GlobalGate','ConcreteVAE','CGDFS','chosen')),
)
# Targets used by the selector, independent of the presentation family.
TARGETS={
    'mi':'Y','mrmr':'Y','relief':'Y','rf':'Y','treeshap':'Y','Deconvolution':'Y',
    'DeepLift':'Y','FeatureAblation':'Y','FeaturePermutation':'Y','GuidedBackprop':'Y',
    'IG_noMul':'Y','InputXGradient':'Y','Saliency':'Y','ShapleyValueSampling':'Y','SmoothGrad':'Y',
    'cae':'Y','canceloutsigmoid':'Y','canceloutsoftmax':'Y','deeppink':'Y','fsnet':'X,Y',
    'lassonet':'Y','flex':'Y','MM-S':'Y','MarkerMap':'X,Y','MM-U':'X','GlobalGate':'X',
    'ConcreteVAE':'X','CAE-linear':'X','CGDFS':'M,Y','chosen':r'X\to Y',
}
CELLS=[(t,d) for t in p.TASKS for d in p.WIDTHS]
DASH=r'\textemdash{}'


def extension(method,d,panel,locks):
    key=f'fsb_{method}_{d}_20261217'
    root=p.STUDIES/key
    if not (root/'done.json').exists():
        return
    spec,start,done=[p.read(root/(f+'.json')) for f in ('design','start','done')]
    assert p.sha(root/'design.json')==start['design']
    assert done['codes']==[0]*spec['workers'] and 0<done['end']-start['time']<=spec['seconds']
    assert all(p.sha(p.ROOT/k)==h for k,h in spec['sources'].items())
    assert spec['inputs']=={n:r for n,r in panel.items() if r['info']['d']==d}
    ref=p.read(p.STUDIES/f'fsb_{method}_20261216/design.json')
    for k in ('versions','revision','upstream','configs'):
        assert spec.get(k)==ref.get(k)
    groups=spec.get('groups',{n:[n] for n in spec['inputs']})
    assert sorted(sum(groups.values(),[]))==sorted(spec['inputs'])
    assert len(groups)==(18 if method=='cae' else 24)
    raw=root/'raw'
    assert set(groups)==set(done['records'])
    for ext in ('start','json','npz'):
        assert {a.stem for a in raw.glob('*.'+ext)}==set(groups)
    locks[key]={f:p.sha(root/(f+'.json')) for f in ('design','start','done')}
    for n,names in groups.items():
        f=raw/(n+'.json')
        assert p.sha(f)==done['records'][n]
        a=p.read(f)
        assert p.sha(f.with_suffix('.npz'))==a['sha']
        assert a['input']==panel[n]['sha'] and a['name']==n and n in names
        info=panel[n]['info']
        k=info['k']
        scores=None
        with np.load(f.with_suffix('.npz')) as z:
            idx=z['idx']
            assert idx.tolist()==a['chosen']
            valid=p.subset(idx,info)
            if method=='cae':
                assert a['method']=='CAE-linear' and names==a['names'] and a['seed']==51966
                assert all(panel[t]['info']['k']==k and panel[t]['info']['x']==info['x'] for t in names)
                assert p.sha(f.with_suffix('.csv'))==a['log']
                logits,prob=z['logits'],z['prob']
                assert logits.shape==prob.shape==(k,d) and np.isfinite(logits).all()
                w=np.exp(logits-logits.max(axis=1,keepdims=True))
                assert np.allclose(prob,w/w.sum(axis=1,keepdims=True),rtol=2e-5,atol=2e-7)
                assert np.array_equal(idx,logits.argmax(1))
                status='accepted' if valid else 'duplicate'
                if (np.sum(logits==logits.max(1,keepdims=True),axis=1)>1).any():
                    status='tie'
                assert status==a['status'] and a['threshold']==.998
                assert float(prob.max(1).mean())==a['mean_max'] and a['converged']==(a['mean_max']>=.998)
                l=len(a['trial_starts'])
                assert 1<=l<=5 and a['trial_starts']==[0,300,900,2100,4500][:l]
                assert a['epochs']==300*(2**l-1) and (float(prob.max())>=.998 or l==5)
            else:
                assert a['method']=='CGDFS' and valid and a['status']=='accepted' and names==[n]
                assert z['replicates'].item()==100 and np.isfinite(z['rho']).all() and np.isclose(z['rho'].sum(),1)
                assert np.array_equal(np.sort(np.r_[z['train'],z['val']]),np.arange(info['n']))
                for field,count in [('masks',10),('pool',500)]:
                    masks=z[field]
                    assert masks.shape==(count,d) and np.isin(masks,[0,1]).all() and np.all(masks.sum(1)==k)
                scores=z['scores']
                assert np.array_equal(scores,z['masks'].mean(axis=0))
                assert np.array_equal(idx,np.argsort(-scores,kind='stable')[:k])
        for name in names:
            yield name,a,scores,f.relative_to(p.ROOT).as_posix()


def collect(archive):
    panel=p.panel()
    old=OLD/'folds.csv'
    assert p.sha(archive)==ARCHIVE_SHA and p.sha(old)==p.read(OLD/'verified.json')['files']['folds.csv']
    locks={'archive':ARCHIVE_SHA,'old':p.sha(old)}
    bycase={r['info']['case']:n for n,r in panel.items()}
    truth={}
    data={}
    for r in p.read(archive):
        n=bycase[r['case']]
        m=r['method']
        assert n==f"{r['task']}-{r['d']}-{r['fold']}" and r['k']==p.TASKS[r['task']]
        assert (n,m) not in data and m in METHODS
        t=truth.setdefault(n,r['support'])
        assert t==r['support'] and len(set(t))==r['k']
        assert abs(r['hits']/r['k']-r['recall'])<1e-10
        data[n,m]=dict(status='accepted',top=' '.join(map(str,r['top'])),hits=r['hits'],
                       recall=r['recall'],low=r['low'],high=r['high'],tie='',record='binary-main/folds.json')
    assert len(data)==2760 and len(truth)==120
    with old.open(encoding='utf8') as stream:
        for r in csv.DictReader(stream):
            n,m=r['name'],r['method']
            assert r['case']==panel[n]['info']['case'] and list(map(int,r['truth'].split()))==truth[n]
            if m=='Flow':
                assert data[n,'chosen']['hits']==int(r['hits'])
                continue
            assert m in ADDED and (n,m) not in data
            if r['status']=='accepted':
                assert score(list(map(int,r['top'].split())),truth[n])['hits']==int(r['hits'])
            data[n,m]={k:r[k] for k in ['status','top','hits','recall','low','high','tie','record']}
    assert len(data)==3408
    for d in p.WIDTHS[1:]:
        for key in ('cae','cgdfs'):
            for n,a,scores,path in extension(key,d,panel,locks):
                m=a['method']
                assert (n,m) not in data
                row=dict(status=a['status'],top=' '.join(map(str,a['chosen'])),record=path)
                if a['status']=='accepted':
                    row.update(score(a['chosen'],truth[n],scores))
                data[n,m]=row
    for n,r in panel.items():
        info=r['info']
        for m in METHODS:
            if (n,m) not in data:
                assert m in ('CAE-linear','CGDFS') and info['d']!=128
                data[n,m]=dict(status='pending')
            row=data[n,m]
            row.update({k:info[k] for k in ('name','case','task','d','k','fold')})
            row.update(method=m,truth=' '.join(map(str,truth[n])))
            if row['status']=='accepted':
                assert int(row['hits'])/info['k']==float(row['recall'])
            else:
                assert row.get('hits','')==''
    assert len(data)==3600
    return data,locks


def table(data):
    groups=defaultdict(list)
    for (name,m),r in data.items():
        for key in [(r['task'],r['d']),('all',r['d']),('all','all')]:
            groups[key,m].append(r)
    stats={}
    for (key,m),rows in groups.items():
        valid=[r for r in rows if r['status']=='accepted']
        pend=sum(r['status']=='pending' for r in rows)
        vals=[Fraction(int(r['hits']),r['k']) for r in valid]
        stats[key,m]=dict(task=key[0],d=key[1],method=m,planned=len(rows),valid=len(vals),pending=pend,
            failed=len(rows)-len(vals)-pend,mean=mean(vals) if vals else None,
            sd=stdev(vals) if len(vals)>1 else None,exact=sum(a==1 for a in vals),
            low=mean(float(r['low']) for r in valid) if valid else None,
            high=mean(float(r['high']) for r in valid) if valid else None,
            ties=sum(str(r['tie'])=='True' for r in valid),
            paired=mean(float(data[r['name'],'chosen']['recall']) for r in valid) if valid else None)
    ranks={}
    for key in CELLS+[('all',d) for d in p.WIDTHS]+[('all','all')]:
        values={m:stats[key,m]['mean'] for m in METHODS if stats[key,m]['valid']==stats[key,m]['planned']}
        best=sorted(set(values.values()),reverse=True)[:2]
        for m,x in values.items():
            if x in best:
                ranks[key,m]=best.index(x)+1
    def cell(key,m,digits=1):
        r=stats[key,m]
        if r['pending']==r['planned']:
            return DASH
        if r['valid']!=r['planned']:
            count=f"{r['valid']}/{r['planned']}"
            if not r['valid'] or key[0]=='all':
                return count
            return f"{100*float(r['mean']):.{digits}f}"+r'\,{\scriptsize('+count+')}'
        value=f"{100*float(r['mean']):.{digits}f}"
        return {1:r'\textbf{%s}',2:r'\underline{%s}'}.get(ranks.get((key,m)),'%s')%value
    order=[m for _,members in RECOVERY_GROUPS for m in members]
    assert sorted(order)==sorted(METHODS), 'Each method must appear exactly once'
    assert TARGETS.keys()==METHODS.keys()
    assert {m for m in ADDED if 'Y' in TARGETS[m]}==LABELS
    texts={}
    for ix in range(3):
        keys=[('all',d) for d in p.WIDTHS] if ix==2 else CELLS[10*ix:10*(ix+1)]
        header=[r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llc'+'r'*(len(keys)+int(ix!=0))+'@{}}',r'\toprule']
        if ix!=2:
            names=[r'XOR ($k=2$)',r'Ring ($k=2$)',r'Ring+XOR ($k=4$)',r'Ring+XOR+Sum ($k=6$)']
            header += [r'\multicolumn{3}{@{}l}{\textbf{'+('A' if ix==0 else 'B')+r'}} & \multicolumn{5}{c}{'+names[ix*2]+
                       r'} & \multicolumn{5}{c}{'+names[ix*2+1]+'}'+(' &' if ix else '')+r'\\',
                       r'\cmidrule(lr){4-8}\cmidrule(lr){9-13}']
        header+=['Family & Method & Target & '+' & '.join([f'{d:,}' for t,d in keys]+(['Overall'] if ix else []))+r'\\',r'\midrule']
        for group,(name,members) in enumerate(RECOVERY_GROUPS):
            if group:
                header.append(r'\midrule' if 'chosen' in members else r'\addlinespace[2pt]')
            for i,m in enumerate(members):
                if m=='chosen':
                    header.append(r'\addlinespace[2pt]')
                label=r'\textit{'+name+'}' if i==0 else ''
                vals=[cell(key,m,2 if ix==2 else 1) for key in keys]
                if ix:
                    vals.append(cell(('all','all'),m,2))
                header.append(' & '.join([label,METHODS[m],'$'+TARGETS[m]+'$']+vals)+r'\\')
        header += [r'\bottomrule',r'\end{tabular*}']
        texts[['combined-a','combined-b','combined-widths'][ix]]='\n'.join(header)+'\n'
    lines=[r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcrrrrrrr@{}}',r'\toprule',
           r'Selector & Labels & Valid & Failed & Pending & Recall (SD) & Exact & Paired Flow & Tie range\\',r'\midrule']
    for m in ['chosen']+ADDED[:-1]:
        r=stats[('all','all'),m]
        lines.append(' & '.join([METHODS[m], 'Yes' if m in LABELS else 'No',str(r['valid']),str(r['failed']),str(r['pending']),
            f"{100*float(r['mean']):.2f} ({100*r['sd']:.2f})",str(r['exact']),f"{100*r['paired']:.2f}",
            f"{100*r['low']:.2f}--{100*r['high']:.2f}" if r['high']>r['low'] else DASH])+r'\\')
    lines.extend([r'\bottomrule',r'\end{tabular*}'])
    texts['combined-coverage']='\n'.join(lines)+'\n'
    lines=[r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}',r'\toprule',
           r'Selector & Width & Valid & Recall (SD) & Exact & Paired Flow & Tie range\\',r'\midrule']
    for m in ['CAE-linear','CGDFS']:
        if m=='CGDFS':
            lines.append(r'\midrule')
        for d in p.WIDTHS:
            r=stats[('all',d),m]
            vals=[METHODS[m],f'{d:,}']
            if r['pending']:
                vals.extend([DASH]*5)
            elif not r['valid']:
                vals.extend(['0/24']+[DASH]*4)
            else:
                sd=f"{100*r['sd']:.2f}" if r['sd'] is not None else DASH
                vals.extend([f"{r['valid']}/24",f"{100*float(r['mean']):.2f} ({sd})",str(r['exact']),
                             f"{100*r['paired']:.2f}",f"{100*r['low']:.2f}--{100*r['high']:.2f}" if m=='CGDFS' else DASH])
            lines.append(' & '.join(vals)+r'\\')
    lines.extend([r'\bottomrule',r'\end{tabular*}'])
    texts['combined-external']='\n'.join(lines)+'\n'
    sentences=[]
    for m,label in [('CAE-linear','Linear CAE'), ('CGDFS','CGDFS')]:
        r=stats[('all','all'),m]
        summary=(f"{label} recovered {100*float(r['mean']):.2f}\\% of the true columns across "
                 f"{r['valid']} valid folds, compared with {100*r['paired']:.2f}\\% for Flow on the same folds.")
        if m=='CGDFS':
            summary+=f" The CGDFS boundary tied in {r['ties']} folds. Admissible tie orders give {100*r['low']:.2f}--{100*r['high']:.2f}\\% mean recovery."
        sentences.append(summary)
    texts['combined-text']=' '.join(sentences)+'\n'
    return stats,texts,ranks


def dump(rows):
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def build(archive, write=False):
    data,locks=collect(archive)
    stats,texts,ranks=table(data)
    rows=[]
    for (key,m),row in stats.items():
        rows.append(dict(row,mean=float(row['mean']) if row['mean']!=None else None,rank=ranks.get((key,m),''),
                         complete=row['planned']==row['valid']))
    md=['# FSB 追加宽度的 Top-K 恢复结果','',
        '[逐折结果](folds.csv) · [有效折、标准差、并列范围和名次](cells.csv) · [核验清单](verified.json)','',
        '每个宽度含四个任务，每任务六折。表内为有效折平均 Recall@K（%），同折 Flow 只在该方法的有效折上计算。CGDFS 按作者的稳定顺序选列，并列区间遍历边界允许的选法。折间有重叠。未完成整批核验的结果暂不计分。','',
        '| 方法 | 维度 | 有效 | 失败 | 待核验 | Recall@K | 同折 Flow | 并列范围 | 找齐 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m in ('CAE-linear','CGDFS'):
        for d in (*p.WIDTHS,'all'):
            r=stats[('all',d),m]
            cols=[m,str(d),str(r['valid']),str(r['failed']),str(r['pending'])]
            if not r['valid']:
                cols+=['—']*4
            else:
                cols+=[f"{100*float(r['mean']):.2f}",f"{100*r['paired']:.2f}",
                       f"{100*r['low']:.2f}–{100*r['high']:.2f}" if m=='CGDFS' else '—',str(r['exact'])]
            md.append('| '+' | '.join(cols)+' |')
    md+=['','all 行仅汇总已核验的有效折。主表只有在 120 折全部有效时才给 Overall 评分。原有失败折未重跑。','']
    files={OUT/'RESULTS.md':'\n'.join(md),OUT/'folds.csv':dump(list(data.values())),OUT/'cells.csv':dump(rows)}
    files.update({PAPER/'assets'/(n+'.tex'):v for n,v in texts.items()})
    for m in ['CAE-linear','CGDFS','chosen','rf']:
        print(stats[('all','all'),m])
    print('Flow wins including ties',sum(ranks.get((key,'chosen'))==1 for key in CELLS),
          'outright',sum(ranks.get((key,'chosen'))==1 and sum(ranks.get((key,m))==1 for m in METHODS)==1 for key in CELLS))
    if write:
        OUT.mkdir(exist_ok=True)
    for path,content in files.items():
        if write:
            path.write_bytes(content.encode('utf8'))
        assert path.read_bytes()==content.encode('utf8'), path
    locks['files']={path.name:p.sha(path) for path in files}
    locks['script']=p.sha(Path(__file__))
    if write:
        (OUT/'verified.json').write_text(json.dumps(locks,indent=2),encoding='utf8')
    assert locks==p.read(OUT/'verified.json')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('archive',type=Path)
    ap.add_argument('--write',action='store_true')
    args=ap.parse_args()
    build(args.archive,args.write)

