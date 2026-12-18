"""Build manuscript tables and vector panels from the frozen benchmark records."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2] / 'docs/ours-vs-lasso'
ART = ROOT / 'paper/assets'
DIMS = (128, 256, 512, 1024, 2048)
TASKS = ('xor', 'ring', 'ring+xor', 'ring+xor+sum')
RF = ('arcene', 'madelon', 'dexter', 'dorothea', 'gisette', 'har', 'isolet', 'fashion', 'mnist')
MC = ('eye', 'gesture', 'helena', 'jannis', 'otto', 'aloi', 'covtype')
GROUPS = [('mi', 'mrmr', 'relief'), ('rf', 'treeshap'),
          ('Deconvolution', 'DeepLift', 'FeatureAblation', 'FeaturePermutation', 'GuidedBackprop',
           'IG_noMul', 'InputXGradient', 'Saliency', 'ShapleyValueSampling', 'SmoothGrad'),
          ('cae', 'canceloutsigmoid', 'canceloutsoftmax', 'deeppink', 'fsnet', 'lassonet', 'flex'),
          ('chosen',)]
METHODS = [m for group in GROUPS for m in group]
LABELS = dict(mi='Mutual information', mrmr='mRMR', relief='Relief', rf='Random forest',
              treeshap='TreeSHAP', IG_noMul='Integrated gradients', InputXGradient=r'Input $\times$ gradient',
              FeatureAblation='Feature ablation', FeaturePermutation='Feature permutation',
              GuidedBackprop='Guided backprop.', ShapleyValueSampling='Shapley sampling',
              cae='Concrete AE', canceloutsigmoid='CancelOut (sigmoid)', canceloutsoftmax='CancelOut (softmax)',
              deeppink='DeepPINK', fsnet='FsNet', lassonet='LassoNet', flex='Local LassoFlexNet',
              chosen=r'\textbf{Flow (Ours)}')
SHORT = ('ARC', 'MAD', 'DEX', 'DOR', 'GIS', 'HAR', 'ISO', 'Fash.', 'MNIST')
REP = ('mi', 'mrmr', 'relief', 'rf', 'treeshap', 'InputXGradient', 'canceloutsigmoid', 'lassonet', 'flex', 'chosen')
FAMILY = {0:'Filter methods', 1:'Tree-based methods', 2:'Neural attribution methods', 3:'Embedded neural selectors'}
END = r'\\'


def read(path):
    return json.loads((ROOT/path).read_text(encoding='utf8'))


def records(path):
    with (ROOT/path).open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def save(stem, lines):
    (ART/(stem+'.tex')).write_text('\n'.join(lines)+'\n', encoding='utf8')


def table(stem, header, rows, *, digits, groups=None, headings=None, within_groups=False, lower=(), references=(), size=r'\small', spacing='4pt', column_groups=(), unranked=()):
    """Mark the two distinct leading values, allowing ties at the input precision."""
    order = list(rows)
    ranked = {}
    for key in order:
        comparable = [k for k in order if k not in references and
                      (not within_groups or groups[k] == groups[key])]
        for j in range(len(header)):
            values = {round(rows[k][j],10) for k in comparable if np.isfinite(rows[k][j])}
            ranked[key,j] = sorted(values, reverse=j not in lower)[:2]
    lines = [r'\begin{center}'+size, r'\setlength{\tabcolsep}{'+spacing+'}',
             r'\begin{tabular}{l'+'r'*len(header)+'}', r'\toprule']
    if column_groups:
        assert sum(width for _,width in column_groups) == len(header)
        lines.append(' & '+' & '.join(r'\multicolumn{'+str(width)+'}{c}{'+name+'}'
                                      for name,width in column_groups)+END)
        start = 2
        rules = []
        for name,width in column_groups:
            if name:
                rules.append(r'\cmidrule(lr){'+f'{start}-{start+width-1}'+'}')
            start += width
        lines.append(''.join(rules))
    lines.extend(['Method & '+' & '.join(header)+END, r'\midrule'])
    for i,key in enumerate(order):
        if i and groups and groups[key] != groups[order[i-1]]:
            if order[i-1] in references:
                lines.append(r'\multispan{'+str(len(header)+1)+r'}\xleaders\hbox{\rule{2pt}{.3pt}\kern2pt}\hfill\cr')
            else:
                lines.append(r'\midrule')
        if headings and (i==0 or groups[key] != groups[order[i-1]]) and groups[key] in headings:
            lines.append(r'\multicolumn{'+str(len(header)+1)+r'}{l}{\itshape '+headings[groups[key]]+'}'+END)
        cells = [LABELS.get(key,key)]
        for j,val in enumerate(rows[key]):
            if not np.isfinite(val):
                cells.append('---')
                continue
            num = f'{val:.{digits[j]}f}'
            rank = round(val,10)
            if j not in unranked and key not in references and rank in ranked[key,j]:
                num = (r'\textbf{' if rank == ranked[key,j][0] else r'\underline{')+num+'}'
            cells.append(num)
        lines.append(' & '.join(cells)+END)
    save(stem, lines+[r'\bottomrule',r'\end{tabular}',r'\end{center}'])


def synthetic(*, write_tables=True):
    values = {}
    for r in read('binary-main/folds.json'):
        case = r['method'], r['task'], r['d']
        fold = r['fold']
        hits = len(set(r['top']).intersection(r['support']))
        assert hits == r['hits'] and r['recall'] == hits/r['k']
        bucket = values.setdefault(case,{})
        assert fold not in bucket
        bucket[fold] = r['recall']*100
    assert len(values)==23*4*5 and all(set(f)==set(range(6)) for f in values.values())
    means = {k:np.mean(list(f.values())) for k,f in values.items()}
    for r in read('binary-main/table1.json')['points']:
        assert np.isclose(means[r['method'],r['task'],r['dimension']],100*r['mean'])
    if not write_tables:
        return values
    groups = {m:i for i,g in enumerate(GROUPS) for m in g}
    by_dim = {m:[np.mean([means[m,t,d] for t in TASKS]) for d in DIMS] for m in REP}
    table('synthetic', [str(d) for d in DIMS]+['Mean'],
          {m:v+[np.mean(v)] for m,v in by_dim.items()}, digits=[2]*6, groups=groups, headings=FAMILY)
    titles = {'xor':r'XOR (\(k=2\))', 'ring':r'Ring (\(k=2\))',
              'ring+xor':r'Ring+XOR (\(k=4\))', 'ring+xor+sum':r'Ring+XOR+Sum (\(k=6\))'}
    for i,pair in enumerate((TASKS[:2],TASKS[2:])):
        columns = [f'{d:,}' for d in DIMS]*2
        blocks = [(titles[t],len(DIMS)) for t in pair]
        rows = {m:[means[m,t,d] for t in pair for d in DIMS] for m in METHODS}
        precision = [1]*len(columns)
        if i == 1:
            columns.append('Overall')
            blocks.append(('',1))
            precision.append(2)
            for m in METHODS:
                rows[m].append(np.mean([means[m,t,d] for t in TASKS for d in DIMS]))
        table('recovery-'+str(i),columns,rows,digits=precision,groups=groups,headings=FAMILY,
              column_groups=blocks,spacing='3pt')
    return values


def plot(folds):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.linewidth':.7})
    # Only markers move horizontally in print space so coincident values remain visible.
    styles = [('chosen','Flow (Ours)','#182f51','o','-',-3.4,True),
              ('rf','Random forest','#ab5600','s','--',-2.0,False),
              ('treeshap','TreeSHAP','#007c63','^','-.',-.7,False),
              ('lassonet','LassoNet','#945086','D',':',.7,False),
              ('mi','Mutual information','#356ca7','v',(0,(4,1,1,1)),2.0,True),
              ('flex','Local LassoFlexNet','#606060','x',(0,(3,3)),3.4,True)]
    highlighted = {method for method, *_ in styles}
    other_methods = [method for method in METHODS if method not in highlighted]
    background = dict(color='#999999', lw=.85, ls=(0, (3, 2.4)))
    handles = []
    for i,task in enumerate(TASKS):
        fig,ax=plt.subplots(figsize=(3.2,1.97))
        fig.subplots_adjust(left=.20,right=.96,top=.95,bottom=.26)
        for method in other_methods:
            means = [np.mean(list(folds[method, task, d].values())) for d in DIMS]
            ax.plot(DIMS, means, zorder=2, **background)
        for m,label,color,marker,line,shift,filled in styles:
            x=np.array([[folds[m,task,d][f] for f in range(6)] for d in DIMS])
            mu=x.mean(axis=1)
            se=x.std(axis=1,ddof=1)/np.sqrt(6)
            ax.fill_between(DIMS,np.maximum(0,mu-se),np.minimum(100,mu+se),color=color,alpha=.10,linewidth=0)
            width=2.7 if m=='chosen' else 2.
            ax.plot(DIMS,mu,color=color,ls=line,lw=width,zorder=4 if m=='chosen' else 3)
            mark=dict(marker=marker,ms=4.6,mfc=color if filled else 'white',mec=color,mew=1)
            ax.plot(DIMS,mu,color=color,ls='none',transform=ax.transData+ScaledTranslation(shift/72,0,fig.dpi_scale_trans),
                    zorder=6,**mark)
            if i==0: handles.append(Line2D([],[],color=color,lw=width,ls=line,label=label,**mark))
        ax.set_xscale('log',base=2)
        ax.set_xticks(DIMS,labels=['128','256','512','1,024','2,048'])
        ax.set_xlim(109,2390)
        ax.set_ylim(-6,106)
        ax.set_yticks([0,25,50,75,100])
        ax.tick_params(length=3,pad=3)
        ax.set_ylabel('Recall at k (%)',labelpad=0)
        ax.set_xlabel('Input dimension',labelpad=2)
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',lw=.5,color='.84')
        fig.savefig(ART/f'curve-{i}.pdf')
        plt.close(fig)
    leg=plt.figure(figsize=(6.25,.78))
    leg.legend(handles=handles,loc='center',bbox_to_anchor=(.5,.66),ncol=3,frameon=False,columnspacing=1.6,handlelength=2.5)
    other_handle = Line2D([], [], label=f'Other baselines ({len(other_methods)})', **background)
    leg.legend(handles=[other_handle], loc='center', bbox_to_anchor=(.5,.18), frameon=False, handlelength=2.5)
    leg.savefig(ART/'curve-legend.pdf')
    plt.close(leg)


def forests():
    group={m:i for i,g in enumerate(GROUPS) for m in g}
    aliases={'Flow':'chosen','LassoFlexNet':'flex'}
    vals={(aliases.get(r['method'],r['method']),r['dataset']):r['score'] for r in read('binary-main/table2.json')
          if r['score'] is not None}
    first=read('multiclass/summary.json')['fsb']
    tuned=read('multiclass/paired/rf_summary.json')
    for r in first:
        ds=r['dataset']
        vals['chosen',ds]=tuned.get(ds,r)['score']
    per_method={}
    for m in METHODS:
        scores=[vals.get((m,d),np.nan) for d in RF]
        ranks=[1+sum(n>s for (method,data),n in vals.items() if data==d) if np.isfinite(s) else np.nan
               for s,d in zip(scores,RF)]
        per_method[m]=[100*s for s in scores]+[100*np.mean(scores),np.mean(ranks)]
        if m=='chosen':
            assert ranks==[13,3,17,2,5,1,2,12,4]
    for stem,methods in [('rf',REP),('rf-all',METHODS)]:
        table(stem,[*SHORT,r'\shortstack{Mean\\score}',r'\shortstack{Mean\\rank}'],{m:per_method[m] for m in methods},
              digits=[3]*10+[2],groups=group,headings=FAMILY,lower=(10,),
              size=r'\small' if stem=='rf-all' else r'\footnotesize',spacing='2pt')
    complete=sorted((v[-1],m) for m,v in per_method.items() if np.isfinite(v[-1]))
    print('Nine-task average ranks',complete)
    print('Flow means',per_method['chosen'][-2:])


def noisy():
    tuned={r['dataset']:r for r in records('multiclass/p0/auto-admm/comparison.csv')}
    baselines={(r['dataset'],r['arm']):float(r['accuracy']) for r in
               records('multiclass/p0/matched-selectors/selector-comparison.csv') if r['head']=='locked'}
    all_cols={r['dataset']:r for r in records('paper/all-columns/results.csv')}
    rows={m:[] for m in ('Original only (oracle)','All columns','mi','rf','flex','chosen')}
    for ds in MC:
        base=all_cols[ds]
        lock=read(f'multiclass/p0/auto-admm/{ds}/lock.json')
        assert int(base['config'])==lock['mlp_config']==int(tuned[ds]['mlp_config'])
        assert int(base['seed'])==lock['mlp_seed'] and base['train_hash']==lock['train_hash']
        with np.load(ROOT/f'paper/all-columns/{ds}.npz') as f, np.load(ROOT/f'multiclass/neurips23/{ds}/split.npz') as sp:
            labels=sp['labels'][sp['test']]
            assert len(labels)==int(base['n']) and sum(f['predictions']==labels)==int(base['correct'])
        controls = []
        for arm in ('mi','rf'):
            folder = ROOT/'paper/classical-controls'/ds/arm
            record = json.loads((folder/'result.json').read_text(encoding='utf8'))
            assert record['train_hash']==lock['train_hash'] and record['config']==lock['mlp_config']
            assert record['k']==lock['k'] and record['seed']==lock['mlp_seed']
            with np.load(folder/'ranking.npz') as ranking, np.load(folder/'predictions.npz') as pred:
                scores = ranking['scores']
                ties = np.random.default_rng(record['selector_seed']).permutation(len(scores))
                np.testing.assert_array_equal(ranking['selected'],np.sort(np.lexsort((ties,-scores))[:record['k']]))
                assert pred['test'].shape==labels.shape and (pred['test']==labels).sum()==record['correct']
            controls.append(record['correct']/len(labels))
        scores=[baselines[ds,'oracle'],int(base['correct'])/int(base['n']),*controls,baselines[ds,'flex'],float(tuned[ds]['after'])]
        for key,score in zip(rows,scores):
            rows[key].append(100*score)
    return {k:v+[np.mean(v)] for k,v in rows.items()}


def higgs():
    sources=read('binary-main/table3.json')['means']
    cases = [f'{kind}-{fraction}' for kind in ('random_feats','corrupted_feats','secondorder_feats')
             for fraction in (50,75)]
    rows = {}
    methods = [('All columns (fixed)','all'),('Univariate F','univariate'),('Lasso','lasso'),
               ('Random forest','rf'),('XGBoost','xgb'),('First-layer Lasso','1L'),
               ('Adaptive group Lasso','AGL'),('LassoNet','LassoNet'),('Attention map','AM'),
               ('Deep Lasso','DeepLasso'),('Local LassoFlexNet','flex'),('Flow (fixed)','flow')]
    for key,method in methods:
        values = []
        for case in cases:
            if method == 'AM' and case.endswith('-75'):
                values.append(np.nan)
                continue
            prefix = f'binary-main/higgs/{case}-'
            record = read(prefix+method+'-mlp.json')
            anchor = read(f'neurips23-higgs/claims/{case}-flow.json')
            assert record['input'] == anchor['train_input_sha256']
            assert record['cfg'] == read(prefix+'flow-mlp.json')['cfg']
            assert [r['model_seed'] for r in record['results']] == [0,1,2]
            assert len(set(record['selected'])) == (anchor['n_inputs'] if method=='all' else 28)
            with np.load(ROOT/(prefix+method+'-mlp.npz')) as fit, np.load(
                    ROOT/f'neurips23-higgs/tuned/{case}/flow/seed0.npz') as ref:
                np.testing.assert_array_equal(fit['ids'],ref['test'])
                np.testing.assert_array_equal(fit['y'],ref['labels'])
                assert fit['logits'].shape == (3,19610)
                scores = [roc_auc_score(fit['y'],v) for v in fit['logits']]
                np.testing.assert_allclose(scores, [r['auroc'] for r in record['results']],atol=2e-6)
            values.append(np.mean(scores))
        rows[key]=values+[np.mean(values)]
    for key,side in [('All columns','all'),('chosen','flow')]:
        values=sources[side]
        rows[key]=values+[np.mean(values)]
    return rows


def write_augmented_panel(stem, columns, sections, column_groups=()):
    """Rank each column at its displayed precision within each comparison group."""
    total = 1+len(columns)
    lines = [r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l*{'+str(len(columns))+r'}{r}@{}}',
             r'\toprule']
    if column_groups:
        assert sum(width for _,width in column_groups) == len(columns)
        lines.append(' & '+' & '.join(r'\multicolumn{'+str(width)+'}{c}{'+name+'}'
                                      for name,width in column_groups)+END)
        start = 2
        for name,width in column_groups:
            if name:
                lines.append(r'\cmidrule(lr){'+f'{start}-{start+width-1}'+'}')
            start += width
    lines.append('Method & '+' & '.join(columns)+END)
    for heading,rows,digits in sections:
        assert len(digits)==len(columns)
        lines.extend([r'\midrule',r'\multicolumn{'+str(total)+r'}{l}{\itshape '+heading+'}'+END])
        leaders = []
        for col,places in enumerate(digits):
            scores = {f'{values[col]:.{places}f}' for name,values in rows.items()
                      if name!='Original only (oracle)' and np.isfinite(values[col])}
            leaders.append(sorted(scores,key=float,reverse=True)[:2])
        for name,values in rows.items():
            cells = [r'\textbf{Flow (Ours)}' if name=='Flow (Ours)' else name]
            for j,(value,places) in enumerate(zip(values,digits,strict=True)):
                if not np.isfinite(value):
                    cells.append('---')
                    continue
                cell = f'{value:.{places}f}'
                if name!='Original only (oracle)' and cell in leaders[j]:
                    style = r'\textbf' if cell==leaders[j][0] else r'\underline'
                    cell = style+'{'+cell+'}'
                cells.append(cell)
            lines.append(' & '.join(cells)+END)
    save(stem,lines+[r'\bottomrule',r'\end{tabular*}'])


def augmented_tables():
    papers = read('binary-main/published.json')
    source = {(r['paper'], r['table'], r['pct'], r['method']): r['values'] for r in papers}
    assert len(source) == len(papers)
    codes = ('EY','GE','HE','JA','OT','AL','CO')
    multiclass_sections, higgs_sections = [], []
    for paper,number,title in [
            ('icml26',7,r'Lui et al.~\cite{lui} (ICML 2026), published MLP, FT-Transformer and end-to-end results'),
            ('neurips23',1,r'Cherepanova et al.~\cite{cherepanova} (NeurIPS 2023), published MLP results')]:
        methods = [m for src,t,pct,m in source if (src,t,pct)==(paper,number,50)]
        if paper=='neurips23':
            methods = [m for m in methods if m.endswith(' + MLP')]
        assert len(methods) == (21 if paper=='icml26' else 10)
        multiclass_rows, higgs_rows = {}, {}
        for method in methods:
            accuracy = [100*source[paper,number,50,method][c] for c in codes]
            multiclass_rows[method] = accuracy+[np.mean(accuracy)]
            conditions = (7,None,None) if paper=='icml26' else (1,2,3)
            scores = [source.get((paper,t,pct,method),{}).get('HI',np.nan)
                      for t in conditions for pct in (50,75)]
            unresolved = [source.get((paper,8,pct,method),{}).get('HI',np.nan) for pct in (50,75)]
            higgs_rows[method] = scores+[np.mean(scores)]+unresolved
        multiclass_sections.append((title,multiclass_rows,[1]*7+[2]))
        higgs_sections.append((title,higgs_rows,[3]*6+[4]+[3]*2))

    local_labels = {'mi':'Mutual information','rf':'Random forest','flex':'Local LassoFlexNet',
                    'chosen':'Flow (Ours)','Flow (fixed)':'Flow (Ours)','All columns (fixed)':'All columns'}
    local_mc = {local_labels.get(k,k):v for k,v in noisy().items()}
    multiclass_sections.append(('Local shared MLP, seed 1',local_mc,[2]*8))
    write_augmented_panel('multi',['Eye','Gesture','Helena','Jannis','Otto','ALOI','Covtype','Mean'],
                          multiclass_sections)

    binary = higgs()
    local_higgs = {local_labels.get(k,k):v+[np.nan]*2 for k,v in binary.items() if k not in ('All columns','chosen')}
    searched = {local_labels.get(k,k):binary[k]+[np.nan]*2 for k in ('All columns','chosen')}
    higgs_sections.extend([('Local fixed MLP, seeds 0--2',local_higgs,[4]*7+[3]*2),
                           ('Local search, 100 validation trials and ten pipeline refits per condition',
                            searched,[4]*7+[3]*2)])
    write_augmented_panel('higgs',[r'50\%',r'75\%']*3+['Mean',r'50\%',r'75\%'],higgs_sections,
                          [('Gaussian',2),('Noisy copies',2),('Products',2),('',1),('Lui et al., Table 8',2)])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figure-only', action='store_true', help='Generate only the Figure 1 panels and legend.')
    args = parser.parse_args()
    ART.mkdir(exist_ok=True)
    plot(synthetic(write_tables=not args.figure_only))
    if not args.figure_only:
        forests()
        augmented_tables()
