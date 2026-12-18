"""Rebuild the FSB paper tables without fitting models.

python -B experiments/ours_vs_lasso/paper_fsb_tables.py PATH_TO_539f7974 [--write]
The default compares all generated TeX bytes with the local manuscript.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import statistics as st
import subprocess
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / 'docs/ours-vs-lasso/paper/assets'
BASE = ROOT / 'results/analyses/fsb_baselines_20261216'
ARCHIVE = '539f79741b4cacfbe11a5ac8a570f89c74b2d1a4'
TASKS = ('xor', 'ring', 'ring+xor', 'ring+xor+sum')
D = (128, 256, 512, 1024, 2048)
ALL = ('Flow', 'MM-S', 'MarkerMap', 'MM-U', 'GlobalGate', 'ConcreteVAE')
LOW = ALL[:2] + ('CGDFS',) + ALL[2:] + ('CAE-linear',)
NAMES = dict(zip(LOW, ('Flow', 'MM supervised', 'CGDFS', 'MM joint',
                       'MM reconstruction', 'GlobalGate', 'ConcreteVAE', 'Linear CAE')))
generated = {}


def read_json(path):
    return json.loads(path.read_bytes())


def verified(folder, name):
    data = (folder/name).read_bytes()
    assert hashlib.sha256(data).hexdigest() == read_json(folder/'verified.json')['files'][name]
    return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))


def row(*cells):
    return ' & '.join(map(str, cells)) + r'\\'


def head(title, n):
    return r'\midrule' + '\n' + r'\multicolumn{' + str(n) + r'}{l}{\itshape ' + title + r'}\\'


def table(headers, body, spec=None, size='small', height=1.12, pad=2.5, superheader=None):
    n = len(headers)
    if spec is None:
        spec = 'l'+'r'*(n-1)
    assert len(spec) == n
    assert all(s.startswith((r'\midrule',r'\addlinespace')) or s.count(' & ')==n-1 for s in body)
    if body and body[0].startswith(r'\midrule'):
        body=[body[0].split('\n',1)[1],*body[1:]]
    return '\n'.join([r'\begin{center}'+f'\\{size}',r'\setlength{\tabcolsep}{'+str(pad)+r'pt}',
        r'\renewcommand{\arraystretch}{'+str(height)+'}',
        r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}'+spec+r'@{}}',r'\toprule',
        *([superheader] if superheader else []),row(*headers),r'\midrule',*body,r'\bottomrule',
        r'\end{tabular*}',r'\end{center}'])


def column_groups(left, groups, right=0):
    """Second-level columns stay in the same order as the source experiment."""
    cells=['']*left
    rules=[]
    first=left+1
    for label,count in groups:
        cells.append(r'\multicolumn{%d}{c}{%s}' % (count,label))
        rules.append(r'\cmidrule(lr){%d-%d}' % (first, first+count-1))
        first+=count
    return row(*cells,*(['']*right))+'\n'+''.join(rules)


def pct(x):
    return f'{x*100:.2f}'


def ms(values):
    return pct(st.mean(values))+r' $\pm$ '+pct(st.stdev(values))


def synth():
    rows = verified(BASE, 'folds.csv')
    assert len(rows)==768
    lookup = {(r['method'],r['name']):r for r in rows}
    assert len(lookup)==len(rows)
    assert all(r['status'] in ('accepted','nonfinite_validation') for r in rows)
    assert all((r['status']=='accepted') == (r['recall']!='') for r in rows)
    for d,methods,label in ((128,LOW,'matched-128'),(None,ALL,'matched-full')):
        panel = {m:{r['name']:r for r in rows if r['method']==m and
                    (d is None or int(r['d'])==d)} for m in methods}
        planned = 24 if d else 120
        assert all(len(group)==planned and group.keys()==panel['Flow'].keys() for group in panel.values())
        ok = {m:sorted(n for n,r in group.items() if r['status']=='accepted') for m,group in panel.items()}
        common = sorted(set.intersection(*(set(x) for x in ok.values())))
        assert len(common)==(22 if d else 27)
        assert set(int(panel['Flow'][n]['d']) for n in common) == ({128} if d else {128,256})
        body = []
        for m in methods:
            def values(method,names,field='recall'):
                return [float(panel[method][n][field]) for n in names]
            names = ok[m]
            val = values(m,names)
            assert all(panel[m][n]['case']==panel['Flow'][n]['case'] and
                       panel[m][n]['truth']==panel['Flow'][n]['truth'] for n in names)
            if m=='CGDFS':
                assert sum(panel[m][n]['tie']=='True' for n in names)==21
                lo,hi=[values(m,names,k) for k in ('low','high')]
                assert sum(a!=b for a,b in zip(lo,hi))==5 and max(hi)<1
                assert [pct(st.mean(a)) for a in [lo,hi]]==['0.69','4.17']
            body.append(row(NAMES[m], 'Yes' if m in ('Flow','MM-S','MarkerMap','CGDFS') else 'No',
                            f'{len(names)}/{planned}', planned-len(names), ms(val), sum(x==1 for x in val),
                            pct(st.mean(values('Flow',names))),pct(st.mean(values(m,common)))))
        generated[label] = table(['Selector','Labels','Valid','Failed','Recall (SD)','Exact','Flow paired',
                                  f'All {len(common)}'],body,spec='lcrrrrrr',height=1.14)
    # Show the width concentration of missing outcomes and a full-panel range.
    body=[]
    for m in ALL:
        group = [r for r in rows if r['method']==m]
        valid = [r for r in group if r['status']=='accepted']
        avail = [sum(int(r['d'])==d for r in valid) for d in D]
        total = sum(float(r['recall']) for r in valid)
        failed = 120-len(valid)
        raw = [float(r['flagged_recall']) for r in group if r['flagged_recall']!='']
        assert len(group)==120 and sum(avail)==len(valid)
        bounds=pct(total/120) if not failed else pct(total/120)+'--'+pct((total+failed)/120)
        body.append(row(NAMES[m],*avail,pct(failed/120),bounds,
                        f'{len(raw)} / {pct(st.mean(raw))}' if raw else '---'))
    generated['validity'] = table(['Selector',*D,'Fail (\\%)','Range (\\%)','Flagged'],body)
    for m in ('MarkerMap','MM-U','ConcreteVAE'):
        failed = [r for r in rows if r['method']==m and r['status']!='accepted']
        print(m,'failed',len(failed),'retained',sum(bool(r['top']) for r in failed))
    body=[]
    for m in LOW:
        group = [r for r in rows if r['method']==m]
        subsets=[]
        for t in TASKS:
            sub=[r for r in group if r['task']==t]
            rec=[float(r['recall']) for r in sub if r['status']=='accepted']
            expected=6 if m in ('CGDFS','CAE-linear') else 30
            assert len(sub)==expected
            subsets.append(ms(rec) if len(rec)==expected else f'{len(rec)}/{expected} valid')
        body.append(row(NAMES[m],'128' if len(group)==24 else 'All',*subsets))
    generated['by-task'] = table(['Selector','Width','XOR','Ring','Ring+XOR','Ring+XOR+Sum'],body)
    common3=sorted(n for n in ok['Flow'] if all(n in ok[m] for m in ('MM-S','MM-U','MarkerMap')))
    assert len(common3)==111 and [pct(st.mean(float(lookup[m,n]['recall']) for n in common3))
            for m in ('Flow','MM-S','MarkerMap','MM-U')]==['83.33','19.07','2.93','3.98']


def development():
    def load(stem):
        data=verified(ROOT/'results/studies'/('fm_'+stem+'_20261216'),'endpoints.csv')
        return [r for r in data if r.get('panel','FSB')=='FSB' and r['task'] in TASKS]
    grid,warm,mask,factors=map(load,['synthetic_grid','warm_mechanisms','y_remaining','factors'])
    assert (len(grid),len(warm),len(mask),len(factors))==(64,112,79,64)
    groups=[
        ('Label objective and gate penalty, with the same ADMM schedule',grid,
          dict(zip(('FM-PQI','FM-L1','Direct-PQI','Direct-L1'),
                   (r'Flow + PQI',r'Flow + $\ell_1$',r'Direct + PQI',r'Direct + $\ell_1$')))),
        ('Onset of sparsity and masking in the first 3,000 label updates',mask,
          {'Standard':'Delayed, mask','Delayed-clean':'Delayed, clean',
           'Early-masked':'Immediate, mask','Early-clean':'Immediate, clean'}),
        ('Other changes to label warm-up, relative to delayed with masking',warm,
          {'Freeze-first':'Freeze first layer','Freeze-trunk':'Freeze trunk',
           'Noisy-X':'Noisy inputs','Joint-XY':'Joint denoising'})]
    body=[]
    identical={}
    for name,data,labels in groups:
        body.append(head(name,7))
        for arm,title in labels.items():
            sub=[r for r in data if r['arm']==arm]
            assert len(sub)==16
            key={(r['task'],r['seed']):(r['truth'],r['selected']) for r in sub}
            if arm=='FM-PQI':
                identical=key
            if arm=='Standard':
                assert key==identical
            val=[float(r['recall']) for r in sub]
            body.append(row(title,*[pct(st.mean(float(r['recall']) for r in sub if r['task']==t))
                                   for t in TASKS],ms(val),f'{val.count(1)}/16'))
    generated['development']=table(['Variant','XOR','Ring','R+X','R+X+S','Mean (SD)','Exact'],body,height=1.06)
    body=[]
    for ny,nx in [(64,64),(64,512),(64,4096),(512,512),(512,4096)]:
        values=[]
        for task in ['xor','ring+xor']:
            sub=[r for r in factors if r['task']==task and r['method']=='FM-PQI'
                 and int(r['nY'])==ny and int(r['nX'])==nx]
            val=[float(r['recall']) for r in sub]
            assert len(val)==4
            values.extend([ms(val),f'{val.count(1)}/4'])
        body.append(row(ny,f'{nx:,}',*values))
    generated['input-pool']=table(['Labels','Total inputs','XOR','Exact','Ring+XOR','Exact'],body,height=1.06)
    short={r['record'] for r in mask if r['arm']=='Release-2000'}
    assert len(short)==15


def papers(doc):
    def blocks(path,n):
        lines=(doc/path).read_text(encoding='utf8').splitlines()
        found=[]
        for i,line in enumerate(lines):
            if not line.startswith('| No FS + MLP |') or '%' in line:
                continue
            block=[]
            for value in lines[i:i+n]:
                if not value.startswith('| '):
                    break
                cols=[x.strip() for x in value.strip('|').split('|')]
                block.append((cols[0], [None if x in ('—','–','-') else float(x) for x in cols[1:]]))
            found.append(block)
            if path.startswith('multiclass/'):
                break
        return found

    tags=['Cherepanova et al.','Lui et al.']
    multi=[blocks('multiclass/paired/paper-report/'+source+'.md',n)[0]
           for source,n in zip(['neurips','icml'],[20,21])]
    hi=blocks('neurips23-higgs/COMPARISON.md',21)
    assert len(hi)==2
    hi[0]=hi[0][:20]
    assert all([r[0] for r in a]==[r[0] for r in b] for a,b in zip(multi,hi))
    groups=[(0,0,10,'MLP'),(1,0,10,'MLP'),(0,10,20,'FT-Transformer'),
            (1,10,20,'FT-Transformer'),(1,20,21,'End-to-end predictor')]
    a,b=[],[]
    for i,start,stop,backbone in groups:
        tag=backbone+' / '+tags[i]
        a.append(head(tag,9))
        b.append(head(tag,9))
        for pos in range(start,stop):
            name,values=multi[i][pos]
            name=name.split(' + ')[0]
            assert len(values)==7
            a.append(row(name,*[f'{values[t]*100:.1f}' for t in [2,3,4,5,6,0,1]],pct(st.mean(values))))
            scores=hi[i][pos][1]
            assert len(scores)==(6 if i==0 else 4)
            scores=(scores+[None,None]) if i==0 else (scores[:2]+[None]*4+scores[2:])
            b.append(row(name,*['---' if v is None else f'{v:.3f}' for v in scores]))
    generated['published-multi']=table(['Pipeline','Eye','Gesture','Helena','Jannis','Otto','ALOI','Covtype','Mean'],a,height=.98)
    generated['published-hi']=table(['Pipeline','G50','G75','C50','C75','P50','P75','T8-50','T8-75'],b,height=.98)


def original(doc,name):
    asset=ASSETS/(name+'.tex')
    assert asset.read_bytes()==(doc/'paper/assets'/asset.name).read_bytes()
    for line in asset.read_text(encoding='utf8').splitlines():
        if ' & ' not in line or line.startswith(('Method',' ')):
            continue
        line=re.sub(r'\\(?:textbf|underline)\{([^{}]*)\}',r'\1',line)
        yield line.rstrip('\\').split(' & ')


def higgs_cross(doc):
    """Hold selector seed 1 fixed and vary the downstream seed only."""
    arms={'base-default':'Default settings', 'base-chosen':'Tuned MLP only',
          'chosen-default':'Tuned penalty only', 'chosen-chosen':'Both tuned'}
    means={key:[] for key in arms}
    for kind in ('random','corrupted','secondorder'):
        for rate in (50,75):
            folder=doc/'neurips23-higgs/tuned'/f'{kind}_feats-{rate}'/'cross'
            subsets={}
            models={}
            for key in arms:
                penalty,mlp=key.split('-')
                values=[]
                for seed in range(10):
                    data=read_json(folder/f'{key}-{seed}.json')
                    meta,result=data['meta'],data['result']
                    assert (meta['selector_seed'],result['seed'])==(1,seed)
                    assert len(set(meta['selected']))==len(meta['selected'])==28
                    subset=meta['factor'],meta['selected']
                    assert subsets.setdefault(penalty,subset)==subset
                    assert models.setdefault(mlp,meta['config'])==meta['config']
                    assert 0 <= result['auroc'] <= 1
                    values.append(result['auroc'])
                means[key].append(st.mean(values))
            assert subsets['base'][0]==1
    gains=[st.mean(means[key])-st.mean(means['base-default']) for key in arms]
    assert [round(x,4) for x in gains]==[0,.0016,.0036,.0058]
    return [(label,means[key]) for key,label in arms.items()]


def local_models(doc):
    old=list(original(doc,'multi'))[-6:]
    assert [r[0] for r in old]==['Original only (oracle)','All columns','Mutual information',
                                 'Random forest','Local LassoFlexNet','Flow (Ours)']
    data=doc/'multiclass/p0/auto-admm'
    datasets=['eye','gesture','helena','jannis','otto','aloi','covtype']
    ks=[26,32,27,54,93,128,54]
    a=[]
    labels=['Eye','Gesture','Helena','Jannis','Otto','ALOI','Covtype']
    for i,(key,k) in enumerate(zip(datasets,ks)):
        lock=read_json(data/key/'lock.json')
        assert (lock['k'],lock['mlp_config'],lock['mlp_seed'])==(k,[2,1,4,4,4,4,4][i],1)
        # All four methods use the same original columns [0,k) and noise [k,2k).
        counts=[]
        def add_selection(columns,meta,accuracy):
            idx=np.asarray(columns)
            assert idx.shape==(k,) and np.issubdtype(idx.dtype,np.integer)
            assert len(set(idx))==k and idx.min()>=0 and idx.max()<2*k
            assert (meta['dataset'],meta['train_hash'],meta['k'])==(key,lock['train_hash'],k)
            assert pct(accuracy)==old[2+len(counts)][i+1]
            counts.append(int((idx>=k).sum()))
        for method in ('mi','rf'):
            folder=doc/'paper/classical-controls'/key/method
            meta=read_json(folder/'result.json')
            assert (meta['d'],meta['config'],meta['seed'])==(2*k,lock['mlp_config'],1)
            with np.load(folder/'ranking.npz',allow_pickle=False) as ranking:
                add_selection(ranking['selected'],meta,meta['correct']/meta['n'])
        folder=data.parent/'matched-selectors'/key/'flex'
        flex=read_json(folder/'selection.json')
        assert (flex['mlp_config'],flex['mlp_seed'])==(lock['mlp_config'],1)
        add_selection(flex['selected'],flex,read_json(folder/'result.json')['accuracy'])
        assert counts[-1]==flex['noise']
        winner,=[v for v in lock['options'] if v['name']==lock['winner']]
        add_selection(winner['columns'],lock,read_json(data/key/'result.json')['winner'])
        a.append(row(labels[i],k,*counts,*(r[i+1] for r in old[2:]+old[:2])))
    a.extend([r'\midrule',row('Mean',*(['---']*5),*(r[-1] for r in old[2:]+old[:2]))])
    selectors=['MI','RF','LFN',r'\textbf{Flow}']
    generated['local-multi']=table(['Dataset','$k$',*selectors,*selectors,'Original','All'],a,
        superheader=column_groups(2,[('Added columns selected',4),(r'Test accuracy (\%)',4),
                                        (r'Input controls (\%)',2)]),pad=1.8,height=1.07)
    higgs=read_json(doc/'binary-main/table3.json')
    names={'univariate':'Univariate F','lasso':'Lasso','rf':'Random forest','xgb':'XGBoost',
           '1L':'First-layer Lasso','AGL':'Adaptive group Lasso','LassoNet':'LassoNet',
           'DeepLasso':'Deep Lasso','flex':'Local LassoFlexNet','flow':'Flow','AM':'Attention map','all':'All columns'}
    def hirow(v):
        assert len(v)==6
        fmt=lambda x:'---' if x is None else f'{x:.4f}'
        return [*map(fmt,v),fmt(None if None in v else st.mean(v))]
    groups=[('Filter',['univariate']),('Tree',['rf','xgb']),
            ('Sparse',['lasso','1L','AGL','LassoNet','DeepLasso','flex']),
            ('Attention',['AM']),('Generative',['flow']),('Reference',['all'])]
    assert sorted(k for _,keys in groups for k in keys)==sorted(names)
    h=[]
    for group,keys in groups:
        if h:
            h.append(r'\midrule' if group=='Reference' else r'\addlinespace[2pt]')
        for j,key in enumerate(keys):
            label=r'\textbf{Flow}' if key=='flow' else names[key]
            h.append(row(r'\textit{%s}'%group if j==0 else '',label,*hirow(higgs['local'][key]['values'])))
    conditions=[r'50\%',r'75\%']*3+['Mean']
    blocks=[('Gaussian',2),('Noisy copies',2),('Products',2)]
    generated['local-hi']=table(['Family','Selector',*conditions],h,spec='llrrrrrrr',
        superheader=column_groups(2,blocks,1),height=1.07,pad=1.8)
    tuned=higgs['means']
    paired=[row(names[key],*hirow(tuned[key])) for key in ('flow','all')]
    differences=[a-b for a,b in zip(tuned['flow'],tuned['all'])]
    assert len(differences)==6
    paired.extend([r'\midrule',row('Flow minus all',*(f'{x:+.4f}' for x in differences+[st.mean(differences)]))])
    paired.append(head('Flow settings crossed after search. Selector seed 1, ten MLP seeds per condition.',8))
    paired.extend(row(label,*hirow(values)) for label,values in higgs_cross(doc))
    generated['tuned-hi']=table(['Pipeline',*conditions],paired,
        superheader=column_groups(1,blocks,1),height=1.00)
    transfer=verified(ROOT/'results/analyses/fm_native_20261216','transfer.csv')
    rows=[]
    for task,name,model in [('madelon','MADELON','RF'),('mice','Mice (local)','RF'),
                            ('eye','Eye','MLP'),('gesture','Gesture','MLP')]:
        records=[r for r in transfer if r['dataset']==task and r['method'] in ('MarkerMap','GlobalGate')]
        assert len(records)==2 and all(r['seed']==('1' if model=='MLP' else '51966') for r in records)
        values={r['method']:float(r['value']) for r in records}
        assert len({r['paper_flow'] for r in records})==1
        rows.append(row(name,model,records[0]['k'],pct(float(records[0]['paper_flow'])),
                        pct(values['MarkerMap']),pct(values['GlobalGate']),'NR'))
    generated['partial-transfer']=table(['Task','Refit','$k$','Flow','MM joint','GlobalGate','ConcreteVAE'],rows,spec='llrrrrr')


def forests(doc):
    ds=('arcene','madelon','dexter','dorothea','gisette','har','isolet','fashion','mnist')
    labels=['ARC','MAD','DEX','DOR','GIS','HAR','ISO','Fash.','MNIST']
    ids='mi mrmr relief rf treeshap Deconvolution DeepLift FeatureAblation FeaturePermutation GuidedBackprop IG_noMul InputXGradient Saliency ShapleyValueSampling SmoothGrad cae canceloutsigmoid canceloutsoftmax deeppink fsnet lassonet LassoFlexNet Flow'.split()
    orig=list(original(doc,'rf-all'))
    assert len(orig)==len(ids)==23
    raw=read_json(doc/'binary-main/table2.json')
    scores={(r['method'],r['dataset']):r['score'] for r in raw if r['score'] is not None}
    tuned=read_json(doc/'multiclass/paired/rf_summary.json')
    for r in read_json(doc/'multiclass/summary.json')['fsb']:
        d=r['dataset']
        scores['Flow',d]=tuned.get(d,r)['score']
    out=[]
    for complete in (True,False):
        if not complete:
            out.append(head('Incomplete coverage on fixed test splits, no nine-task mean',11))
        for m,r in zip(ids,orig):
            values=[scores.get((m,d)) for d in ds]
            display=['---' if x is None else f'{x*100:.3f}' for x in values]
            assert display==r[1:10],(m,display,r)
            if complete!=(None not in values):
                continue
            avg=f'{100*st.mean(values):.3f}' if complete else '---'
            assert r[-2]==avg
            name={'Concrete AE':'FSB Concrete AE','Flow (Ours)':'Flow'}.get(r[0],r[0])
            out.append(row(name,*display,avg))
    generated['rf-matched']=table(['Selector']+labels+['Mean'],out,size='footnotesize',height=1.14,pad=1.6)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=args.archive).decode().strip()==ARCHIVE
    assert not subprocess.check_output(['git','diff','--name-only','HEAD','--','docs/ours-vs-lasso'],cwd=args.archive)
    doc=args.archive/'docs/ours-vs-lasso'
    synth()
    development()
    papers(doc)
    local_models(doc)
    forests(doc)
    for name,source in generated.items():
        path=ASSETS/('fsb-'+name+'.tex')
        data=('% Generated by paper_fsb_tables.py\n'+source+'\n').encode('utf8')
        if args.write:
            path.write_bytes(data)
        assert path.read_bytes()==data,name
    print('Verified',len(generated),'table assets.')


if __name__=='__main__':
    main()
