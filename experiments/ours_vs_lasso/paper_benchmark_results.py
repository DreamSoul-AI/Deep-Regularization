"""Read-only audit of baseline completions and generation of the main-text tables."""
from pathlib import Path
import csv
import json
import hashlib
import io
import re
import statistics as st

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from paper_fsb_tables import row, table, head

ROOT=Path(__file__).resolve().parents[2]
STUDY=ROOT/'results/studies/benchmark_completion_20261218'
GEN={'MarkerMap':'MarkerMap joint','MM-U':'MarkerMap reconstr.','GlobalGate':'GlobalGate',
     'ConcreteVAE':'ConcreteVAE','CGDFS':'CGDFS'}
NEW={'F':'Univariate F','Lasso':'L1 logistic','XGB':'XGBoost','1L':'First-layer Lasso',
     'AGL':'Adaptive group Lasso','DeepLasso':'Deep Lasso','LassoNet':'LassoNet'}
MULTI=['eye','gesture','helena','jannis','otto','aloi','covtype']
RF=['arcene','madelon','dexter','dorothea','gisette','har','isolet','fashion','mnist']
LOCAL=['mice','coil20']
HI=['higgs-'+kind+'_feats-'+rate for kind in ('random','corrupted','secondorder') for rate in ('50','75')]
read=lambda f:json.loads(f.read_bytes())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()


def audit():
    design=STUDY/'design.json'
    lock=read(design)
    assert sha(design)==read(STUDY/'start.json')['design']
    assert set(lock['inputs'])==set(RF+LOCAL+MULTI+HI)
    finished=(STUDY/'done.json').is_file()
    interrupted=set()
    for filename in ('continuation.json','recovery.json','continuation2.json','continuation3.json',
                     'continuation4.json','done.json'):
        if (STUDY/filename).is_file():
            receipt=read(STUDY/filename)
            for field in ('incomplete_selection','incomplete_scores','unfinished_selectors','unfinished_scores'):
                interrupted.update(receipt.get(field,[]))
    results={}
    for ds in RF+LOCAL+MULTI+HI:
        a=lock['inputs'][ds]['info']
        for m in (NEW|GEN if ds in MULTI else GEN):
            key=ds+'-'+m
            old=lock['reused'].get(key)
            src=Path(old['raw']) if old else STUDY/'raw'/(key+'.json')
            pred=Path(old['path']) if old else STUDY/'predictions'/(key+'.json')
            status='N' if finished else 'P'
            if [ds,m] in lock['blocked']:
                status='M'
            if key in interrupted:
                status='I'
            if any(f.with_suffix('.error').exists() for f in (src,pred)):
                status='X'
            r=dict(dataset=ds,method=m,k=a['k'],status=status,reused=int(old is not None),
                   score='',noise='',tie='',sha256='')
            results[ds,m]=r
            if not pred.is_file():
                continue
            assert status in ('P','N')
            result=read(pred)
            subset=read(src)
            path=pred.with_suffix('.npz')
            assert sha(path)==result['saved'] and result['subset']==sha(src)
            if old:
                assert sha(pred)==old['sha']
            else:
                assert sha(src.with_suffix('.npz'))==subset['sha']
                assert subset['input']==lock['inputs'][ds]['sha']
                assert (subset['name'],subset['method'])==(ds,m)
            with np.load(path,allow_pickle=False) as z:
                idx,t,v=z['idx'],z['target'].ravel(),z['pred']
            assert len(idx)==len(set(idx))==a['k'] and idx.min()>=0 and idx.max()<a['d']
            split_labels=t.astype(np.int64) if ds in RF+LOCAL else t
            assert np.isfinite(v).all() and hashlib.sha256(np.ascontiguousarray(split_labels).tobytes()).hexdigest()==a['split']
            saved=subset['chosen']
            assert idx.tolist()==(saved if ds in RF+LOCAL else sorted(saved))
            if ds in RF+LOCAL:
                assert np.allclose(v.sum(axis=1),1)
                if v.shape[1]>2:
                    auc=roc_auc_score(t,v,multi_class='ovr')
                    ap=st.mean(average_precision_score(t==i,v[:,i]) for i in range(v.shape[1]))
                else:
                    auc=roc_auc_score(t,v[:,1])
                    ap=average_precision_score(t,v[:,1])
                metric='score'
                score=float(np.sqrt(np.float32(auc)*np.float32(ap)))
            elif ds in MULTI:
                metric='accuracy'
                assert t.shape==v.shape and result['seed']==1
                score=float(np.mean(t==v))
                r['noise']=int((idx>=a['k']).sum())
            else:
                metric='auroc'
                assert len(v)==3
                score=st.mean(roc_auc_score(t,y) for y in v)
            assert abs(score-result[metric])<1e-7
            r.update(status='OK',score=result[metric],sha256=result['saved'],
                     tie=subset.get('meta',{}).get('boundary_tie',''))
    assert len(results)==169 and sum(r['reused'] for r in results.values())==8
    return results


def build(assets):
    rows=audit()
    def values(names,m,scale,decimals,noise=False):
        cells=[]
        totals=[]
        for name in names:
            r=rows[name,m]
            if r['status']!='OK':
                cells.append(r['status'])
                continue
            score=r['score']*scale
            totals.append(score)
            text=f'{score:.{decimals}f}'
            if noise:
                text+=r'\,('+str(r['noise'])+')'
            cells.append(text)
        if len(totals)==len(names):
            cells.append(f'{st.mean(totals):.{decimals}f}')
        else:
            cells.append(f'{len(totals)}/{len(names)}')
        return cells
    def read_table(name):
        return (assets/('fsb-'+name+'.tex')).read_text(encoding='utf8')
    def place(name,body):
        (assets/('panel-'+name+'.tex')).write_text('% Generated by paper_benchmark_results.py\n'+body.strip()+'\n',encoding='utf8')
    rf=read_table('rf-matched')
    extra=[head('Generative selectors on the same fixed splits',11)]
    extra.extend(row(label,*values(RF,m,100,3)) for m,label in GEN.items())
    rf=rf.replace(r'\bottomrule','\n'.join(extra)+'\n'+r'\bottomrule').replace('{1.14}','{1.02}')
    place('real',rf)
    local=[row('Mice Protein',38,'0.99990',*(values(LOCAL,m,1,5)[0] for m in GEN)),
           row('COIL-20','8,192','1.00000',*(values(LOCAL,m,1,5)[1] for m in GEN))]
    place('local',table(['Dataset',r'\textit{k}','Flow','MM joint','MM reconstr.','GlobalGate','ConcreteVAE','CGDFS'],
                        local,size='footnotesize',pad=1.5,height=1.02))
    orig=[l.rstrip('\\').split(' & ') for l in read_table('local-multi').splitlines() if l.split(' & ')[0].lower() in MULTI+['mean']]
    assert len(orig)==8 and [r[0].lower() for r in orig[:-1]]==MULTI
    def pair(i):
        return [r[6+i]+r'\,('+r[2+i]+')' for r in orig[:-1]]+[orig[-1][6+i]]
    body=[row('Columns kept',*[r[1] for r in orig]),r'\midrule',row('Mutual information',*pair(0)),
          row('Random forest',*pair(1))]
    for key,label in NEW.items():
        if key=='1L':
            body.append(r'\midrule')
        body.append(row(label,*values(MULTI,key,100,2,True)))
    body.extend([row('Local LassoFlexNet',*pair(2)),r'\midrule'])
    for key,label in GEN.items():
        body.append(row(label,*values(MULTI,key,100,2,True)))
    body.extend([row(r'\textbf{Flow}',*pair(3)),r'\midrule',
                 row('Original columns',*[r[10] for r in orig]),row('All columns',*[r[11] for r in orig])])
    place('multi',table(['Selector',*[r[0] for r in orig]],body,size='footnotesize',height=.96,pad=.9))
    hi=read_table('local-hi')
    line=next(line for line in hi.splitlines() if r'\textit{Generative}' in line)
    group=[row(r'\textit{Generative}' if not i else '',label,*values(HI,m,1,4)) for i,(m,label) in enumerate(GEN.items())]
    group.append(line.replace(r'\textit{Generative}',''))
    hi=hi.replace(line,'\n'.join(group)).replace(r'\small',r'\footnotesize').replace('{1.07}','{1.00}').replace('[2pt]','[1pt]')
    # Reuse the condition columns, but keep a distinct title and protocol for 3C.
    tune=read_table('tuned-hi').split(r'\midrule',1)[1].split(r'\bottomrule',1)[0].strip()
    block=[r'\midrule',r'\multicolumn{9}{@{}l}{\textbf{Table \thetable{}C. Higgs 98k with equal search budgets.} Mean test AUROC over ten refits after 100 trials per pipeline.}\\']
    for line in tune.splitlines():
        if ' & ' in line:
            title,rest=line.split(' & ',1)
            line=r'\multicolumn{2}{@{}l}{'+title+'} & '+rest
        block.append(line.replace(r'\multicolumn{8}{l}',r'\multicolumn{9}{@{}l}'))
    hi=hi.replace(r'\bottomrule','\n'.join(block)+'\n'+r'\bottomrule')
    place('hi',hi.replace('{1.00}','{0.96}'))
    csvout=io.StringIO()
    writer=csv.DictWriter(csvout,fieldnames=list(next(iter(rows.values()))))
    writer.writeheader()
    writer.writerows(rows.values())
    return csvout.getvalue()


if __name__=='__main__':
    import sys
    folder=Path(sys.argv[1])
    report=build(folder)
    (folder.parent/'baseline-coverage.csv').write_bytes(report.encode('utf8'))
    print('Verified',report.count(',OK,'),'scores out of 169 comparisons')
