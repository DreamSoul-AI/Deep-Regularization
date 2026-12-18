"""Verify and tabulate archived paper, native VAE and library LDA records without training."""
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from report_generative_bench import support_result, load, sha, ROOT, OUT, write

A = OUT.with_name('fm_author_20261216')
L = OUT.with_name('fm_discriminant_20261216')
DEST = ROOT/'results/analyses/fm_native_20261216'
PARTS = [A, A/'unstarted', A/'remaining']
V = ['MarkerMap', 'GlobalGate', 'ConcreteVAE']
METHODS = ['Flow', *V, 'LDA']
T = ['xor','ring','ring+xor','ring+xor+sum']
WIDTHS = [128,256,512,1024,2048]


def inputs(doc, source):
    config = load(A/'design.json')
    files = config['files']
    for name,h in files.items():
        loc = 'docs/plans' if name.endswith('.md') else 'experiments/ours_vs_lasso'
        assert sha(ROOT/loc/name)==h
    for name,h in config['upstream'].items():
        assert sha(source/name)==h
    assert sha(A/'design.json') == load(A/'start.json')['design']
    assert load(A/'unstarted/design.json')['wrapper']==sha(Path(__file__).with_name('author_unstarted.py'))
    final=load(A/'remaining/design.json')
    assert final['controller']==sha(Path(__file__).with_name('author_remaining.py'))
    assert final['protocol']==sha(ROOT/'docs/plans/PLAN_20261216_AUTHOR_REMAINING.md')
    assert all(sha(A/name)==h for name,h in final['locks'].items())
    for name,h in load(L/'design.json')['source'].items():
        assert sha(ROOT/name)==h
    data = {}
    for suite,n in [('syn',120),('rf',11),('noise',13)]:
        assert load(L/(suite+'.done.json'))['count']==n
        assert load(L/(suite+'.start.json'))['freeze']==sha(L/'design.json')
        current=load(OUT/suite/'freeze.json')
        assert len(current['inputs'])==n and current['config']['revision']==config['paper']
        for name,h in current['config']['source'].items():
            path=Path(name)
            assert sha((doc.parents[1].joinpath(*path.parts[1:]) if path.parts[0]=='paper' else ROOT/path))==h
        data[suite]=current['inputs']
        if suite!='syn':
            assert (A/'remaining'/(suite+'.done.json')).is_file()
    assert (A/'remaining/closed.json').is_file()
    records=config['inputs']
    for name,r in records.items():
        assert sha(A/'data'/(name+'.npz'))==r['sha']
        assert r['info']==data[r['suite']][name]
        n=r['info']['n']
        permutation=np.random.RandomState(r['info']['seed']).permutation(n)
        assert hashlib.sha256(permutation.tobytes()).hexdigest()==r['split']
    attempts={}
    for folder in PARTS:
        design=load(folder/'design.json')
        assert sha(folder/'design.json')==load(folder/'start.json')['design']
        wanted={n+'-'+m for n in records for m in (V if folder==A else V[:2])}-set(attempts)
        if folder!=A:
            assert {'-'.join(job) for job in design['jobs']}==wanted
        raw=folder/'raw'
        launched={p.stem for p in raw.glob('*.start')}
        assert launched<=wanted
        assert launched=={p.stem for p in raw.iterdir() if p.suffix in ('.json','.error')}
        for task in launched:
            item=raw/task
            ok=item.with_suffix('.json')
            error=item.with_suffix('.error')
            assert ok.exists()!=error.exists()
            attempts[task]=ok if ok.exists() else error
    log=[]
    accepted={}
    for name,r in records.items():
        rec=r['info']
        for method in V:
            path=attempts.get(name+'-'+method)
            state='unstarted'
            epochs=steps=lr=elapsed=''
            if path:
                m=load(path)
                assert m['input']==r['sha']
                if path.suffix=='.error':
                    assert 'isfinite(val)' in m['trace']
                    state='nonfinite_validation'
                else:
                    x=m['constructor']
                    assert (m['method'],m['name'],m['seed'],x['input_size'],x['k'])==(method,name,rec['seed'],rec['d'],rec['k'])
                    assert np.isfinite(m['val_loss']) and len(m['state'])==64
                    epochs, steps, lr, elapsed = m['epochs'],m['steps'],m['lr'],m['seconds']
                    assert 25<=epochs<=100 and steps==epochs*((m['train_rows']+63)//64)
                    assert m['train_rows']+m['validation_rows']==rec['n'] and m['training']['auto_lr']
                    check_idx(m['chosen'],rec)
                    state='accepted'
                    accepted[name,method]=path
            log.append(dict(suite=r['suite'],name=name,method=method,status=state,epochs=epochs,steps=steps,
                            lr=lr,seconds=elapsed,record=str(path.relative_to(A)) if path else '',digest=sha(path) if path else ''))
    assert len(log)==372
    return data, accepted, log


def check_idx(idx, rec):
    assert len(idx)==len(set(idx))==rec['k'] and 0<=min(idx)<=max(idx)<rec['d']


def selection(method,name,rec,accepted):
    if method in V:
        p=accepted.get((name,method))
        return (load(p)['chosen'],None,p) if p else (None,None,None)
    p=L/'raw'/(name+'.json')
    z=p.with_suffix('.npz')
    assert sha(z)==load(p)['sha']
    with np.load(z) as arrays:
        scores=arrays['scores']
        assert scores.shape==(rec['d'],) and np.isfinite(scores).all()
        idx=np.argsort(-scores,kind='stable')[:rec['k']]
        np.testing.assert_array_equal(np.sort(idx),arrays['idx'])
    check_idx(idx,rec)
    return idx.tolist(),scores,p


def synthetic(doc,cases,accepted):
    archive={r['case']:r for r in load(doc/'binary-main/folds.json') if r['method']=='chosen'}
    assert len(archive)==len(cases)==120
    folds=[]
    for name,r in cases.items():
        ref=archive[r['case']]
        assert all(ref[a]==r[a] for a in ('task','d','k','fold'))
        for method in METHODS:
            idx,scores=(ref['top'],None) if method=='Flow' else selection(method,name,r,accepted)[:2]
            if idx is None:
                continue
            val=support_result(idx,ref['support'],scores)
            if method=='Flow':
                assert val['hits']==ref['hits'] and ref['low']==ref['high']==val['recall']
            folds.append(dict(name=name,task=r['task'],d=r['d'],k=r['k'],fold=r['fold'],method=method,**val,case=r['case']))
    table=[]
    for t in T+['all']:
        for width in WIDTHS+['all']:
            for method in METHODS:
                group=[r for r in folds if (t=='all' or t==r['task']) and (width=='all' or width==r['d']) and r['method']==method]
                n=6*(4 if t=='all' else 1)*(5 if width=='all' else 1)
                vals=[g['recall'] for g in group]
                complete=len(vals)==n
                table.append(dict(task=t,d=width,method=method,accepted=len(group),planned=n,
                                  mean=np.mean(vals) if complete else '',sd=np.std(vals,ddof=1) if complete else '',
                                  full=sum(v['low']==1 for v in group) if complete else '',
                                  ties=sum(v['tie'] for v in group) if method in ('Flow','LDA') else ''))
    return folds,table


def predictions(suite,rec,p,meta):
    assert sha(p)==meta['pred']
    with np.load(p) as saved:
        y,pred=saved['target'],saved['pred']
    assert np.isfinite(pred).all()
    labels=y.astype(np.int64) if suite=='rf' else y
    assert hashlib.sha256(np.ascontiguousarray(labels).tobytes()).hexdigest()==rec['split']
    if suite=='rf':
        assert np.allclose(pred.sum(1),1)
        auc=roc_auc_score(y,pred[:,1]) if pred.shape[1]==2 else roc_auc_score(y,pred,multi_class='ovr')
        ap=average_precision_score(y,pred[:,1]) if pred.shape[1]==2 else np.mean(
            [average_precision_score(y==j,pred[:,j]) for j in range(pred.shape[1])])
        assert abs(auc-meta['auc'])<1e-10 and abs(ap-meta['ap'])<1e-10
        return 'score',[(51966,float(np.sqrt(np.float32(auc)*np.float32(ap))))]
    if rec['name'].startswith('higgs-'):
        assert [r['seed'] for r in meta['runs']]==[0,1,2]
        return 'auroc',[(j,roc_auc_score(y,z)) for j,z in enumerate(pred)]
    assert y.shape==pred.shape and meta['seed']==1
    return 'accuracy',[(1,np.mean(y==pred))]


def transfer(doc,data,accepted):
    with (doc/'multiclass/p0/auto-admm/comparison.csv').open(encoding='utf-8-sig') as stream:
        table3={r['dataset']:r for r in csv.DictReader(stream)}
    board={r['dataset']:r['score'] for r in load(doc/'binary-main/table2.json') if r['method']=='Flow'}
    tuned=load(doc/'multiclass/paired/rf_summary.json')
    for r in load(doc/'multiclass/summary.json')['fsb']:
        board[r['dataset']]=tuned.get(r['dataset'],r)['score']
    rows=[]
    for suite in ['rf','noise']:
        for name,r in data[suite].items():
            if suite=='rf':
                block='local' if name in ('mice','coil20') else 'rf'
                ref={51966:board[name]}
            elif name in table3:
                block='multi'
                assert int(table3[name]['mlp_config'])==r['config'] and int(table3[name]['k'])==r['k']
                ref={1:float(table3[name]['after'])}
            else:
                block='higgs'
                archive=load(doc/f'binary-main/higgs/{name[6:]}-flow-mlp.json')
                assert archive['cfg']==r['config'] and archive['input']==r['train']
                ref={i:z['auroc'] for i,z in enumerate(archive['results'])}
            for method in V+['LDA']:
                idx,_,p=selection(method,name,r,accepted)
                if not p:
                    continue
                if method=='LDA':
                    raw=load(p)
                    meta=dict(raw['metrics'],pred=raw['pred'])
                    pred=p.with_name(name+'-pred.npz')
                else:
                    dest=A/'remaining/predictions'/(name+'-'+method+'.json')
                    raw=load(dest)
                    assert raw['subset']==sha(p)
                    meta=dict(raw,pred=raw['saved'])
                    pred=dest.with_suffix('.npz')
                    with np.load(pred) as z:
                        np.testing.assert_array_equal(z['idx'],np.sort(idx) if suite=='noise' else idx)
                metric,values=predictions(suite,r,pred,meta)
                assert list(ref)==[s for s,_ in values]
                assert abs(meta[metric]-np.mean([v for _,v in values]))<1e-10
                for seed,val in values:
                    if block=='higgs':
                        assert abs(meta['runs'][seed]['auroc']-val)<1e-10
                    rows.append(dict(block=block,dataset=name,method=method,k=r['k'],metric=metric,
                                     seed=seed,value=val,paper_flow=ref[seed],delta=val-ref[seed],pred_sha=meta['pred']))
    assert sum(row['method']=='LDA' for row in rows)==36
    return rows


def render(log,table,transfer_rows):
    text=['# 生成式基线核验 · 2026-12-16','',
          '主指标为固定 K 的真特征 Recall@K。原论文项目 Flow 取自归档 chosen 行。'
          '外部模型按各自训练规则运行，只有选列数量和外层数据按任务对齐。两个旧的固定步数适配版均未进入这些表。','',
          '## 合成数据','',
          'FSB 每项 128、256、512、1024、2048 维各六折。同一维度的六折来自同一生成数据。'
          '表内为折均值 ± 样本标准差（%）。缺折时只显示有效折数，不用成功折估计全组均值。','',
          '| 任务 | '+' | '.join(METHODS)+' |','|---|'+'---:|'*len(METHODS)]
    def summary(task,width,method):
        row,=[v for v in table if v['method']==method and v['task']==task and v['d']==width]
        if row['mean']=='':
            return f"{row['accepted']}/{row['planned']} 折"
        return f"{row['mean']*100:.2f} ± {row['sd']*100:.2f}"
    for t in T+['all']:
        text.append('| '+t+' | '+' | '.join(summary(t,'all',m) for m in METHODS)+' |')
    text+=['','各维度单列，四种机制各六折。','',
           '| 维度 | '+' | '.join(METHODS)+' |','|---|'+'---:|'*len(METHODS)]
    for d in WIDTHS:
        text.append('| '+str(d)+' | '+' | '.join(summary('all',d,m) for m in METHODS)+' |')
    text+=['','## 作者模型的覆盖','',
           '| 作者配置 | 分组 | 有效 | 验证损失非有限 | 未启动 | 实际训练轮数 |','|---|---|---:|---:|---:|---:|']
    for m in V:
        for suite in ['syn','rf','noise']:
            part=[x for x in log if x['method']==m and x['suite']==suite]
            c=Counter(x['status'] for x in part)
            ep=[x['epochs'] for x in part if x['status']=='accepted']
            epochs=f'{min(ep)}–{max(ep)}' if ep else '—'
            text.append(f"| {m} | {suite} | {c['accepted']} | {c['nonfinite_validation']} | {c['unstarted']} | {epochs} |")
    ties=sum(r['ties'] for r in table if r['task']=='all' and r['d']=='all' and r['method']=='LDA')
    text+=['','三种配置来自同一份 [MarkerMap 作者代码](https://github.com/Computational-Morphogenomics-Group/MarkerMap/tree/f15cefe2b6737b3b0f1abf31182fe9ae6af8a980)。'
           'MarkerMap 的损失兼顾分类和重建，GlobalGate 和 ConcreteVAE 只重建 X。使用原版模型、自动学习率搜索、验证早停与 markers()。'
           '在原训练数据内按 7:1 分训练和验证，必要时移一行避免单样本批。每次只在输入面板和选列数上与本项目对齐。'
           '按作者返回的原始列集计分，没有完整排名可做边界并列分析。未换种子、调参补跑或填补失败。','',
           'LDA 为 scikit-learn 默认 SVD 线性判别分析配合 SelectFromModel，'
           f'作为生成式分类器参照独列。合成 120 折边界并列 {ties} 次，逐折表保留上下界。','',
           '## 其余两套 benchmark 的下游诊断','',
           '作者神经模型的四个迁移任务事先限定为 Madelon、Mice、Gesture 和 Eye。'
           '完整的 11 个真实划分和 13 个增噪条件只为 LDA 运行。空缺处不补值。'
           'RF 使用 500 棵树、种子 51966，报告 AUROC 和 AP 的几何平均。'
           '增噪多分类用原列号升序、固定 Table 3A 的 MLP，报告准确率。Higgs 用三个固定种子的平均 AUROC。'
           '下游指标不代表真列召回率。','',
           '| 分组 | 数据集 | K | 归档 Flow | MarkerMap | GlobalGate | ConcreteVAE | LDA |','|---|---|---:|---:|---:|---:|---:|---:|']
    for name in dict.fromkeys(r['dataset'] for r in transfer_rows):
        rows=[r for r in transfer_rows if r['dataset']==name]
        result=[]
        for method in METHODS:
            vals=[r['paper_flow'] if method=='Flow' else r['value'] for r in rows if r['method']==('LDA' if method=='Flow' else method)]
            result.append(f'{np.mean(vals):.5f}' if vals else '—')
        text.append(f"| {rows[0]['block']} | {name} | {rows[0]['k']} | "+' | '.join(result)+' |')
    text+=['','rf 为九项统一真实划分，local 为两个单列的本地划分，multi 和 higgs 为增噪任务。','',
           '[合成逐折真列与命中](folds.csv) · [完整分组与标准差](synthetic.csv) · [所有原版请求及缺失原因](coverage.csv) · [下游逐种子核对](transfer.csv)','',
           '[作者代码运行协议](../../../docs/plans/PLAN_20261216_AUTHOR.md) · [LDA 协议](../../../docs/plans/PLAN_20261216_GENERATIVE_LDA.md) · [核验记录](verified.json)','']
    return '\n'.join(text)


def main():
    doc=Path(sys.argv[1]).resolve()/'docs/ours-vs-lasso'
    data,accepted,log=inputs(doc,Path(sys.argv[2]).resolve())
    folds,table=synthetic(doc,data['syn'],accepted)
    rows=transfer(doc,data,accepted)
    result=render(log,table,rows)
    DEST.mkdir(exist_ok=True,parents=True)
    files={'folds.csv':folds,'synthetic.csv':table,'coverage.csv':log,'transfer.csv':rows}
    for name,entries in files.items():
        write(DEST/name,entries)
    (DEST/'RESULTS.md').write_text(result,encoding='utf8')
    receipt=dict(report=sha(Path(__file__)),files={name:sha(DEST/name) for name in [*files,'RESULTS.md']},
                 locked={str(path.relative_to(ROOT)):sha(path) for folder in PARTS+[L] for path in [folder/'design.json']},
                 states=Counter(r['status'] for r in log),lda=144,folds=len(folds),rescored=len(rows))
    (DEST/'verified.json').write_text(json.dumps(receipt,indent=2),encoding='utf8')
    print(result)


if __name__=='__main__':
    main()
