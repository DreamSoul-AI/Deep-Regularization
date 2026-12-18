"""Audit fixed-K subsets and rescore stored downstream predictions. No fitting."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results/studies/fm_generative_20261216'
METHODS = ['MarkerMap-K','FSNS-K']
load = lambda p: json.loads(p.read_bytes())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def support_result(idx, truth, scores=None):
    k = len(truth)
    assert len(idx)==len(set(idx))==k
    hit = lo = hi = len(set(idx).intersection(truth))
    tied = False
    if scores is not None:
        level = scores[idx[-1]]
        strict = set(np.flatnonzero(scores>level))
        boundary = set(np.flatnonzero(scores==level))
        tied = len(strict)+len(boundary)>k
        left = k-len(strict)
        fixed = len(strict.intersection(truth))
        lo = fixed+max(0,left-len(boundary.difference(truth)))
        hi = fixed+min(left,len(boundary.intersection(truth)))
        assert lo<=hit<=hi
    return dict(hits=hit,recall=hit/k,low=lo/k,high=hi/k,tie=tied,
                top=' '.join(map(str,idx)),truth=' '.join(map(str,truth)))


def write(path, rows):
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def check(folder,name,method,phase):
    p=folder/f'{name}-{method}-{phase}'
    meta=load(p.with_suffix('.json'))
    assert (meta['method'],meta['name'])==(method,name)
    assert sha(p.with_suffix('.npz'))==meta['sha256']
    with np.load(p.with_suffix('.npz')) as z:
        a=dict(z)
    assert all(np.isfinite(v).all() for v in a.values())
    return meta,a


def selected(folder,name,method,rec):
    meta,a = check(folder,name,method,'select')
    assert all(meta[key]==v for key,v in rec.items())
    idx = a['idx']
    assert len(set(idx))==len(idx)==rec['k'] and min(idx)>=0 and max(idx)<rec['d']
    if method==METHODS[0]:
        assert len(a['losses'])==384 and a['scores'].shape==(rec['d'],)
        np.testing.assert_array_equal(idx,np.argsort(-a['scores'],kind='stable')[:rec['k']])
    else:
        chosen=[]
        assert len(a['losses'])==120
        for i in range(sum(s.startswith('cand') for s in a)):
            candidates,values=a[f'cand{i}'],a[f'utility{i}']
            assert (np.diff(np.sort(candidates,axis=2),axis=2)>0).all()
            assert values.shape[1]==8
            chosen.extend(candidates[np.arange(len(values)),values.argmax(1)].ravel())
        np.testing.assert_array_equal(chosen,idx)
    return idx,a.get('scores')


def synthesis(doc):
    folder = OUT/'syn'
    assert load(folder/'select.done.json')['count']==240
    cases=load(folder/'freeze.json')['inputs']
    old={r['case']:r for r in load(doc/'binary-main/folds.json') if r['method']=='chosen'}
    assert len(old)==len(cases)==120
    rows=[]
    for name,rec in cases.items():
        ref=old[rec['case']]
        assert all(ref[a]==rec[a] for a in ('task','d','k','fold'))
        for m in METHODS+['Flow']:
            idx,s=(ref['top'],None) if m=='Flow' else selected(folder,name,m,rec)
            v=support_result(idx,ref['support'],s)
            if m=='Flow':
                assert v['hits']==ref['hits'] and ref['low']==ref['high']==v['recall']
            rows.append(dict(task=rec['task'],d=rec['d'],fold=rec['fold'],k=rec['k'],
                             method=m,**v,case=rec['case']))
    write(OUT/'folds.csv',rows)
    table=[]
    for t in ['xor','ring','ring+xor','ring+xor+sum','all']:
        for d in [128,256,512,1024,2048,'all']:
            for m in METHODS+['Flow']:
                x=[r for r in rows if r['method']==m and (t=='all' or t==r['task']) and (d=='all' or d==r['d'])]
                table.append(dict(task=t,d=d,method=m,n=len(x),recall=np.mean([a['recall'] for a in x]),
                                  sd=np.std([a['recall'] for a in x],ddof=1),full=sum(a['low']==1 for a in x),
                                  ties=sum(a['tie'] for a in x)))
    write(OUT/'synthetic.csv',table)
    return table


def transfer(doc):
    with (doc/'multiclass/p0/auto-admm/comparison.csv').open(encoding='utf-8-sig') as f:
        table3={r['dataset']:r for r in csv.DictReader(f)}
    assert len(table3)==7
    assert load(OUT/'table3a/score.done.json')['count']==14
    sensitivity=[]
    board={r['dataset']:r['score'] for r in load(doc/'binary-main/table2.json') if r['method']=='Flow'}
    tuned=load(doc/'multiclass/paired/rf_summary.json')
    for r in load(doc/'multiclass/summary.json')['fsb']:
        board[r['dataset']]=tuned.get(r['dataset'],r)['score']
    rows=[]
    for suite in ['compat/rf','noise']:
        folder=OUT/suite
        inputs=load(folder/'freeze.json')['inputs']
        for phase in ['select','score']:
            assert load(folder/f'{phase}.done.json')['count']==2*len(inputs)
        for name,rec in inputs.items():
            for m in METHODS:
                idx,_ = selected(folder,name,m,rec)
                meta,a = check(folder,name,m,'score')
                order = idx[::-1] if suite=='compat/rf' and m==METHODS[0] else idx
                np.testing.assert_array_equal(a['idx'],order)
                if name in table3:
                    oldmeta,olda=meta,a
                    meta,a=check(OUT/'table3a',name,m,'score')
                    np.testing.assert_array_equal(a['idx'],np.sort(idx))
                    np.testing.assert_array_equal(a['target'],olda['target'])
                    assert float(np.mean(olda['pred']==olda['target']))==oldmeta['accuracy']
                    sensitivity.append(dict(dataset=name,method=m,native_order=oldmeta['accuracy'],
                                            paper_order=meta['accuracy'],delta=meta['accuracy']-oldmeta['accuracy']))
                y,p=a['target'],a['pred']
                # FSB freezes test-label identity as int64, even on NumPy 1.x/Windows.
                labels=y.astype(np.int64) if suite=='compat/rf' else y
                assert hashlib.sha256(np.ascontiguousarray(labels).tobytes()).hexdigest()==rec['split']
                if suite=='compat/rf':
                    label='local' if name in ('mice','coil20') else 'rf'
                    assert np.allclose(p.sum(1),1)
                    auc=roc_auc_score(y,p[:,1]) if p.shape[1]==2 else roc_auc_score(y,p,multi_class='ovr')
                    ap=average_precision_score(y,p[:,1]) if p.shape[1]==2 else np.mean(
                        [average_precision_score(y==j,p[:,j]) for j in range(p.shape[1])])
                    assert abs(auc-meta['auc'])<1e-10 and abs(ap-meta['ap'])<1e-10
                    values=[float(np.sqrt(np.float32(auc)*np.float32(ap)))]
                    ref=[board[name]]
                    metric='score'
                elif name.startswith('higgs-'):
                    label='higgs'
                    metric='auroc'
                    old=load(doc/f'binary-main/higgs/{name[6:]}-flow-mlp.json')
                    assert old['cfg']==rec['config'] and old['input']==rec['train']
                    ref=[r['auroc'] for r in old['results']]
                    values=[roc_auc_score(y,z) for z in p]
                    assert [r['seed'] for r in meta['runs']]==[0,1,2]
                    assert len(ref)==len(values)==3
                    np.testing.assert_allclose(values,[r['auroc'] for r in meta['runs']],rtol=0,atol=1e-12)
                else:
                    label='multi'
                    metric='accuracy'
                    old=table3[name]
                    assert int(old['mlp_config'])==rec['config'] and y.shape==p.shape
                    assert int(old['n_test'])==len(y) and int(old['k'])==rec['k']
                    ref=[float(old['after'])]
                    values=[np.mean(y==p)]
                assert abs(meta[metric]-np.mean(values))<1e-10
                for j,v in enumerate(values):
                    seed = j if label=='higgs' else (1 if label=='multi' else 51966)
                    rows.append(dict(block=label,dataset=name,method=m,k=rec['k'],metric=metric,
                                     seed=seed,value=v,paper_flow=ref[j],delta=v-ref[j]))
    assert len(rows)==72
    assert len(sensitivity)==14
    write(OUT/'order.csv',sensitivity)
    write(OUT/'transfer.csv',rows)
    return rows


def main():
    doc=Path(sys.argv[1])/'docs/ours-vs-lasso'
    table=synthesis(doc)
    lines=['# 生成式选列基线 · 12 月 16 日','',
           '两种本地适配版分别在 144 个输入上选列。Flow 取自论文归档 539f79741，不重新训练。'
           '三种方法的 K 和切分一致，训练与调参预算不同。未向论文表格写入新数值。','',
           '## FSB 合成任务 · Recall@K','',
           '每个任务 5 个维度，每个维度同一数据集的 6 折。括号为完整恢复次数。'
           '总均值对 120 折等权，各折不视为独立数据集。','',
           '| 任务 | MarkerMap-K | FSNS-K | Flow（归档） |','|---|---:|---:|---:|']
    for task in ['xor','ring','ring+xor','ring+xor+sum','all']:
        group=[r for r in table if r['task']==task and r['d']=='all']
        print(task,[round(100*r['recall'],2) for r in group],flush=True)
        lines.append('| '+task+' | '+' | '.join(f"{r['recall']:.2%} ({r['full']}/{r['n']})" for r in group)+' |')
    assert not any(r['ties'] for r in table)
    lines.extend(['','未出现入选边界并列。[全部逐折索引及真列](folds.csv) · [维度、标准差与完整恢复](synthetic.csv)',''])
    if len(sys.argv)>2:
        return
    rows=transfer(doc)
    lines+=['## 真实与增噪任务 · 仅为下游诊断','',
            'FSB 用固定 500 树 RF，指标为 AUROC 和 AP 的几何均值。Mice、COIL-20 单列，'
            '使用本地固定划分。增噪多分类用原表锁定的共享 MLP，Higgs 用固定 MLP 的三个种子。'
            '原始列不等于真实支持集，这些任务不能证明选列恢复率。','',
            '| 任务与指标 | MarkerMap-K | FSNS-K | Flow（归档） |','|---|---:|---:|---:|']
    for group,title in [('rf','FSB 9 项'),('multi','多分类准确率 7 项'),('higgs','Higgs AUROC 6 项'),('local','额外本地划分 2 项')]:
        rr=[r for r in rows if r['block']==group]
        for name in ['均值']+sorted(set(r['dataset'] for r in rr)):
            part=[r for r in rr if name=='均值' or name==r['dataset']]
            nums=[np.mean([r['value'] for r in part if r['method']==m]) for m in METHODS]
            nums.append(np.mean([r['paper_flow'] for r in part]))
            if name=='均值':
                print(group,nums)
                name='**'+title+'均值**'
            lines.append('| '+name+' | '+' | '.join(f'{x:.5f}' for x in nums)+' |')
    lines+=['','[每个数据集与种子](transfer.csv) · [方法适配和预算](../../../docs/plans/PLAN_20261216_GENERATIVE.md)','',
            '多分类按主表 3A 的原始列编号升序评估。首轮使用选列器返回顺序，后续保留同一组列、'
            '同一 MLP 与 seed 重新评估 14 次，详见[列顺序敏感性](order.csv)。'
            'Flow 参照取自 auto-admm/comparison.csv 的 after 列。Higgs 用固定 MLP，未混入调参结果。','',
            'MarkerMap-K 保留联合 VAE 和标签预测，K 大于 32 时用总质量为 K 的连续掩码近似。'
            'FSNS-K 是受 FSNS 启发的固定长度实现，使用训练集内的 RBF 类别相似度评价和 GRU 生成，'
            'K 大于 12 时随机分组。两者均为本地预算下的结果，不能据此判定作者原版性能。','',
            '旧 RF 环境首次导入优化器时遇到 Windows optree 加载冲突。原记录在 rf，'
            '未生成选列结果。先加载 optree 后，从同一份冻结清单完成 compat/rf，'
            'NumPy 1.24.4、sklearn 1.3.2 及训练参数不变。','']
    (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf8')
    hashes={p.relative_to(OUT).as_posix():sha(p) for p in sorted(OUT.rglob('*'))
            if p.is_file() and p.name!='verified.json'}
    (OUT/'verified.json').write_text(json.dumps(dict(selections=288,downstream_fits=72,order_diagnostics=14,
                  report_code=sha(Path(__file__)),files=hashes),indent=2),encoding='utf8')


if __name__=='__main__':
    main()
