"""Conditional paired bootstrap on the fixed binary benchmark predictions."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from main_tables import OUT, read, dump, write, table
from main_real_report import DATASETS, FLOW, FLEX

B, SEED = 2000, 51966


def metric(y, p, weights):
    # Count ties as half a win for AUC. AP operates on distinct thresholds.
    order = np.argsort(-p,kind='stable')
    first = np.r_[0,1+np.flatnonzero(np.diff(p[order]))]
    a = np.add.reduceat((weights*y)[:,order],first,axis=1)
    b = np.add.reduceat((weights*(1-y))[:,order],first,axis=1)
    pos, neg = np.cumsum(a,1), np.cumsum(b,1)
    prec = pos / np.maximum(pos+neg,1)
    ap = np.sum(prec*a,1)/pos[:,-1]
    auc = np.sum(b*(pos-.5*a),1)/(pos[:,-1]*neg[:,-1])
    return np.sqrt(auc*ap)


def report(base):
    rows=read(OUT/'table2.json')
    results=[]
    evidence=OUT/'refit/evidence'
    for i,ds in enumerate(DATASETS[:5]):
        by_name={r['method']:r for r in rows if r['dataset']==ds}
        best=max((m for m in by_name if m not in (FLOW,FLEX)),key=lambda m:by_name[m]['score'])
        obj=read(base/'Feature-Selection-Benchmark/results/external-data'/f'{ds}-{best}.json')
        y=np.asarray(obj['y'],dtype=int)
        pred={best:np.asarray(obj['y-hat'])}
        for m,name in [(FLOW,'flow'),(FLEX,'flex')]:
            with np.load(evidence/f'{ds}-{name}-pred.npz') as f:
                assert np.array_equal(f['y'],y)
                pred[m]=f['prob'][:,1]
        rng=np.random.default_rng(SEED+i)
        counts=np.zeros((B+1,len(y)),dtype=np.int32)
        counts[0]=1
        for c in (0,1):
            idx=np.flatnonzero(y==c)
            counts[1:,idx]=rng.multinomial(len(idx),np.full(len(idx),1/len(idx)),size=B)
        scores={}
        for m,p in pred.items():
            if p.ndim==2:
                p=p[:,1]
            scores[m]=metric(y,p,counts)
            assert abs(scores[m][0]-by_name[m]['score'])<1e-6
            for j in (0,1,2,1000,B):
                v=roc_auc_score(y,p,sample_weight=counts[j])
                w=average_precision_score(y,p,sample_weight=counts[j])
                assert abs(scores[m][j]-np.sqrt(v*w)) < 1e-12
        rec=dict(dataset=ds, best=best, n=len(y), seed=SEED+i)
        for m,key in [(best,'best_delta'),(FLEX,'flex_delta')]:
            delta=scores[FLOW]-scores[m]
            rec[key]=[float(delta[0]),*np.quantile(delta[1:],[.025,.975]).tolist()]
        results.append(rec)
    def fmt(vals):
        v,lo,hi=vals
        return f'{v:+.5f} [{lo:+.5f}, {hi:+.5f}]'
    lines=['# 原数据表的分差有多稳定', '',
           '下表以 Flow 减去对照，正数表示 Flow 较高。方括号是 2,000 次分层配对重采样的 95% 百分位区间。', '',
           *table(['任务','留出样本','最强归档对照','相对该对照','相对本地 LassoFlexNet'],
                  [[r['dataset'],r['n'],r['best'],fmt(r['best_delta']),fmt(r['flex_delta'])] for r in results]),'',
           '对每个数据集在正、负样本中分别有放回抽取，各方法使用相同抽样行。每次重新计算 AUROC 与平均精确率的几何平均。'
           '点估计使用完整精度，原表排名按其 float32 实现。', '',
           '这些区间仅刻画固定模型和既定留出集的抽样波动。没有重训选择器，也没有重新选最强对照或校正多重比较。'
           '区间包含零时，不能据此声称两种方法等效。','', '[表 2](table2.md) · [分差和随机种子](uncertainty.json)']
    write(OUT/'uncertainty.md',lines)
    dump(OUT/'uncertainty.json',results)
    print('\n'.join(lines[6:11]))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path,required=True)
    report(p.parse_args().base)
