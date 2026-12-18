"""Read-only numerical and subset audits, tables for the extended M5 and M3."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

from . import fm_synthetic_grid as g
from . import fm_warm_mechanisms as w

f=g.f
sha=f.util.sha
read=f.read
FSB=['xor','ring','ring+xor','ring+xor+sum']
LOCAL=[t for t,k in g.TASKS[2:]]


def write(path,records):
    with path.open('w',encoding='utf8',newline='') as stream:
        writer=csv.DictWriter(stream,list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def check_aux(a,rule):
    assert np.isfinite(a).all()
    gate,norm,z,dual=a.transpose(1,0,2)
    prior=np.zeros_like(dual)
    prior[1:]=dual[:-1]
    np.testing.assert_allclose(prior+(gate-z),dual,rtol=2e-6,atol=2e-6)
    c=gate+prior
    tau=np.clip(f.C/(norm+1e-8),1e-8,.5)/.03 if rule=='PQI' else f.C/.03
    s=(np.sign(c)*np.maximum(0,np.abs(c)-tau)).astype('f8')
    if rule=='PQI':
        b=f.C/.03*np.abs(s).sum(1)/np.maximum((np.linalg.norm(s,axis=1)+1e-8)**3,1e-10)
        lo=np.ones(len(b))
        hi=lo+np.cbrt(b)
        for _ in range(50):
            mid=(lo+hi)/2
            right=(mid**3-mid)>b
            lo,hi=np.where(right,lo,mid),np.where(right,mid,hi)
        s*=mid[:,None]
    np.testing.assert_allclose(z,s,rtol=3e-5,atol=2e-5)
    return np.abs(gate[-1])*norm[-1]


def recovery(scores,truth):
    k=len(truth)
    idx=np.argsort(-scores,kind='stable')[:k]
    mark=scores[idx[-1]]
    strict=set(np.flatnonzero(scores>mark))
    tie=set(np.flatnonzero(scores==mark))
    slots=k-len(strict)
    lo=len(truth&strict)+max(0,slots-len(tie-truth))
    hi=len(truth&strict)+min(slots,len(tie&truth))
    hits=len(truth.intersection(idx))
    assert lo<=hits<=hi and np.isfinite(scores).all()
    return dict(hits=hits,k=k,recall=hits/k,low=lo/k,high=hi/k,tied=len(tie)>slots,
                truth=' '.join(map(str,sorted(truth))),selected=' '.join(map(str,idx)))


def case(key):
    if key in f.CASES:
        data=f.data_for(key)
        assert f.util.digest(data)==read(f.OUT/'design.json')['inputs'][key]
        return w.CASES[key],data
    data=g.inputs(key)
    assert f.util.digest(data)==read(g.OUT/'design.json')['data'][key]
    return g.CASES[key],data


def records(mode):
    warm=mode=='warm'
    rows=[]
    stage=w if warm else g
    current=read(stage.OUT/'state.json')
    assert current['status']=='done' and len(current['fits'])==96
    assert current['design']==sha(stage.OUT/'design.json')
    assert stage.design()==read(stage.OUT/'design.json')
    old=read(f.OUT/'state.json')
    new=read(g.OUT/'state.json')
    source={}
    steps=0
    for key in (list(w.CASES) if warm else list(f.CASES)+list(g.CASES)):
        (task,k),data=case(key)
        truth=set(np.flatnonzero(data['perm']<k))
        assert len(truth)==k
        isold=key in f.CASES
        record_key=key+('-512-512-' if isold else '-')
        parent=old if isold else new
        origin=f.OUT if isold else g.OUT
        prefix=parent['fits'][record_key+'FM-PQI']['x']
        for method in (['Standard']+w.ARMS if warm else g.LABELS):
            if warm and method!='Standard':
                ident=f'{key}-{method}'
                file=w.OUT/'raw'/(ident+'.npz')
                row=current['fits'][ident]
                assert read(w.OUT/'design.json')['cases'][key]['start']==prefix
                rule='PQI'
            else:
                label='FM-PQI' if warm else method
                ident=record_key+label
                file=origin/'raw'/(ident+'.npz')
                row=parent['fits'][ident]
                assert row['x']==prefix
                assert source.setdefault((key,label.split('-')[0]),row['warm'])==row['warm']
                rule=label.split('-')[1]
            assert sha(file)==row['sha']
            with np.load(file) as a:
                trace=a['track']
                assert trace.shape==((282 if method.startswith('Early') else 188),4,256)
                scores=check_aux(trace,rule)
                np.testing.assert_array_equal(scores,a['scores'])
                steps+=len(trace)
            rows.append(dict(panel='FSB' if task in FSB else 'local',task=task,seed=key,arm=method,
                             **recovery(scores,truth),record=ident,sha=row['sha']))
    return rows,steps


def summarize(mode):
    warm=mode=='warm'
    out=w.OUT if warm else g.OUT
    rows,n=records(mode)
    arms=['Standard']+w.ARMS if warm else g.LABELS
    tasks=FSB if warm else FSB+LOCAL
    assert len(rows)==(112 if warm else 128)
    values=defaultdict(dict)
    for r in rows:
        values[r['task'],r['seed']][r['arm']]=r
    paired=[]
    for (task,seed),v in values.items():
        scores=[v[a]['recall'] for a in arms]
        if warm:
            effects={a:scores[i]-scores[0] for i,a in enumerate(arms) if i}
            effects.update(mask_given_early=scores[1]-scores[2],aux_given_noise=scores[6]-scores[5],
                           trunk_minus_first=scores[4]-scores[3])
        else:
            a,b,c,d=scores
            effects=dict(FM_given_PQI=a-c,FM_given_L1=b-d,PQI_given_FM=a-b,PQI_given_Direct=c-d,
                         interaction=(a-c)-(b-d))
        paired.append(dict(task=task,seed=seed,**{name:round(v*100,8) for name,v in effects.items()}))
    write(out/'endpoints.csv',rows)
    write(out/'paired_pp.csv',paired)
    groups=defaultdict(list)
    for row in rows:
        groups[row['task'],row['arm']].append(row)
    stats=[]
    for (task,arm),rr in groups.items():
        assert len(rr)==(4 if task in FSB else 2)
        stats.append(dict(task=task,k=rr[0]['k'],method=arm,n=len(rr),
                          mean=np.mean([r['recall'] for r in rr]),sd=np.std([r['recall'] for r in rr],ddof=1),
                          hits='/'.join(str(r['hits']) for r in rr),full=sum(r['low']==1 for r in rr),
                          ties=sum(r['tied'] for r in rr)))
    write(out/'summary.csv',stats)
    report=['# '+('M3 · Warm-up 机制配对' if warm else 'M5 · 扩展合成任务四格对照'),'',
            '每行均为固定终点 Recall@K，单位为 %。固定 256 维、512 个配对样本、一次初始化。'
            'FSB 四种机制每种 4 份数据，本地扩展每种 2 份。各任务独立求均值。'
            '同一个数据种子在不同列复用同一份 X 预训练。','',
            '| 任务 | K | '+' | '.join(arms)+' |','|---|---:|'+'---:|'*len(arms)]
    avgs={}
    for panel in ([FSB] if warm else [FSB,LOCAL]):
        for task in panel:
            ss=[np.mean([v['recall'] for v in groups[task,arm]])*100 for arm in arms]
            avgs[task]=ss
            k=groups[task,arms[0]][0]['k']
            report.append(f'| {task} | {k} | '+' | '.join(f'{v:.2f}' for v in ss)+' |')
        avg=np.mean([avgs[t] for t in panel],axis=0)
        report.append('| **'+('FSB' if panel==FSB else '本地')+'均值** | — | '+' | '.join(f'{v:.2f}' for v in avg)+' |')
    report+=['','## 配对差','',
             '单位为百分点。括号内为逐数据种子改善 / 持平 / 下降的次数。'
             +('前六项相对 Standard，末三项依次为立即 ADMM 下保留遮罩、带噪 X 下附加重建、冻结主干相对只冻结第一层。'
               if warm else 'FM 表示 FM 减 Direct，PQI 表示 PQI 减普通 gate L1。交互项为两种正则下 FM 增益之差。'),'']
    for name,panel in [('FSB',FSB)]+([] if warm else [('本地',LOCAL)]):
        report+=['| '+name+' 对照 | 平均差 | 配对结果 |','|---|---:|---:|']
        for label in effects:
            vals=np.array([r[label] for r in paired if r['task'] in panel])
            report.append(f'| {label} | {np.mean(vals):+.2f} | {sum(vals>0)}/{sum(vals==0)}/{sum(vals<0)} |')
        report+=['']
    if warm:
        report+=['Standard 先做 3000 步 Y 预热，再做 6000 步 ADMM。Early-masked 从第一步启动 ADMM，'
                 '前 3000 步仍遮列。Early-clean 立即启动且不遮列。Freeze-first 和 Freeze-trunk 分别在'
                 '预热时冻结第一层或全部四个隐藏层，随后解冻。Noisy-X 与 Joint-XY 使用相同 X 噪声；'
                 'Joint-XY 增加 X 重建损失。六种变化只针对预热，全部保留 1500 步 X 预训练。','']
    else:
        report+=['Direct 保留相同 X 预训练与时间通道，直接回归标签。两个正则都用 ADMM 求解，'
                 'L1 仅做普通软阈值，PQI 还改变动态阈值与缩放规则。固定相同 C，未分别调优。'
                 '本实验验证机制差异，不能直接替代论文 120 折。','']
    report+=['[逐例选列和真值](endpoints.csv) · [各种子命中数和完整恢复次数](summary.csv) · [配对差值](paired_pp.csv)','',
             f'新增 96 个终点，复用 {len(rows)-96} 个既有终点。共核验 {n:,} 次辅助更新，'
             f'入选边界并列 {sum(r["tied"] for r in rows)} 次。重复使用的历史结果没有重新训练。','']
    text='\n'.join(report)
    (out/'RESULTS.md').write_text(text,encoding='utf8')
    receipt=dict(endpoints=len(rows),new=96,updates=n,report_code=sha(Path(__file__)),
                 files={s:sha(out/s) for s in ['design.json','state.json','endpoints.csv','paired_pp.csv','summary.csv','RESULTS.md']})
    (out/'verified.json').write_text(json.dumps(receipt,indent=2),encoding='utf8')
    print(text)


if __name__=='__main__':
    torch.set_num_threads(1)
    assert sys.argv[1] in ('warm','grid')
    summarize(sys.argv[1])
