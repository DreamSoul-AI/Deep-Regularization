"""Verify recorded ADMM iterates and compute endpoint-only paired effects."""
import csv
import json
from collections import defaultdict

import numpy as np
from . import fm_factors as f

ROOT=f.OUT


def write(name,rows):
    with (ROOT/name).open('w',encoding='utf8',newline='') as stream:
        w=csv.DictWriter(stream,list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def audit(track,rule):
    assert track.shape==(188,4,256) and np.isfinite(track).all()
    gate,norm,z,dual=track.transpose(1,0,2)
    prior=np.vstack((np.zeros_like(dual[:1]),dual[:-1]))
    np.testing.assert_allclose(prior+(gate-z),dual,rtol=2e-6,atol=2e-6)
    center=gate+prior
    c,rho=f.C,f.flow.RHO
    cut=np.clip(c/(norm+1e-8),1e-8,.5)/rho if rule=='PQI' else c/rho
    shrunk=np.sign(center)*np.maximum(0,np.abs(center)-cut)
    if rule=='PQI':
        # Independent positive-root solve by bracketing, in double precision.
        u=shrunk.astype(np.float64)
        coef=(c/rho)*np.sum(np.abs(u),axis=1)/np.maximum((np.linalg.norm(u,axis=1)+1e-8)**3,1e-10)
        lo=np.ones_like(coef)
        hi=lo+np.cbrt(coef)
        for _ in range(50):
            mid=(lo+hi)/2
            positive=mid**3-mid>coef
            lo,hi=np.where(positive,lo,mid),np.where(positive,mid,hi)
        rebuilt=u*mid[:,None]
    else:
        rebuilt=shrunk
    np.testing.assert_allclose(z,rebuilt,rtol=3e-5,atol=2e-5)
    return np.abs(gate[-1])*norm[-1]


def verify():
    state=f.read(ROOT/'state.json')
    assert state['stage']=='done' and len(state['fits'])==64
    assert f.util.sha(ROOT/'design.json')==state['design'] and f.design()==f.read(ROOT/'design.json')
    assert state['m6']==f.verify_baselines()
    records=[]
    warm={}
    prefixes={}
    for key,task in f.CASES.items():
        assert f.util.sha(ROOT/f'raw/{key}.pt')==state['prefixes'][key]
        k=2 if task=='xor' else 4
        truth=set(np.flatnonzero(f.data_for(key)['perm']<k))
        jobs=[(ny,nx,'FM-PQI') for ny,nx in f.CELLS]+[(512,512,m) for m in f.M5]
        for ny,nx,method in jobs:
            name=f'{key}-{ny}-{nx}-{method}'
            rec=state['fits'][name]
            family,rule=method.split('-')
            assert rec['stage']==('M4' if method=='FM-PQI' else 'M5')
            assert (rec['key'],rec['ny'],rec['nx'],rec['label'])==(key,ny,nx,method)
            assert warm.setdefault((key,ny,nx,family),rec['warm'])==rec['warm']
            assert prefixes.setdefault((key,nx),rec['x'])==rec['x']
            file=ROOT/f'raw/{name}.npz'
            assert f.util.sha(file)==rec['sha']
            with np.load(file) as data:
                scores=audit(data['track'],rule)
                np.testing.assert_array_equal(scores,data['scores'])
            top=np.argsort(-scores,kind='stable')[:k]
            mark=scores[top[-1]]
            sure=set(np.flatnonzero(scores>mark))
            border=set(np.flatnonzero(scores==mark))
            remaining=k-len(sure)
            lo=len(sure&truth)+max(0,remaining-len(border-truth))
            hi=len(sure&truth)+min(remaining,len(border&truth))
            hit=len(truth.intersection(top))
            assert lo<=hit<=hi
            records.append(dict(task=task,seed=key,nY=ny,nX=nx,method=method,k=k,hits=hit,
                                recall=hit/k,low=lo/k,high=hi/k,tie=len(border)>remaining,
                                top=' '.join(map(str,top)),truth=' '.join(map(str,sorted(truth)))))
    assert len(prefixes)==24 and len(warm)==48
    return records


def main():
    records=verify()
    write('endpoints.csv',records)
    cells=defaultdict(list)
    by={}
    for row in records:
        key=row['task'],row['nY'],row['nX'],row['method']
        cells[key].append(row)
        by[(row['seed'],)+key[1:]]=row
    stats=[]
    for (task,y,x,method),rows in cells.items():
        assert len(rows)==4
        rec=[r['recall'] for r in rows]
        stats.append(dict(task=task,nY=y,nX=x,method=method,recall=np.mean(rec),sd=np.std(rec,ddof=1),
                          low=np.mean([r['low'] for r in rows]),high=np.mean([r['high'] for r in rows]),
                          full=sum(r['low']==1 for r in rows),hits='/'.join(str(r['hits']) for r in rows)))
    write('means.csv',stats)
    diff=[]
    for seed,task in f.CASES.items():
        def cell(ny,nx,m='FM-PQI'):
            return by[seed,ny,nx,m]
        def record(tag,terms):
            def total(k):
                return sum(a*r['recall' if k=='recall' else k if a>0 else ('high' if k=='low' else 'low')]
                           for a,r in terms)*100
            diff.append(dict(task=task,seed=seed,contrast=tag,delta_pp=total('recall'),
                             low_pp=total('low'),high_pp=total('high')))
        for y,x in f.CELLS:
            if x!=y:
                record(f'Y{y} X{x}-{y}',[(1,cell(y,x)),(-1,cell(y,y))])
        for x in (512,4096):
            record(f'X{x} Y512-64',[(1,cell(512,x)),(-1,cell(64,x))])
        record('X4096-512 × Y512-64',[(1,cell(512,4096)),(-1,cell(512,512)),
                                         (-1,cell(64,4096)),(1,cell(64,512))])
        a,b,c,d=[cell(512,512,m) for m in ['FM-PQI',*f.M5]]
        for tag,pos,neg in [('PQI / FM−Direct',a,c),('L1 / FM−Direct',b,d),
                            ('FM / PQI−L1',a,b),('Direct / PQI−L1',c,d)]:
            record(tag,[(1,pos),(-1,neg)])
        record('FM × PQI',[(1,a),(-1,c),(-1,b),(1,d)])
    write('paired.csv',diff)
    lines=['# 少标签迁移与四格消融','',
           '256 维，两任务各 4 份新数据。以固定终点 Recall@K 为唯一成功指标。'
           '下表命中数按数据种子升序，XOR 选 2 列，Ring+XOR 选 4 列。每份数据只有一次初始化。','',
           '## M4 · 固定标签，只增加 X','',
           'X 行数包含所有带标签行。每个标签预算内按行嵌套，配对共享列置换、初始化、训练步数、'
           'Y 抽样及遮罩。额外行只向 X 去噪提供输入。','',
           '| 任务 | 有 Y | 可用 X | Recall@K | 逐例命中 | 找齐 |','|---|---:|---:|---:|---|---:|']
    for r in stats:
        if r['method']=='FM-PQI':
            lines.append('| {task} | {nY} | {nX} | {recall:.2%} | {hits} | {full}/4 |'.format(**r))
    lines+=['','## M5 · 生成式目标 × 稀疏方法','',
            '固定 nX=nY=512。Direct 使用同一 X 预训练，Y 路径直接回归 ±1。L1 对 gate 副本做普通软阈值。'
            '两种正则共用 C，未分别优化，比较包含动态阈值和 PQI 缩放的整体差异。','',
            '| 任务 | 方法 | Recall@K | 逐例命中 | 找齐 |','|---|---|---:|---|---:|']
    for r in stats:
        if r['nY']==r['nX']==512:
            lines.append('| {task} | {method} | {recall:.2%} | {hits} | {full}/4 |'.format(**r))
    lines+=['','## 配对变化（百分点）','',
            '正负号按前项减后项。FM × PQI 等于 PQI 下的 FM 增益减去 L1 下的 FM 增益。'
            '括号内依次为改善、持平、下降的数据份数。','',
            '| 对照 | XOR | Ring+XOR |','|---|---:|---:|']
    for tag in dict.fromkeys(row['contrast'] for row in diff):
        nums=[]
        for task in ['xor','ring+xor']:
            a=np.array([r['delta_pp'] for r in diff if r['task']==task and r['contrast']==tag])
            assert len(a)==4
            nums.append(f'{np.mean(a):+.2f} ({sum(a>0)}/{sum(a==0)}/{sum(a<0)})')
        lines.append('| '+tag+' | '+' | '.join(nums)+' |')
    lines+=['','## 核验和范围','',
            f"共 64 个唯一终点，边界并列 {sum(r['tie'] for r in records)} 次，表中按稳定顺序计分，"
            '上下界另存。24 个 X 预训练状态、48 个 Y 预热状态，复用相同前缀。'
            '每个终点核对全部 188 次近端及对偶更新，总计 12,032 次。'
            '重新计算 A|g| 并与冻结结果逐列核对。仅为小规模开发证据，不能推断未测分布、初始化或调参后的表现。','',
            '[逐例真列、选列与并列界限](endpoints.csv) · [分组均值与标准差](means.csv) · '
            '[逐例配对差](paired.csv) · [预定协议](../../../docs/plans/PLAN_20261216_FM_FACTORS.md)','']
    summary='\n'.join(lines)
    (ROOT/'RESULTS.md').write_text(summary,encoding='utf8')
    print(summary)
    receipt=dict(fits=64,prox=12032,files={name:f.util.sha(ROOT/name) for name in
                                          ['design.json','state.json','endpoints.csv','means.csv','paired.csv','RESULTS.md']})
    (ROOT/'verified.json').write_text(json.dumps(receipt,indent=2),encoding='utf8')


if __name__=='__main__':
    main()
