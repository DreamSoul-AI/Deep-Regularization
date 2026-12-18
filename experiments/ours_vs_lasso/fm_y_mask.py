"""Paired Y masks with an unpenalized 3000-update initialization."""
import csv
import json
import sys
import time
from pathlib import Path

import torch
import numpy as np

from . import report_dec16_extension as audit

w, f, sha, read = audit.w, audit.f, audit.sha, audit.read
OUT = f.OUT.parent/'fm_y_mask_20261216'
ARMS = {'Delayed-clean':0,'Release-2000':2000}
LOCK = OUT/'design.json'
STATE = OUT/'state.json'


def schedule(a,arm):
    masks=a[-1].clone()
    assert masks.ndim==2 and len(masks)==f.H==3000
    masks[ARMS[arm]:]=1.
    return (*a[:-1],masks)


def effects(v):
    a,b,c,d,e=[v[x] for x in ('Standard','Delayed-clean','Early-masked','Early-clean','Release-2000')]
    return {name:round(100*x,8) for name,x in zip(
        ('mask_delayed','mask_immediate','delay_masked','delay_clean','interaction','release_vs_standard'),
        (a-b,c-d,a-c,b-d,(a-b)-(c-d),e-a))}


def design():
    assert w.design()==read(w.OUT/'design.json')
    paths=[Path(__file__),Path(audit.__file__),w.OUT/'design.json',
           f.ROOT/'docs/plans/PLAN_20261216_Y_MASK.md',f.ROOT/'tests/ours_vs_lasso/test_fm_y_mask.py']
    return dict(sources={p.relative_to(f.ROOT).as_posix():sha(p) for p in paths},
                arms=ARMS,limit=3600,count=len(w.CASES)*2)


def run():
    fixed=read(LOCK)
    assert design()==fixed
    start=time.monotonic()
    (OUT/'raw').mkdir()
    state=dict(design=sha(LOCK),status='running',fits={},start=time.time())
    def save():
        state['elapsed']=time.monotonic()-start
        f.util.save(STATE,state)
        if state['elapsed']>fixed['limit']:
            raise TimeoutError()
    try:
        save()
        original=read(w.OUT/'design.json')
        with torch.cuda.stream(torch.cuda.Stream()):
            draws,h=f.path.schedule(512,f.D,'cuda')
            assert h==original['draws']
            for key in w.CASES:
                data=w.data_for(key)
                ref=original['cases'][key]
                assert f.util.digest(data)==ref['input']
                x,y=[torch.from_numpy(data[t]).cuda() for t in ('x','y')]
                a=f.arrays(x,y,draws)
                base=w.restored(key)
                for arm in ARMS:
                    name=key+'-'+arm
                    state['current']=name
                    save()
                    pre=f.warm(base,schedule(a,arm),'FM')
                    warm=f.util.digest(pre[0].state_dict())
                    values,model=f.sparse(pre,a,'PQI')
                    assert f.util.digest(base.state_dict())==ref['start']
                    p=OUT/'raw'/(name+'.npz')
                    with p.open('xb') as file:
                        np.savez_compressed(file,**values)
                    state['fits'][name]=dict(x=ref['start'],warm=warm,model=model,sha=sha(p))
                    save()
                    print(len(state['fits']),name,round(state['elapsed']),flush=True)
        assert len(state['fits'])==fixed['count']==32 and design()==fixed
        state['status']='done'
        save()
    except BaseException as ex:
        state.update(status='stopped',error=repr(ex))
        f.util.save(STATE,state)
        raise


def report():
    state=read(STATE)
    assert state['status']=='done' and state['design']==sha(LOCK) and design()==read(LOCK)
    prior=read(w.OUT/'verified.json')
    assert all(sha(w.OUT/file)==val for file,val in prior['files'].items())
    allrows,_=audit.records('warm')
    arms=['Standard','Delayed-clean','Early-masked','Early-clean','Release-2000']
    rows=[r for r in allrows if r['arm'] in arms]
    pairs=[]
    for key in w.CASES:
        (task,k),data=audit.case(key)
        truth=set(np.flatnonzero(data['perm']<k))
        for arm in ARMS:
            name=key+'-'+arm
            meta=state['fits'][name]
            p=OUT/'raw'/(name+'.npz')
            assert sha(p)==meta['sha'] and meta['x']==read(w.OUT/'design.json')['cases'][key]['start']
            with np.load(p) as z:
                assert z['track'].shape==(188,4,256)
                values=audit.check_aux(z['track'],'PQI')
                np.testing.assert_array_equal(values,z['scores'])
            rows.append(dict(panel='FSB',task=task,seed=key,arm=arm,**audit.recovery(values,truth),record=name,sha=meta['sha']))
        scores={r['arm']:r['recall'] for r in rows if r['seed']==key}
        assert set(scores)==set(arms)
        pairs.append(dict(task=task,seed=key,**effects(scores)))
    assert len(rows)==80 and len(pairs)==16
    audit.write(OUT/'endpoints.csv',rows)
    audit.write(OUT/'paired_pp.csv',pairs)
    text=['# Y 预热整列遮罩与 ADMM 启动时间','',
          '固定 X 预训练 1500 步和 Y 总更新 9000 步。每种机制 4 份数据，D=256，每份 512 行，单初始化。'
          '每格为平均 Recall@K（%），括号内是完全找齐的次数。延迟组从第 3001 步才加稀疏项。'
          '立即组从第 1 步加。遮列组前 3000 步遮列概率为 50%，提前解除组只遮前 2000 步。','',
          '| 机制 | 延迟＋遮列（原版） | 延迟＋不遮 | 立即＋遮列 | 立即＋不遮 | 延迟＋提前解除 |',
          '|---|---:|---:|---:|---:|---:|']
    for task in audit.FSB+['全部']:
        line=[]
        for m in arms:
            group=[r for r in rows if r['arm']==m and (task=='全部' or r['task']==task)]
            line.append(f"{np.mean([r['recall'] for r in group])*100:.2f} ({sum(r['low']==1 for r in group)}/{len(group)})")
        text.append('| '+task+' | '+' | '.join(line)+' |')
    text+=['','| 配对比较 | 平均差（百分点） | 提高 / 持平 / 下降 |','|---|---:|---:|']
    for column,name in zip(list(pairs[0])[2:],['延迟时加遮列','立即时加遮列','遮列时延迟 ADMM','不遮时延迟 ADMM',
                    '前两项之差（交互）','提前解除减原版']):
        v=np.array([p[column] for p in pairs])
        text.append(f'| {name} | {v.mean():+.2f} | {sum(v>0)}/{sum(v==0)}/{sum(v<0)} |')
    text+=['',f"复用已核对的 48 个终点。新增 32 个终点，独立复核 6016 次辅助更新。全部 80 个终点中有 {sum(r['tied'] for r in rows)} 次边界并列。",
           '效果限于本轮种子与更新规则。延迟启动也减少了稀疏更新次数。','',
           '[逐例记录](endpoints.csv) · [逐例对照](paired_pp.csv) · [预先定义](../../../docs/plans/PLAN_20261216_Y_MASK.md)','']
    result='\n'.join(text)
    (OUT/'RESULTS.md').write_text(result,encoding='utf8')
    f.util.save(OUT/'verified.json',dict(files={p:sha(OUT/p) for p in ['design.json','state.json','endpoints.csv','paired_pp.csv','RESULTS.md']},
                                          parent=sha(w.OUT/'verified.json'),updates=6016))
    print(result)


if __name__=='__main__':
    torch.set_num_threads(1)
    mode=sys.argv[1]
    if mode=='freeze':
        fixed=design()
        OUT.mkdir()
        with LOCK.open('x') as output:
            json.dump(fixed,output,indent=2)
        print('Frozen',sha(LOCK))
    elif mode=='run':
        run()
    elif mode=='report':
        report()
    else:
        raise ValueError(mode)
