"""Check the Y-mask complement, keeping the failed identity out of paired results."""
from pathlib import Path
import numpy as np
from . import fm_y_remaining as runner

m,w,f,OUT,read,sha=runner.m,runner.w,runner.f,runner.OUT,runner.read,runner.sha
audit=m.audit


def report():
    state=read(runner.STATE)
    assert state['status']=='done' and state['design']==sha(runner.LOCK)
    assert read(runner.LOCK)==runner.design()
    prior=read(w.OUT/'verified.json')
    assert all(sha(w.OUT/file)==val for file,val in prior['files'].items())
    allrows,_=audit.records('warm')
    arms=['Standard','Delayed-clean','Early-masked','Early-clean','Release-2000']
    rows=[r for r in allrows if r['arm'] in arms]
    pairs=[]
    old=read(m.STATE)['fits']
    assert len(old)==21 and len(state['fits'])==10 and not old.keys()&state['fits'].keys()
    assert runner.ERROR not in old and runner.ERROR not in state['fits']
    for key in w.CASES:
        (task,k),data=audit.case(key)
        truth=set(np.flatnonzero(data['perm']<k))
        for arm in m.ARMS:
            name=key+'-'+arm
            if name==runner.ERROR:
                continue
            source,meta=(m.OUT,old[name]) if name in old else (OUT,state['fits'][name])
            p=source/'raw'/(name+'.npz')
            assert sha(p)==meta['sha'] and meta['x']==read(w.OUT/'design.json')['cases'][key]['start']
            with np.load(p) as z:
                assert z['track'].shape==(188,4,256)
                values=audit.check_aux(z['track'],'PQI')
                np.testing.assert_array_equal(values,z['scores'])
            rows.append(dict(panel='FSB',task=task,seed=key,arm=arm,**audit.recovery(values,truth),record=name,sha=meta['sha']))
        scores={r['arm']:r['recall'] for r in rows if r['seed']==key}
        assert set(arms[:4])<=set(scores)
        missing='Release-2000' not in scores
        assert missing==(key+'-Release-2000'==runner.ERROR)
        contrasts=m.effects(dict({'Release-2000':float('nan')},**scores))
        if missing:
            contrasts['release_vs_standard']=''
        pairs.append(dict(task=task,seed=key,**contrasts))
    assert len(rows)==79 and len(pairs)==16
    audit.write(OUT/'endpoints.csv',rows)
    audit.write(OUT/'paired_pp.csv',pairs)
    text=['# Y 预热遮列与 ADMM 启动时机','',
          '固定 X 预训练 1500 步和 Y 总更新 9000 步。每种机制 4 份数据，D=256，每份 512 行，单初始化。'
          '每格为平均 Recall@K（%），括号内是完全找齐的次数。延迟组从第 3001 步才加稀疏项。'
          '立即组从第 1 步加。遮列组前 3000 步遮列概率为 50%。','',
          '| 机制 | 延迟＋遮列（原版） | 延迟＋不遮 | 立即＋遮列 | 立即＋不遮 |',
          '|---|---:|---:|---:|---:|']
    for task in audit.FSB+['全部']:
        line=[]
        for arm in arms[:4]:
            group=[r for r in rows if r['arm']==arm and (task=='全部' or r['task']==task)]
            assert len(group)==(16 if task=='全部' else 4)
            line.append(f"{np.mean([r['recall'] for r in group])*100:.2f} ({sum(r['low']==1 for r in group)}/{len(group)})")
        text.append('| '+task+' | '+' | '.join(line)+' |')
    text+=['','| 配对比较 | 平均差（百分点） | 提高 / 持平 / 下降 |','|---|---:|---:|']
    for column,name in zip(list(pairs[0])[2:],['延迟时加遮列','立即时加遮列','遮列时延迟 ADMM','不遮时延迟 ADMM',
                    '前两项之差（交互）','提前解除减原版（仅 15 对）']):
        v=np.array([p[column] for p in pairs if p[column]!=''])
        assert len(v)==(15 if column=='release_vs_standard' else 16)
        text.append(f'| {name} | {v.mean():+.2f} | {sum(v>0)}/{sum(v==0)}/{sum(v<0)} |')
    text+=['','## 提前解除遮列','',
           '额外对照只在前 2000 步遮列，第 2001 到 3000 步解除遮列，之后与原版同时启动 ADMM。'
           'Ring 的 26121623 发生 CUDA 错误，无可用终点。未重试，未补值。下表两列只用完全配对的输入。','',
           '| 任务 | 配对数 | 同例原版 | 提前解除 |','|---|---:|---:|---:|']
    for task in audit.FSB+['全部']:
        keys={r['seed'] for r in rows if r['arm']=='Release-2000' and (task=='全部' or r['task']==task)}
        val=[np.mean([r['recall'] for r in rows if r['arm']==a and r['seed'] in keys])*100 for a in [arms[0],arms[-1]]]
        text.append(f'| {task} | {len(keys)} | {val[0]:.2f}% | {val[1]:.2f}% |')
    text+=['',f"复用已核对的 48 个终点。新增 31 个有效终点，独立复核 5828 次辅助更新。全部 79 个终点中有 {sum(r['tied'] for r in rows)} 次边界并列。",
           '效果限于本轮种子与更新规则。延迟启动也减少了稀疏更新次数。','',
           '[逐例记录](endpoints.csv) · [逐例对照](paired_pp.csv) · [预先定义](../../../docs/plans/PLAN_20261216_Y_MASK.md) · [中止与未启动项](../../../docs/plans/PLAN_20261216_Y_MASK_UNSTARTED.md)','']
    result='\n'.join(text)
    (OUT/'RESULTS.md').write_text(result,encoding='utf8')
    f.util.save(OUT/'verified.json',dict(files={p:sha(OUT/p) for p in ['design.json','state.json','endpoints.csv','paired_pp.csv','RESULTS.md']},
                                          parent=sha(w.OUT/'verified.json'),report=sha(Path(__file__)),updates=5828))
    print(result)
