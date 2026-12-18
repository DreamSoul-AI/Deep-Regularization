"""Offline audit and paired support recovery for the FSB-only baselines.

Use --verify to reproduce all tables in memory without changing any record.
Run with --audit STUDY... to verify closed studies without joining the support.
"""
import argparse
import csv
from collections import Counter
from io import StringIO
from pathlib import Path
import statistics as stats

import numpy as np

import fsb_panel as p

DEST=p.ROOT/'results/analyses/fsb_baselines_20261216'
STUDIES={'cvae':99,'mm':210,'cae':18,'cgdfs':24}
METHODS=['Flow','CGDFS','CAE-linear','MarkerMap','MM-U','MM-S','GlobalGate','ConcreteVAE']
LABELS=['Flow（已有）','CGDFS','CAE 线性解码','MarkerMap 联合','MarkerMap 无监督',
        'MarkerMap 监督','GlobalGate','ConcreteVAE']
LABEL=dict(zip(METHODS,LABELS))
PAPER_SHA='539f79741b4cacfbe11a5ac8a570f89c74b2d1a4'
ARCHIVE_SHA='193c177cf442e2bd7a18d42e879bb47aedb96c4705de35d0980a5d0e811fd2fa'


def study(key,data,locks):
    root=p.STUDIES/f'fsb_{key}_20261216'
    folder=root/'raw'
    design,start,end=[p.read(root/(f+'.json')) for f in ('design','start','done')]
    assert p.sha(root/'design.json')==start['design']
    assert end['codes']==[0]*design['workers']
    assert 0<end['end']-start['time']<=design['seconds']
    for path,digest in design['sources'].items():
        assert p.sha(p.ROOT/path)==digest
    for part in ['design','start','done']:
        locks[f'{key}/{part}']=p.sha(root/(part+'.json'))
    inputs=design['inputs']
    assert all(data[k]==v for k,v in inputs.items())
    keys=set(design.get('groups',inputs))
    assert len(keys)==STUDIES[key] and keys==set(end['records'])
    assert all({a.stem for a in folder.glob('*.'+ext)}==keys for ext in ['start','json'])
    if key=='cvae':
        assert keys==set(p.jobs())
    if key in ['cae','cgdfs']:
        assert set(inputs)=={n for n,m in data.items() if m['info']['d']==128}
    if key=='mm':
        assert set(inputs)==set(data) and set(design['order'])==keys
    for job in sorted(keys):
        file=folder/(job+'.json')
        rec=p.read(file)
        assert p.sha(file)==end['records'][job]
        fit=rec['name']
        meta=inputs[fit]
        item=meta['info']
        k,d=item['k'],item['d']
        assert rec['input']==meta['sha']
        names=[fit]
        if key=='cae':
            names=design['groups'][job]
            assert names==rec['names'] and fit==job and rec['method']=='CAE-linear'
        elif key=='mm':
            group=design['groups'][job]
            assert all(rec[n]==value for n,value in group.items())
            names=group['assess']
        else:
            assert job==fit and rec['method']=={'cgdfs':'CGDFS','cvae':'ConcreteVAE'}[key]
        assert fit in names
        if len(names)>1:
            assert rec['method'] in ['MM-U','CAE-linear'] and k==2 and len(names)==2
            for a in names:
                assert inputs[a]['info']['k']==k and inputs[a]['info']['seed']==item['seed']
                assert p.unpack(a,inputs[a])[0].tobytes()==p.unpack(fit,meta)[0].tobytes()
        scores=None
        if rec['status']=='error':
            assert 'chosen' not in rec and rec['error']
        else:
            assert p.sha(file.with_suffix('.npz'))==rec['sha']
            with np.load(file.with_suffix('.npz')) as z:
                idx=z['idx']
                assert idx.tolist()==rec['chosen']
                valid=p.subset(idx,item)
                if key in ('mm','cvae'):
                    status='accepted'
                    if not valid:
                        status='invalid_selection'
                    elif not rec['finite_parameters'] or (key=='mm' and not np.isfinite(z['scores']).all()):
                        status='nonfinite_parameters'
                    elif not np.isfinite(float(rec['validation'])):
                        status='nonfinite_validation'
                    assert rec['status']==status and rec['seed']==item['seed']
                    assert 25<=rec['epochs']<=100 and rec['training']['auto_lr']
                    if key=='mm' and status in ['accepted','nonfinite_validation']:
                        scores=z['scores']
                        assert scores.shape==(d,) and np.array_equal(np.sort(scores[idx]),np.sort(scores)[-k:])
                elif key=='cae':
                    logits,prob=z['logits'],z['prob']
                    assert logits.shape==prob.shape==(k,d) and np.isfinite(logits).all()
                    w=np.exp(logits-logits.max(axis=1,keepdims=True))
                    assert np.allclose(prob,w/w.sum(axis=1,keepdims=True),rtol=2e-5,atol=2e-7)
                    assert np.array_equal(logits.argmax(axis=1),idx)
                    status='accepted' if valid else 'duplicate'
                    if np.any((logits==logits.max(1,keepdims=True)).sum(1)>1):
                        status='tie'
                    assert status==rec['status'] and rec['threshold']==.998
                    assert float(prob.max(1).mean())==rec['mean_max']
                    assert rec['converged']==(rec['mean_max']>=.998)
                    assert p.sha(file.with_suffix('.csv'))==rec['log']
                    starts=rec['trial_starts']
                    assert starts and starts==[0,300,900,2100,4500][:len(starts)]
                    assert rec['epochs']==sum(300*2**j for j in range(len(starts)))
                    # Author fit() uses K.max without axis here. The log callback
                    # instead averages the row maxima. Audit both without refitting.
                    rec['global_max']=float(prob.max())
                    assert rec['global_max']>=rec['threshold'] or len(starts)==5
                elif key=='cgdfs':
                    scores=z['scores']
                    config=design['configs'][str(k)]
                    assert config['budget_k']==k and config['environment']['apply_shift'] is False
                    assert rec['status']=='accepted' and valid and z['replicates'].item()==100
                    for field,count in [('masks',10),('pool',500)]:
                        masks=z[field]
                        assert masks.shape==(count,d) and np.isin(masks,[0,1]).all() and np.all(masks.sum(1)==k)
                    assert np.array_equal(scores,z['masks'].mean(0))
                    assert np.array_equal(idx,np.argsort(-scores,kind='stable')[:k])
                    assert np.array_equal(np.sort(np.r_[z['train'],z['val']]),np.arange(item['n']))
                    assert np.isfinite(z['rho']).all() and np.isclose(z['rho'].sum(),1)
        for n in names:
            yield n,rec,scores,str(file.relative_to(p.ROOT).as_posix())


def score(top,truth,scores=None):
    t=set(truth)
    k=len(t)
    s=set(top)
    assert k==len(truth)==len(top)==len(s)
    hits=lo=hi=len(s & t)
    tied=''
    if scores is not None:
        assert np.isfinite(scores).all()
        level=scores[list(s)].min()
        strict=set(np.flatnonzero(scores>level))
        boundary=set(np.flatnonzero(scores==level))
        assert strict<=s and s<=strict|boundary
        spots=k-len(strict)
        tied=len(boundary)>spots
        lo=len(strict&t)+max(0,spots-len(boundary-t))
        hi=len(strict&t)+min(spots,len(boundary&t))
        assert lo<=hits<=hi
    return dict(hits=hits,recall=hits/k,low=lo/k,high=hi/k,tie=tied)


def prior(data,locks):
    verified=p.read(p.PRIOR/'verified.json')
    for part in ['coverage.csv','folds.csv']:
        value=p.sha(p.PRIOR/part)
        assert verified['files'][part]==value
        locks[part]=value
    with (p.PRIOR/'coverage.csv').open(encoding='utf8') as stream:
        old=[r for r in csv.DictReader(stream) if r['suite']=='syn']
    assert len(old)==360
    for r in old:
        if r['status']=='unstarted':
            assert r['method']=='ConcreteVAE' and r['name'] in data
            continue
        file=p.PARENT/r['record']
        assert p.sha(file)==r['digest']
        rec=p.read(file)
        assert rec['input']==data[r['name']]['sha']
        if r['status']=='accepted':
            assert rec['method']==r['method'] and rec['name']==r['name'] and np.isfinite(rec['val_loss'])
        else:
            assert r['status']=='nonfinite_validation' and 'isfinite(val)' in rec['trace'] and 'chosen' not in rec
        yield r['name'],dict(rec,status=r['status'],method=r['method']),None,file.relative_to(p.ROOT).as_posix()


def join(data,records,archive,methods=METHODS):
    assert p.sha(archive)==ARCHIVE_SHA
    table={a['case']:a for a in p.read(archive) if a['method']=='chosen'}
    assert len(table)==120
    with (p.PRIOR/'folds.csv').open(encoding='utf8') as stream:
        original={(r['name'],r['method']):r for r in csv.DictReader(stream) if r['method'] in METHODS}
    for n,m in data.items():
        ref=table[m['info']['case']]
        assert all(ref[key]==m['info'][key] for key in ['task','d','k','fold'])
        assert ref['low']==ref['high']
        records.append((n,dict(method='Flow',status='accepted',chosen=ref['top']),None,'binary-main/folds.json'))
    rows={}
    for n,rec,scores,file in records:
        method=rec['method']
        status=rec['status']
        info=data[n]['info']
        truth=table[info['case']]['support']
        top=rec.get('chosen',[])
        assert p.subset(np.asarray(truth),info)
        row={key:info[key] for key in ['name','task','d','fold','k','case']}
        row.update(method=method,status=status,top=' '.join(map(str,top)),truth=' '.join(map(str,truth)),
                   hits='',recall='',low='',high='',tie='',flagged_recall='',epochs=rec.get('epochs',''),
                   validation=rec.get('validation',rec.get('val_loss','')),converged=rec.get('converged',''),
                   mean_max=rec.get('mean_max',''),global_max=rec.get('global_max',''),record=file)
        if status=='accepted':
            assert p.subset(np.asarray(top),info)
            row.update(score(top,truth,scores))
            if method=='Flow':
                assert row['hits']==table[info['case']]['hits']
            if (n,method) in original:
                old=original[n,method]
                assert row['case']==old['case'] and row['top']==old['top'] and row['truth']==old['truth']
                assert float(old['recall'])==row['recall']
        elif status=='nonfinite_validation' and top:
            assert p.subset(np.asarray(top),info)
            row['flagged_recall']=score(top,truth,scores)['recall']
        assert (n,method) not in rows
        rows[n,method]=row
    expected={(n,m) for n in data for m in methods if data[n]['info']['d']==128 or m not in ['CGDFS','CAE-linear']}
    assert expected==set(rows)
    assert all(rows[key]['status']=='accepted' for key in original)
    return [rows[n,m] for n in data for m in METHODS if (n,m) in rows]


def average(values):
    return stats.mean(values) if values else ''


def spread(values):
    return stats.stdev(values) if len(values)>1 else ''


def summarize(rows):
    ref={r['name']:r['recall'] for r in rows if r['method']=='Flow'}
    for d in ['all',*p.WIDTHS]:
        for task in ['all',*p.TASKS]:
            for method in METHODS:
                group=[r for r in rows if r['method']==method and task in ('all',r['task']) and d in ('all',r['d'])]
                if not group or (d=='all' and method in ('CGDFS','CAE-linear')):
                    continue
                accepted=[r for r in group if r['status']=='accepted']
                values=[r['recall'] for r in accepted]
                flow=[ref[r['name']] for r in accepted]
                low=[r['low'] for r in accepted]
                high=[r['high'] for r in accepted]
                paired=[a-b for a,b in zip(values,flow)]
                flags=[r['flagged_recall'] for r in group if r['flagged_recall']!='']
                count=len(accepted)
                yield dict(d=d,task=task,method=method,planned=len(group),accepted=count,
                           nonfinite=sum(r['status']=='nonfinite_validation' for r in group),
                           other=sum(r['status'] not in ('accepted','nonfinite_validation') for r in group),
                           n_flagged_with_subset=len(flags),flagged_mean=average(flags),
                           matched_mean=average(values),matched_sd=spread(values),
                           matched_low=average(low),matched_high=average(high),
                           full_mean=average(values) if count==len(group) and low==high else '',
                           ties=sum(r['tie'] is True for r in accepted),ambiguous=sum(a!=b for a,b in zip(low,high)),
                           exact=sum(v==1 for v in values),guaranteed_exact=sum(v==1 for v in low),
                           possible_exact=sum(v==1 for v in high),zero=sum(v==0 for v in values),
                           flow_same_mean=average(flow),flow_same_sd=spread(flow),delta=average(paired),
                           delta_sd=spread(paired),delta_min=average([a-b for a,b in zip(low,flow)]),
                           delta_max=average([a-b for a,b in zip(high,flow)]))


def fmt(value):
    return '—' if value=='' else f'{value*100:.2f}'


def interval(r):
    if not r['accepted']:
        return '—'
    return f"{fmt(r['matched_low'])}–{fmt(r['matched_high'])}" if r['ambiguous'] else fmt(r['matched_mean'])


def brief(r):
    if not r['accepted']:
        return '—'
    return fmt(r['matched_mean'])+(' ± '+fmt(r['matched_sd']) if r['matched_sd']!='' else '')


def render(rows,summary):
    s={(r['d'],r['task'],r['method']):r for r in summary}
    allwidth=[m for m in METHODS if m not in ('CGDFS','CAE-linear')]
    a=s['all','all','Flow']
    c=s[128,'all','CGDFS']
    ae=s[128,'all','CAE-linear']
    v=s['all','all','ConcreteVAE']
    val=Counter(r['validation'] for r in rows if r['method']=='ConcreteVAE' and r['status']=='nonfinite_validation')
    text=['# FSB 合成任务的特征恢复基线', '',
          '2026-12-16 · [逐折选列与状态](folds.csv) · [同折对照与上下界](matched.csv) · [核验记录](verified.json)', '',
          f"在 4 个任务、5 个维度的全部 120 折上，归档 Flow 的 Recall@K 为 **{brief(a)}%**，"
          f"其中 {a['exact']} 折找齐了全部真列。两种独立的外部方法只跑了 128 维，"
          f"相同 24 折上的 Flow 为 **{brief(s[128,'all','Flow'])}%**。", '',
          '每折按命中的不同真列数除以 K 计分。XOR、Ring、Ring + XOR、Ring + XOR + Sum 的 K 依次为 2、2、4、6。'
          '下表为百分数，± 表示折间样本标准差，同一数据的六折相关，不能当成六份独立生成的数据。'
          '每个方法在这一行有效的折上计算，末列的 Flow 也只取这些折。缺折时均值只描述有效子集，不能代表完整面板。', '']
    def main_table(d,methods):
        text.extend(['| 方法 | 有效 / 计划 | 验证异常 | 其他无效 | Recall@K | 完整恢复 | 同折 Flow |',
                     '|---|---:|---:|---:|---:|---:|---:|'])
        for m in methods:
            r=s[d,'all',m]
            exact=f"{r['exact']}/{r['accepted']}" if r['accepted'] else '—'
            text.append(f"| {LABEL[m]} | {r['accepted']}/{r['planned']} | {r['nonfinite']} | {r['other']} | "
                        f"{brief(r)} | {exact} | {fmt(r['flow_same_mean'])} |")
        text.append('')
    text+=['![按维度和任务的真列恢复率及缺折数](recovery.png)', '', '## 128 维的共同面板', '']
    main_table(128,METHODS)
    exact_note=(f"完整恢复折数在 {c['guaranteed_exact']} 到 {c['possible_exact']} 之间。"
                if c['possible_exact'] else "即使每折都采用最有利的并列顺序，也没有一折找齐真列。")
    hits={m:[r['name'] for r in rows if r['method']==m and r['hits']!='' and r['hits']>0]
          for m in ('CGDFS','CAE-linear')}
    if all(len(v)==1 for v in hits.values()):
        text.extend([f"CGDFS 和 CAE 的平均召回相同。CGDFS 在 {hits['CGDFS'][0]} 命中真列，"
                     f"CAE 在 {hits['CAE-linear'][0]} 命中真列，其余各折均为零。",''])
    text.extend([f"CGDFS 的 10 条链按入选频率排序，{c['ties']} 折在 K 处并列，"
                 f"其中 {c['ambiguous']} 折会随并列处理改变召回。表中为作者原生稳定排序。"
                 f"保留所有可能的并列顺序后，平均召回为 **{interval(c)}%**。"+exact_note, ''])
    cases={r['record']:r for r in rows if r['method']=='CAE-linear'}
    assert len(cases)==18
    text.extend([f"CAE 共 18 次独立拟合，实际训练 {min(r['epochs'] for r in cases.values())} 至 "
                 f"{max(r['epochs'] for r in cases.values())} 轮。{ae['accepted']}/24 折返回互不重复的 K 列，无额外补列。"
                 f"作者 fit() 在每轮尝试结束时取全局最大概率，{sum(r['global_max']>=.998 for r in cases.values())}"
                 f" 次达到 0.998。日志按选择器分别取最大概率再求均值，仅 {sum(r['converged'] for r in cases.values())} 次达到 0.998。"
                 "逐折文件中的 converged 标记按后者计算。两项记录均保留，未改变停止条件或补跑。", '',
                 '## 五个维度的覆盖与同折比较',''])
    main_table('all',allwidth)
    shared=['MarkerMap','MM-U','MM-S']
    valid={m:{r['name']:r['recall'] for r in rows if r['method']==m and r['status']=='accepted'}
           for m in ['Flow',*shared]}
    common=sorted(set.intersection(*(set(v) for v in valid.values())))
    comparison='，'.join(f"{LABEL[m]} {fmt(average([scores[n] for n in common]))}%" for m,scores in valid.items())
    text+=[f"只取三种 MarkerMap 均有效的 {len(common)} 折，{comparison}。"
           '这些配置使用各自的学习率搜索和停止规则，差异不能单独归因于使用了标签。','',
           '### 分任务和分维度', '',
           '下表每项只显示完整组的召回均值。缺折时显示有效折数，保留并列上下界。', '',
           '| 范围 | '+' | '.join(LABEL[m] for m in allwidth)+' |','|---|'+'---:|'*len(allwidth)]
    for d,task in [('all',t) for t in p.TASKS]+[(d,'all') for d in p.WIDTHS]:
        part=[s[d,task,m] for m in allwidth]
        group=task.replace('+',' + ').upper() if d=='all' else str(d)+' 维'
        text.append('| '+group+' | '+' | '.join(interval(r) if r['accepted']==r['planned']
                    else f"{r['accepted']}/{r['planned']} 折" for r in part)+' |')
    text+=['', '### 128 维分任务的召回范围', '',
           '| 任务 | K | Flow | CGDFS（原生） | CGDFS（并列上下界） | CAE |',
           '|---|---:|---:|---:|---:|---:|']
    for t,k in p.TASKS.items():
        f,g,e=[s[128,t,m] for m in METHODS[:3]]
        cae=brief(e) if e['accepted']==6 else str(e['accepted'])+'/6 折'
        text.append(f"| {t} | {k} | {brief(f)} | {brief(g)} | {interval(g)} | {cae} |")
    text+=['', '## 如何解释未通过检查的折','',
           f"ConcreteVAE 旧记录含 6 折有效和 15 折验证损失非有限。此次补齐未启动的 99 折，21 折有效，"
           f"另 78 折的模型参数有限、选列合法，但末次验证出现 {val['inf']} 个无穷大和 {val['nan']} 个 NaN。"
           f"合计 {v['accepted']}/120 折有效，其余 {v['nonfinite']} 折都已尝试。未重跑原有失败。", '',
           '下列数值只用于分析异常。旧失败在保存选列前被拦截，缺少列集合，无法追算。'
           '新记录把已返回的 K 列另存，主表排除这些验证异常折。有效折即使零命中也照常计入。', '',
           '| 配置 | 验证异常 | 已保留选列 | 这些异常折的召回（%） |','|---|---:|---:|---:|']
    for m in allwidth:
        r=s['all','all',m]
        if r['nonfinite']:
            text.append(f"| {LABEL[m]} | {r['nonfinite']} | {r['n_flagged_with_subset']} | {fmt(r['flagged_mean'])} |")
    text+=['', '## 实验条件与边界','',
           '- [Flow](../fm_native_20261216/RESULTS.md) 取自论文归档的 chosen 行。按 case、任务、列数、K、折号和输入哈希核对。所有新方法仅使用外层拟合折，种子 51966，训练和设置选择均不读取真列。只评估选列，不追加分类器。',
           '- [CGDFS](https://github.com/arunvignesh28/cgdfs/tree/b7b02131c6ca1e3241bdcca8775baa468cef7e75) 使用作者分类实验的完整候选池与搜索配置。500 个候选，含不变性引导，100 次 bootstrap，扩散 T=100，10 条链各搜索 100 步。按拟合数据的 PCA 分四组，内部验证占 20%。关闭人为分布偏移，沿用 FSB 输入。这里没有检验因果识别或跨环境泛化。',
           '- [Concrete Autoencoders](https://github.com/mfbalin/Concrete-Autoencoders/tree/cc9ba622ac30f4c21f96cdbf2f450d591817e08b) 用原版包的 X 重建 X 和单层线性解码器。包内默认温度从 10 到 0.1，起始 300 轮，最多五次逐次翻倍。采用代码默认值，未复刻论文调参。CAE 与 ConcreteVAE 属于不同实现。',
           '- [MarkerMap 仓库](https://github.com/Computational-Morphogenomics-Group/MarkerMap/tree/f15cefe2b6737b3b0f1abf31182fe9ae6af8a980) 贡献 5 个配置。混合、无监督、监督 MarkerMap 与 GlobalGate、ConcreteVAE 并非五篇独立工作。纯监督 MarkerMap 只作选列对照。保留各自学习率搜索、25–100 轮训练与原生 markers()，学习率范围等也有差别，无法单独归因于标签。原生集合若无逐列分数，tie 留空。',
           '- 无监督 MarkerMap 与 CAE 在 XOR 和 Ring 的同一折上收到完全相同的 X、K 和种子，分别只拟合一次，再按两个任务评估。无监督 MarkerMap 的 90 次拟合对应 120 个任务折。监督 MarkerMap 独立拟合 120 次。任务折数与独立训练数分开统计。',
           '- 只用 FSB 上述四项合成任务。DAG、真实数据、旧的本地固定步数版本、通用分类器包装和八种自建机制均未混入。没有用真列选模型、挑检查点或补齐重复列。', '',
           '详细方案见 [ConcreteVAE](../../../docs/plans/PLAN_20261216_FSB_CVAE.md)、[MarkerMap](../../../docs/plans/PLAN_20261216_FSB_MM.md)、[CAE](../../../docs/plans/PLAN_20261216_FSB_CAE.md) 和 [CGDFS](../../../docs/plans/PLAN_20261216_FSB_CGDFS.md)。']
    return '\n'.join(text)+'\n'


def csv_bytes(rows):
    dst=StringIO(newline='')
    writer=csv.DictWriter(dst,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return dst.getvalue().encode('utf8')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--paper',type=Path)
    ap.add_argument('--audit',nargs='+',choices=STUDIES)
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    data=p.panel()
    locks={}
    records=list(prior(data,locks))
    for key in args.audit or STUDIES:
        items=list(study(key,data,locks))
        print(key,len(items),Counter((a['method'],a['status']) for _,a,_,_ in items),flush=True)
        records.extend(items)
    if args.audit:
        return
    archive=args.paper/'docs/ours-vs-lasso/binary-main/folds.json'
    assert p.read(p.PARENT/'design.json')['paper']==PAPER_SHA
    assert p.version(args.paper,PAPER_SHA,['docs/ours-vs-lasso/binary-main/folds.json'])
    rows=join(data,records,archive)
    assert len(rows)==768
    summary=list(summarize(rows))
    import fsb_baseline_plot as chart
    contents={'folds.csv':csv_bytes(rows),'matched.csv':csv_bytes(summary),
              'recovery.png':chart.plot(summary,LABEL),
              'RESULTS.md':render(rows,summary).encode('utf8')}
    receipt=dict(script=p.sha(Path(__file__)),plot=p.sha(Path(chart.__file__)),archive=ARCHIVE_SHA,records=locks,entries=len(rows),
                 new_fits=STUDIES,files={k:p.hashlib.sha256(v).hexdigest() for k,v in contents.items()})
    if not args.verify:
        DEST.mkdir()
        for k,value in contents.items():
            with (DEST/k).open('xb') as f:
                f.write(value)
        p.save(DEST/'verified.json',receipt)
    assert receipt==p.read(DEST/'verified.json')
    assert all(p.sha(DEST/k)==h for k,h in receipt['files'].items())
    print('Verified',len(rows),'case-method pairs and',len(summary),'comparisons')


if __name__=='__main__':
    main()
