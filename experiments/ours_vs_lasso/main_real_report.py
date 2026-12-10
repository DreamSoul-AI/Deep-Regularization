"""Independent ranking from full-data RF replays, including locally filled original gaps."""
import csv
import shutil
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from main_tables import OUT, ROOT, CACHE, dump, read, write, table

DATASETS = ['arcene','madelon','dexter','dorothea','gisette','fashion','isolet','mice','har','mnist','coil20']
NO_RANK = {'mice','coil20'}
FLOW = 'Flow'
FLEX = 'LassoFlexNet'


def real():
    if np.__version__ != '1.24.4':
        raise RuntimeError('Use the RF replay environment for the original tied-score ordering')
    rows, data = [], {}
    for folder in ['full','refit']:
        with (OUT/folder/'scores.csv').open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                ds,m = r['dataset'],r['method']
                if r['source']=='local':
                    m = FLOW if m.startswith('Ours') else FLEX
                if not r['score']:
                    continue
                key = (m,ds)
                if folder=='full' and m==FLOW:
                    data[('default',ds)] = float(r['score'])
                    continue
                if folder=='refit':
                    data[key] = float(r['score'])
                    rows.append(dict(method=m,dataset=ds,score=data[key],source=r['source'],
                                     split=r['test_labels_sha256']))
    control = read(ROOT/'real-benchmark'/'rf-evaluation-check.json')
    assert all(control['datasets'][ds]['identical_probabilities'] for ds in DATASETS[:5])
    for file in sorted((OUT/'extra').glob('*.json')):
        rec=read(file)
        m,ds=rec['method'],rec['dataset']
        assert (m,ds) not in data and rec['test_hash']==next(r['split'] for r in rows if r['dataset']==ds)
        with np.load(file.with_suffix('.npz')) as fit, np.load(file.with_name(file.stem+'-pred.npz')) as pred:
            assert np.array_equal(np.argsort(fit['scores'])[-rec['k']:],pred['selected'])
            auc=roc_auc_score(pred['y'],pred['prob'])
            ap=average_precision_score(pred['y'],pred['prob'])
            assert np.allclose([auc,ap],[rec['auroc'],rec['aupr']])
        data[m,ds]=rec['score']
        rows.append(dict(method=m,dataset=ds,score=data[m,ds],source='supplement',split=rec['test_hash']))
    methods=[FLOW,FLEX]+sorted({r['method'] for r in rows}-{FLOW,FLEX})
    assert len(methods)==23 and all((m,d) in data for m in (FLOW,FLEX) for d in DATASETS[:5])
    stat = {}
    for r in rows:
        d = r['dataset']
        vals = [data[m,d] for m in methods if (m,d) in data]
        rank = 1+sum(v>r['score'] for v in vals) if d not in NO_RANK else None
        r.update(rank=rank,n=len(vals))
        stat[r['method'],d]=r
    summary,validation = [],[]
    for ds in DATASETS[:5]:
        r=stat[FLOW,ds]
        best=max((data[m,ds],m) for m in methods[1:] if (m,ds) in data)
        original=data['default',ds]
        if ds=='dorothea':
            multiplier=1.
        else:
            choice=read(CACHE/f'{ds}-choice.json')
            multiplier=choice['factor']
            assert multiplier==float(max(choice['values'],key=choice['values'].get))
            for key,v in choice['values'].items():
                path=CACHE/f'{ds}-inner-{float(key)}.npz'
                with np.load(path) as z:
                    assert not np.intersect1d(z['hold'],z['rows']).size
                    auc=roc_auc_score(z['y'],z['prob'])
                    ap=average_precision_score(z['y'],z['prob'])
                    assert abs(np.sqrt(auc*ap)-v)<1e-12
                shutil.copy2(path, OUT/'refit'/'evidence'/path.name)
            validation.append(choice)
        cfg=read(OUT/'refit'/'evidence'/f'{ds}-flow.json')
        if 'selector_train' in cfg:
            assert cfg['train']==cfg['selector_train']
        else:
            # Legacy GISETTE predates row manifests. Match its archived full-data fit.
            assert ds=='gisette' and cfg['train']==6000 and cfg['config']['batch_size']==256
            name='gisette-flow.npz'
            assert (OUT/'refit'/'evidence'/name).read_bytes()==(ROOT/'real-benchmark'/'full'/'evidence'/name).read_bytes()
        assert abs(cfg['config']['penalty']-.021935347467660904*multiplier)<1e-12
        assert cfg['config']['x_steps']==1500 and cfg['config']['admm_steps']==6000
        summary.append([ds, cfg['k'], f'{multiplier:g}×', f'{original:.5f}',f"{r['score']:.5f}",
                        f"{r['rank']}/{r['n']}",f'{data[FLEX,ds]:.5f}', f'{best[1]} {best[0]:.5f}',
                        f"{r['score']-best[0]:+.5f}"])
    def cell(m,d):
        if (m,d) not in stat:
            return '—'
        r=stat[m,d]
        return f"{r['score']:.5f}"+(f" ({r['rank']})" if r['rank'] else '')+(' *' if r['source']=='supplement' else '')
    body=['# 表 2 · 原划分上的随机森林评价', '',
          '主分数为 AUROC 与平均精确率的几何平均。每个选择器使用完整官方训练集，LassoFlexNet 从中再留 20% 选模型。'
          '最终随机森林都在完整官方训练集上拟合。默认配置只用于对照，每项只给验证选定的 Flow 排一次名。','',
          *table(['任务','选列数','正则倍数','默认 Flow','主表 Flow','名次','LassoFlexNet','最佳对照','距最佳'],
                 summary),'','## 二分类', '',
          *table(['方法',*DATASETS[:5]],[[m,*[cell(m,d) for d in DATASETS[:5]]] for m in methods]),'',
          '星号表示在原档案空缺处本地补跑的基线。其余已有方法由官方逐样本预测重算。空格以破折号标出，'
          '不作零分。原始 RF 基线在锁定环境下重放，五项逐样本概率均与归档相同。', '',
          'DEXTER 的 20,000 列中有 12,249 列在训练集上恒为零。原版 Pearson mRMR 至多有 7,751 个有效候选，'
          '不足 10,000 列。三组小规模原版调用都在候选耗尽后返回标签列作为占位，无法转为特征索引。'
          '已停止这项全量拟合。[输入统计与原版报错](dexter-mrmr-check.json)', '',
          'DOROTHEA 的 CAE、FSNet、mRMR、DeepPINK 没有原始成绩。按原参数展开的选择矩阵、'
          '网络参数或成对特征矩阵超过本机可用内存，本轮没有重训这四项。', '',
          '## 多分类原表', '',
          *table(['方法',*DATASETS[5:]],[[m,*[cell(m,d) for d in DATASETS[5:]]] for m in methods[2:]]),'',
          'Mice Protein 和 COIL-20 不同方法的留出标签序列不同，不给跨划分排名。', '',
          '[全量默认结果](full/README.md) · [验证选定后的原档案比较](refit/README.md) · [完整排名数据](table2.json) · '
          '[RF 重放检查](../real-benchmark/rf-evaluation-check.json) · [调参记录](validation.json)']
    write(OUT/'table2.md',body)
    dump(OUT/'table2.json',rows)
    dump(OUT/'validation.json',validation)
    print(*summary,sep='\n')


if __name__=='__main__':
    real()
