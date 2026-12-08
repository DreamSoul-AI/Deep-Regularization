"""Rebuild the three tables. Keep published, local and unmatched cells separate."""
import hashlib
import json
import re
from pathlib import Path
import fitz
import numpy as np
from sklearn.metrics import roc_auc_score
from audit_higgs_tables import DATASETS, NEUR_SHA, extract

ROOT = Path('docs/ours-vs-lasso')
H = ROOT/'neurips23-higgs'
OUT = ROOT/'binary-main'
OUT.mkdir(parents=True, exist_ok=True)
CACHE = Path('.tmp/binary-main')
HHEAD = ['高斯 50%', '高斯 75%', '副本 50%', '副本 75%', '乘积 50%', '乘积 75%']
NAMES = ['ALOI','California Housing','Covertype','Eye Movements','Gesture Phase Prediction',
         'Helena','Higgs 98k','House 16H','Jannis','Microsoft','Otto','Year']
METHODS = ['flow','all','flex','univariate','lasso','rf','xgb','1L','AGL','DeepLasso','LassoNet','AM']
LABELS = ['Flow + gate + ADMM','全列','LassoFlexNet 本地复现','Univariate','Lasso','RF','XGBoost',
          '1L Lasso','AGL','Deep Lasso','LassoNet','AM']


def read(path):
    return json.loads(path.read_bytes())


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf8')


def write(path, lines):
    path.write_text('\n'.join(lines)+'\n', encoding='utf8')


def table(head, rows):
    return ['| '+' | '.join(head)+' |', '|---|'+'---:|'*(len(head)-1)] + [
        '| '+' | '.join(map(str, row))+' |' for row in rows]


def published():
    refs = read(H/'published.json')
    lines = ['# 表 3 附表 · 原论文逐格报告值', '',
             '12 项按两篇论文共同的列顺序排列。HI 是本轮唯一重跑的二分类数据。CH、HO、MI、YE 报告负 RMSE，其余为分类。'
             '表注将分类指标称为准确率，公开代码对二分类神经网络计算 AUROC。这里只转录原数，不跨数据集平均。', '',
             ' · '.join(f'{a} 为 {b}' for a,b in zip(DATASETS,NAMES)), '']
    records = []
    for key, pdf, expected in [('neurips23','.tmp/claim-neurips23.pdf',NEUR_SHA),
                               ('icml26','.tmp/neurips23-lui26a.pdf',refs['icml26']['pdf_sha256'])]:
        paper = refs[key]
        assert hashlib.sha256(Path(pdf).read_bytes()).hexdigest()==expected
        with fitz.open(pdf) as doc:
            for i,(number,page) in enumerate(zip(paper['tables'],paper['pages'])):
                rows = extract(doc, page, paper['values'], i*2)
                if key == 'icml26':
                    native = []
                    for line in doc[page-1].get_text(sort=True).splitlines():
                        nums = re.findall(r'-?\d+\.\d+', line)
                        if 'LassoFlexNet' in line and len(nums)==12:
                            native.append(list(map(float,nums)))
                    assert len(native)==2
                    for j,p in enumerate([50,75]):
                        assert native[j][6] == paper['values']['LassoFlexNet'][i*2+j]
                        rows[p,'LassoFlexNet'] = native[j]
                condition = {1:'独立高斯',2:'加噪副本',3:'二阶乘积',7:'独立高斯',8:'输入定义有歧义'}[number]
                lines += [f"## [{key} 表 {number}]({paper['source']}#page={page}) · {condition}", '']
                if number == 8:
                    lines += ['这两行 LassoFlexNet 数值仅列一次。与原表比较的 348 个基线格中，297 格与加噪副本表一致，'
                              '19 格与二阶乘积表一致。[逐格核对](../neurips23-higgs/CLAIMS.md)', '']
                display = []
                for (pct,method), vals in sorted(rows.items(), key=lambda x:x[0][0]):
                    display.append([f'{pct}% {method}', *[f'{x:.3f}' for x in vals]])
                    records.append(dict(paper=key, table=number, pct=pct, method=method, condition=condition,
                                        values=dict(zip(DATASETS,vals))))
                lines += table(['设置', *DATASETS], display)+['']
    assert len(records)==149 and sum(len(r['values']) for r in records)==1788
    write(OUT/'published.md',lines)
    dump(OUT/'published.json',records)


def numbers(values, sd=None):
    return ['—' if v is None else f'{v:.4f}'+(f' ± {sd[i]:.4f}' if sd is not None else '')
            for i,v in enumerate(values)]


def higgs(strict=False):
    published()
    tuned = read(H/'tuned'/'summary.json')
    assert tuned['n_trials']==1200 and tuned['seeds']==list(range(10))
    data = tuned['results']
    refs = read(H/'published.json')
    mlp = {m.split(' + ')[0]:v for m,v in refs['neurips23']['values'].items() if m.endswith(' + MLP')}
    assert len(mlp)==10
    means = {}
    paper = []
    for label in ['flow','all']:
        vals = [r[label]['auc'] for r in data]
        for r in data:
            block = r[label]
            assert np.isclose(np.mean(block['per_seed']),block['auc'])
            assert np.isclose(np.std(block['per_seed'],ddof=1),block['sd'])
            assert len(block['per_seed'])==10
        means[label]=vals
        paper.append([('Flow' if label=='flow' else '全列')+' · 本地搜索',
                      *numbers(vals),f'{np.mean(vals):.4f}'])
    for label, vals in mlp.items():
        paper.append([label+' · 原文', *['—' if v is None else f'{v:.3f}' for v in vals],
                      '—' if None in vals else f'{np.mean(vals):.4f}'])
    rank, details = [], []
    for i, r in enumerate(data):
        values = {m:v[i] for m,v in mlp.items() if v[i] is not None}
        best = max(values.values())
        ours = means['flow'][i]
        assert np.isclose(best, r['paper_best'])
        assert sum(x>y for x,y in zip(r['flow']['per_seed'],r['all']['per_seed']))==r['wins']
        ahead = sum(v>ours for v in values.values())
        rank.append(ahead+1)
        details.append([HHEAD[i],f"{ours:.4f} ± {r['flow']['sd']:.4f}", f"{r['delta_all']:+.4f}",
                        f'{best:.3f}',f'{ours-best:+.4f}',f'{ahead+1}/{len(values)+1}'])
    lines = ['# 表 3 · Higgs 98k 加入额外特征后的测试 AUROC', '',
             '训练、验证、测试划分和输入生成固定。每种输入下，Flow 选 28 列与全列 MLP 各做 100 次验证搜索，'
             '再按种子 0–9 训练，报告均值和样本标准差。六种输入来自同一数据集。', '',
             *table(['输入','Flow + MLP','相对本地全列','原表最佳 MLP','相对原表最佳','参考名次'],details),'',
             '参考名次只把本地 Flow 插入该列原论文 MLP 行，按公布数值计算。外部只保留三位小数，'
             '与本地分数相差 0.0005 以内时，舍入就可能改变顺序。论文没有配对种子，名次不能解释为显著差异。', '',
             '## 同一方法在六列上的表现', '', *table(['方法',*HHEAD,'均值'],paper),'',
             '## 固定 MLP 的本地对照', '',
             '下表使用同一组默认 MLP 超参数、相同划分和种子 0、1、2。一次拟合选列器后固定 28 列，'
             '仅重训下游 MLP。所有选择器只使用训练或验证信息。AM 沿用原表，只列 50% 设置。'
             '本地实现的参数与训练预算见[训练入口](../../../experiments/ours_vs_lasso/main_higgs.py)。', '']
    local = {}
    rows = []
    for m, label in zip(METHODS,LABELS):
        cells, sds, seed_runs = [], [], []
        for i,r in enumerate(data):
            path = OUT/'higgs'/f"{r['case']}-{m}-mlp.json"
            if not path.exists():
                if strict and not (m=='AM' and i%2):
                    raise FileNotFoundError(path)
                cells.append(None)
                sds.append(None)
                seed_runs.append(None)
                continue
            obj = read(path)
            assert [t['model_seed'] for t in obj['results']]==[0,1,2]
            with np.load(path.with_suffix('.npz')) as f, np.load(H/'claims'/f"{r['case']}-flow.npz") as ref:
                assert np.array_equal(ref['test'], f['ids']) and np.array_equal(ref['labels'], f['y'])
                scores = [float(roc_auc_score(f['y'],z)) for z in f['logits']]
            assert np.allclose(scores, [t['auroc'] for t in obj['results']],rtol=0,atol=1e-12)
            cells.append(float(np.mean(scores)))
            sds.append(float(np.std(scores,ddof=1)))
            seed_runs.append(scores)
        local[m] = dict(values=cells, sd=sds, by_seed=seed_runs)
        rows.append([label,*numbers(cells), '—' if None in cells else f'{np.mean(cells):.4f}'])
    lines += table(['选列方法',*HHEAD,'均值'],rows)+['']
    if all(None not in local[m]['values'] for m in ['flow','flex']):
        a = np.array(local['flow']['by_seed'])
        b = np.array(local['flex']['by_seed'])
        lines += [f'同一个 MLP 下，Flow 相比本地 LassoFlexNet 选列平均差 {np.mean(a-b):+.4f}，'
                  f'在 {int((a>b).sum())}/18 对下游种子中更高。[各次预测及配置](higgs/)', '']
    native = []
    for r in data:
        path = H/'flex'/f"{r['case']}-native.json"
        native.append(read(path)['auroc'] if path.exists() else None)
    v = refs['icml26']['values']['LassoFlexNet']
    lines += ['## LassoFlexNet 端到端结果', '',
              *table(['来源',*HHEAD],[['本地复现 · 单种子', *numbers(native)]]),'',
              f'原文表 7 独立高斯为 {v[0]:.3f} 和 {v[1]:.3f}。表 8 为 {v[2]:.3f} 和 {v[3]:.3f}，'
              '输入定义仍有歧义，未计入两套名次。端到端结果与统一 MLP 的选列比较分开。', '',
              '[12 项任务与全部论文行](published.md) · [原始指标和输入核对](../neurips23-higgs/CLAIMS.md) · '
              '[搜索配置与种子](../neurips23-higgs/TUNED.md)']
    write(OUT/'table3.md',lines)
    dump(OUT/'table3.json',dict(means=means,reference_ranks=rank,local=local,native=native))
    print('Published cells',1788,'Higgs',np.mean(means['flow']),rank,flush=True)


if __name__=='__main__':
    higgs(strict=True)
