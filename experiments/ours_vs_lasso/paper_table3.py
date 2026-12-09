"""Recompute the Table 3 comparisons from frozen paper values and local test results."""
import argparse
import hashlib
import json
import re
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import mean

BASE = Path(__file__).resolve().parents[2]/'docs/ours-vs-lasso'
PAIR = BASE/'multiclass/paired'
DEST = PAIR/'paper-report'
CODES = 'AL CH CO EY GE HE HI HO JA MI OT YE'.split()
DS = dict(aloi=('AL','ALOI'),covtype=('CO','Covertype'),eye=('EY','Eye Movements'),
          gesture=('GE','Gesture'),helena=('HE','Helena'),jannis=('JA','Jannis'),otto=('OT','Otto'))
KINDS = ['random_feats','corrupted_feats','secondorder_feats']
LABELS = ['独立高斯噪声','加噪副本','二阶乘积']
M = ['No FS','Univariate','Lasso','1L Lasso','AGL','LassoNet','AM','RF','XGBoost','Deep Lasso']
NP = 'https://proceedings.neurips.cc/paper_files/paper/2023/file/82f39c7409155b74d15d73b048f06771-Paper-Datasets_and_Benchmarks.pdf'
LF = 'https://raw.githubusercontent.com/mlresearch/v306/main/assets/lui26a/lui26a.pdf'
HASH = ['7ae7eda16ef0ee0aaf99c9f0c3f9ce2aebc9473a385c5d1a379c1d70b546a36d',
        '727a7dddb6317f2e3afbfb24d5c0e29b1633a7349995aee642c4b8f7bc86700b']


def read(p):
    return json.loads(p.read_bytes())


def write(p, lines):
    p.write_text('\n'.join(lines).rstrip('\n')+'\n',encoding='utf8')


def dump(p, obj):
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')


def key(r):
    return (r['table'],r['pct'],r['method'])


def verify_pdfs(paths,rows):
    """Independent row parser. Read the original column order and detect each published panel."""
    import fitz
    tab = {}
    extra = []
    for i,(p,tables) in enumerate(zip(paths,([(1,7),(2,8),(3,9)],[(7,19),(8,20)]))):
        assert hashlib.sha256(p.read_bytes()).hexdigest()==HASH[i], p
        with fitz.open(p) as pdf:
            for t,pg in tables:
                lines=pdf[pg-1].get_text(sort=True).splitlines()
                assert any(' '.join(CODES) in ' '.join(line.split()) for line in lines), (t,'columns')
                count=0
                for line in lines:
                    tokens=line.strip().split()
                    if not tokens or not ('+' in tokens or 'Ours:' in tokens):
                        continue
                    if not re.fullmatch(r'-?\d+\.\d+',tokens[-1]):
                        continue
                    n=12+(i==0)
                    label=' '.join(tokens[:-n])
                    match=re.fullmatch(r'(?:(50|75) )?(?:Ours: )?(.+)',label)
                    assert match, label
                    pct_label,method=match.groups()
                    if method not in {m+' + '+b for m in M for b in ('FT','MLP')}|{'LassoFlexNet'}:
                        continue
                    if i==0:
                        pct=int(pct_label)
                    else:
                        if method=='No FS + MLP':
                            count+=1
                        assert count in (1,2)
                        pct=[50,75][count-1]
                        assert pct_label is None or pct==int(pct_label)
                    k=(t,pct,method)
                    assert k not in tab
                    tab[k]=dict(zip(CODES,map(float,tokens[-n:][:12])))
            if i==0:
                lines=pdf[20].get_text(sort=True).splitlines()
                current=None
                xgb={}
                for line in lines:
                    heading=re.match(r'Table (1[3-5]):',line.strip())
                    if heading:
                        current=int(heading.group(1))
                    tokens=line.split()
                    if tokens[1:3]!=['XGBoost','Baseline']:
                        continue
                    assert current in (13,14,15) and len(tokens)==16
                    pct=int(tokens[0])
                    values=dict(zip(CODES,map(float,tokens[3:15])))
                    k=(current,pct)
                    assert k not in xgb or xgb[k]==values
                    xgb[k]=values
                assert len(xgb)==6
                extra=[dict(table=t,pct=pct,method='XGBoost Baseline',values=v) for (t,pct),v in xgb.items()]
    assert len(tab)==len(rows)==149 and tab=={key(r):r['values'] for r in rows}
    return extra


def milli(x):
    return int((Decimal(str(x))*1000).quantize(Decimal('1'),rounding=ROUND_HALF_UP))


def metric_pairs(rows):
    q=[(r['flow'],r['source_value']) for r in rows]
    signs=[milli(a)-milli(b) for a,b in q]
    return dict(n=len(q),flow=mean(a for a,b in q),paper=mean(b for a,b in q),
                delta_pp=100*mean(a-b for a,b in q),win=sum(s>0 for s in signs),
                tie=signs.count(0),loss=sum(s<0 for s in signs))


def inputs():
    papers=read(BASE/'binary-main/published.json')
    scores=read(PAIR/'mlp_summary.json')['rows']
    assert len(scores)==len({(r['dataset'],r['kind'],r['pct']) for r in scores})==42
    lookup={(r['dataset'],KINDS.index(r['kind'])+1,r['pct']):r for r in scores}
    return papers,lookup


def against(rows,lookup,tablemap,filters):
    cells=[]
    for row in rows:
        t,pct,m=key(row)
        if t not in tablemap or not filters(m):
            continue
        for ds,(code,_) in DS.items():
            local=lookup[ds,tablemap[t],pct]
            cells.append(dict(dataset=ds,case=local['case'],table=t,pct=pct,method=m,
                              flow=local['flow_tuned'],source_value=row['values'][code]))
    assert len({(r['table'],r['pct'],r['method'],r['dataset']) for r in cells})==len(cells)
    return cells


def grouped(rows):
    group=defaultdict(list)
    for r in rows:group[r['method']].append(r)
    return {k:metric_pairs(v) for k,v in group.items()}


def reference_rank(a,vs):
    return 1+sum(milli(v)>milli(a) for v in vs)


def calc(rows,lookup):
    mlp=against(rows,lookup,{i:i for i in (1,2,3)},lambda m:m.endswith(' + MLP'))
    assert len(mlp)==399
    rankings=[]
    for (ds,t,p),r in lookup.items():
        q=[c for c in mlp if (c['dataset'],c['table'],c['pct'])==(ds,t,p)]
        vals=[c['source_value'] for c in q]
        a=r['flow_tuned']
        assert max(vals)==r['paper_best'] and next(c for c in q if c['method']=='No FS + MLP')['source_value']==r['paper_full']
        rankings.append(dict(dataset=ds,case=r['case'],table=t,pct=p,flow=a,rank=reference_rank(a,vals),
                             n=len(vals)+1, best=max(vals),best_methods=[c['method'] for c in q if c['source_value']==max(vals)]))
    return mlp,grouped(mlp),rankings


def tbl(head,rows):
    return ['| '+' | '.join(head)+' |','|---|'+'---:|'*(len(head)-1)]+['| '+' | '.join(map(str,r))+' |' for r in rows]


def summarytable(stats, methods=None):
    rows=[]
    for name in methods or stats:
        s=stats[name]
        rows.append([name,s['n'],f"{s['paper']*100:.2f}%",f"{s['flow']*100:.2f}%",
                     f"{s['delta_pp']:+.2f}",f"{s['win']} / {s['tie']} / {s['loss']}"])
    return tbl(['论文方法','共同条件','论文均值','同条件 Flow','差值（百分点）','Flow 胜 / 平 / 负'],rows)


def main_section():
    rows,lookup=inputs()
    _,s,r=calc(rows,lookup)
    return ['## 与 NeurIPS 2023 原论文的每个 MLP 方法比较','',
            f'对应原文[表 1]({NP}#page=7)、[表 2]({NP}#page=8)、[表 3]({NP}#page=9)。同一数据集、扩列类型、占比及下游模型分别匹配。本地使用验证选优后的测试准确率。胜平负统一按原表的三位小数判断，均值和分差使用可得原数。','',
            *summarytable(s,[m+' + MLP' for m in M]),'',
            f"Flow 插入逐条件原表后，平均参考名次 {mean(x['rank'] for x in r):.2f}，50% 时共 11 个方法，75% 时共 10 个。AM 只在 50% 有分数。两个名为 RF 或 XGBoost 的行都指树模型选列、MLP 做预测。此排名只用当前七个多分类任务，不能与论文给出的 12 数据集平均名次直接对照。",'',
            '[逐项参考排名、原论文得分和其他预测器](paper-report/README.md) · [ICML 2026 表 7、8 的单独对照](paper-report/icml.md)']


def panel(rows,lookup,table,pct,kind,alternatives=None,rank=False):
    items=[r for r in rows if r['table']==table and r['pct']==pct]
    assert items
    selected=[r for r in items if r['method'].endswith(' + MLP')]
    def localrow(t,label):
        return [label]+[f"{lookup[ds,t,pct]['flow_tuned']:.5f}" for ds in DS]
    values=[]
    if kind is not None:
        values.append(localrow(kind,'Flow + MLP（本地）'))
        if rank:
            ranks=[reference_rank(lookup[ds,kind,pct]['flow_tuned'],[r['values'][code] for r in selected])
                   for ds,(code,_) in DS.items()]
            values.append(['Flow 参考名次']+[f'{i}/{len(selected)+1}' for i in ranks])
    else:
        for t,l in alternatives or []:
            values.append(localrow(t,l))
    for r in items:
        values.append([r['method']]+[f"{r['values'][code]:.3f}" for code,_ in DS.values()])
    return tbl(['方法']+[label for _,label in DS.values()],values)


def rank_report(mlp, ranks, papers, lookup):
    scores = defaultdict(dict)
    for row in mlp:
        case = scores[row['dataset'], row['table'], row['pct']]
        case['Flow'] = row['flow']
        case[row['method'].removesuffix(' + MLP')] = row['source_value']
    common = set.intersection(*(set(case) for case in scores.values()))
    assert len(scores) == 42 and len(common) == 10
    summed_ranks = {
        method: sum(reference_rank(case[method], [case[m] for m in common])
                    for case in scores.values())
        for method in common
    }
    totals = {m: sum(Decimal(str(case[m])) for case in scores.values()) for m in common}
    leaders = sorted(common, key=lambda m: (summed_ranks[m], m))
    overall = [[m, 1 + sum(v < summed_ranks[m] for v in summed_ranks.values()),
                1 + sum(v > totals[m] for v in totals.values())] for m in leaders]

    conditions = [(t, p) for t in (1, 2, 3) for p in (50, 75)]
    positions = {(r['dataset'], r['table'], r['pct']): r['rank'] for r in ranks}
    by_dataset = [[label, *[positions[ds, t, p] for t, p in conditions]]
                  for ds, (_, label) in DS.items()]
    icml = []
    for ds, (code, label) in DS.items():
        row = [label]
        for pct in (50, 75):
            others = [r['values'][code] for r in papers if r['table'] == 7 and r['pct'] == pct]
            assert len(others) == (21 if pct == 50 else 10)
            row.append(reference_rank(lookup[ds, 1, pct]['flow_tuned'], others))
        icml.append(row)
    return [
        '# 表 3 · 七个多分类数据集的名次', '',
        '## 与 NeurIPS 2023 的 MLP 方法比较', '',
        '总榜取七个数据集、六种扩列条件均有成绩的十个方法。第一列名次先在每组内排名，再按 42 组的平均名次排序。第二列按 42 组的平均测试准确率排序。组内准确率取原表精度（三位小数），同分并列。', '',
        *tbl(['方法', '按平均名次排名', '按平均准确率排名'], overall), '',
        '各条件使用该条件所有已报告的 MLP 方法。50% 有 11 个方法（含 AM 和 Flow），75% 有 10 个。', '',
        *tbl(['数据集', '高斯 50%', '高斯 75%', '加噪副本 50%', '加噪副本 75%',
              '二阶乘积 50%', '二阶乘积 75%'], by_dataset), '',
        'Flow 每组用验证集从五个 MLP 配置中选优，测试使用一个种子。原论文使用 100 次超参数搜索和十次初始化。'
        f'[NeurIPS 原表 1–3]({NP}#page=7) · [逐项成绩](neurips.md) · [本地结果](../mlp_summary.json)', '',
        '## 与 LassoFlexNet 论文表 7 的所有方法比较', '',
        '原表 7 明确使用独立高斯扩列。每组将 Flow 插入原表的全部预测器，50% 共 22 个，含 FT-Transformer，75% 共 11 个。'
        '表 8 的表题与表注对输入类型的描述冲突，只对设置可核实的表 7 列名次。', '',
        *tbl(['数据集', '高斯 50%（22 个方法）', '高斯 75%（11 个方法）'], icml), '',
        f'[LassoFlexNet 原表 7]({LF}#page=19) · [原表逐项核对](icml.md) · [Higgs 98k 二分类名次](../../../binary-main/table3.md)']


def render():
    rows,lookup=inputs()
    extra=read(DEST/'xgboost.json')
    assert len(extra)==6 and all(r['table'] in (13,14,15) for r in extra)
    mlp,summary,ranks=calc(rows,lookup)
    ft=against(rows,lookup,{i:i for i in (1,2,3)},lambda m:m.endswith(' + FT'))
    trees=against(extra,lookup,{13:1,14:2,15:3},lambda m:True)
    icml=against(rows,lookup,{7:1},lambda m:True)
    stats7=grouped(icml)
    assert len(ft)==210 and len(trees)==42 and len(icml)==217
    stats8={label:grouped(against(rows,lookup,{8:t},lambda m:m=='LassoFlexNet'))['LassoFlexNet']
            for t,label in [(2,'加噪副本'),(3,'二阶乘积')]}
    for r in ranks:
        assert r['n']==(11 if r['pct']==50 else 10)
    ranked=defaultdict(list)
    for r in ranks:ranked[r['dataset']].append(r)
    best=grouped([dict(c,method='逐条件最佳 MLP',source_value=c['best']) for c in ranks])
    complete={m:s for m,s in summary.items() if s['n']==42}
    leader=max(complete,key=lambda m:complete[m]['paper'])
    single=sorted((r for r in mlp if r['method']=='Univariate + MLP'),
                  key=lambda r:r['flow']-r['source_value'])
    largest=single[-1]
    remaining=metric_pairs(single[:-1])['delta_pp']
    # Rebuild per-dataset rankings from the original set of methods, in the fixed condition order.
    score_rows=[]
    for ds,(code,label) in DS.items():
        cells=sorted(ranked[ds],key=lambda r:(r['table'],r['pct']))
        assert len(cells)==6
        score_rows.append([label,f"{100*mean(r['flow'] for r in cells):.2f}%",
                           f"{100*mean(r['best'] for r in cells):.2f}%"]+
                          [f"{r['rank']}/{r['n']}" for r in cells])
    overview=['# 表 3 · Flow 与已发表选列方法的直接比较','',
              '[只看名次](RANKS.md) · [返回表 3](../table3.md) · [NeurIPS 原表逐项得分](neurips.md) · [LassoFlexNet 论文表 7、8](icml.md) · [汇总与逐组名次](summary.json)','',
              '七个多分类数据集、六种输入共 42 组。主比较固定下游预测器为 MLP，采用 Flow 在每组用五个候选按验证集选出的测试结果。每一行均只在双方有结果的条件上等权平均。','',
              *summarytable(summary,[m+' + MLP' for m in M]),'',
              f"在覆盖全部 42 组的原表方法中，{leader} 的均值最高，为 {100*complete[leader]['paper']:.2f}%。AM 只覆盖 21 组。"
              f"Flow 比 Univariate 的均值高 {summary['Univariate + MLP']['delta_pp']:.2f} 个百分点，只赢 {summary['Univariate + MLP']['win']} 组。"
              f"最大差值来自 {DS[largest['dataset']][1]} 的{LABELS[largest['table']-1]} {largest['pct']}% 条件，Flow 为 {100*largest['flow']:.2f}%，原文 Univariate 为 {100*largest['source_value']:.2f}%。"
              f"其余 41 组平均差值为 {remaining:+.2f} 个百分点。汇总仍保留全部条件。",'',
              '## 各数据集的六个参考名次','',
              *tbl(['数据集','Flow 均值','逐条件最高分均值','高斯 50%','高斯 75%','副本 50%','副本 75%','乘积 50%','乘积 75%'],score_rows),'',
              f"先把 Flow 与论文结果统一到小数点后三位，再以「1 + 严格更高的方法数」排名，同分并列。Flow 的平均参考名次为 {mean(r['rank'] for r in ranks):.2f}，最好第 {min(r['rank'] for r in ranks)}，未获第一。逐条件最高分采用每组得分最高的论文 MLP，可以来自不同选列器。其 42 组均值为 {100*best['逐条件最佳 MLP']['paper']:.2f}%。",'',
              '## 不同预测器的参照','',
              'NeurIPS 原论文也报告了 FT-Transformer。它只覆盖 50% 扩列，共 21 组。另有[附录表 13–15]('+NP+'#page=21)的端到端 XGBoost，覆盖全部 42 组。以下分差同时包含预测器差异，不进入上面的 MLP 排名。','',
              *summarytable(grouped(ft+trees)),'',
              '## Higgs 与回归的处理','',
              'Higgs 98k 为二分类。[Higgs 专表](../../../binary-main/table3.md)已经逐项并列同一批论文 MLP 对照。采用原定 100 次搜索和十种子复评的首轮结果，避免按测试分数挑选后续定向补跑。Higgs 使用公开代码所对应的 AUROC，单独报告。四项回归没有本地 Flow 预测，[原始负 RMSE](../../../binary-main/published.md)保留，不并入分类平均。','',
              *higgs_table(rows),'',
              '## 来源与复算','',
              f'- Cherepanova 等人，NeurIPS 2023，[*A Performance-Driven Benchmark for Feature Selection in Tabular Deep Learning*]({NP}#page=7)。原表 1–3 给出十二项任务，附录表 16–18 另列标准误。本地只用一个种子，胜平负代表报告精度下的数值比较，不是显著性检验。原文使用 100 次超参数搜索和十次初始化。见[训练与选参协议]({NP}#page=17)。',
              '- Lui 等人，ICML 2026，[*LassoFlexNet: a Flexible Neural Architecture for Tabular Data*](https://proceedings.mlr.press/v306/lui26a.html)。其 §7.1 沿用同一基准，表 7、8 的基线不与原论文重复计作新的实验。LassoFlexNet 本身是端到端预测器。',
              '- 用两份定稿 PDF 的列名、表号、扩列比例和方法行核对已有转录，149 行 × 12 个数据集的 1,788 个数值全部一致。附录端到端 XGBoost 的六行另从表 13–15 核对。原文的整体名次覆盖分类和回归共十二项，没有移用到七项多分类结果。',
              '- [生成与核验程序](../../../../../experiments/ours_vs_lasso/paper_table3.py)。在仓库根目录运行 `python experiments/ours_vs_lasso/paper_table3.py` 可从已核对的数值重建本页。可另传 `--pdfs <NeurIPS定稿PDF> <ICML定稿PDF>` 重新检查原文的页和数值。']
    write(DEST/'README.md',overview)
    write(DEST/'RANKS.md', rank_report(mlp, ranks, rows, lookup))
    orig=['# NeurIPS 2023 已报告的成绩与本地 Flow','',
          '[返回方法汇总与排名](README.md)。本页用 0 到 1 表示多分类测试准确率。原文成绩显示三位小数，Flow 显示五位。只把同一预测器的原表 MLP 行用于 Flow 的参考名次。FT 表示 FT-Transformer。','']
    for t in (1,2,3):
        for pct in (50,75):
            orig += [f'## {LABELS[t-1]} {pct}%','',f'[原论文表 {t}]({NP}#page={t+6})。','',
                     *panel(rows,lookup,t,pct,t,rank=True),'',
                     f'[附录表 {t+12} 的端到端 XGBoost]({NP}#page=21)单独列出，同名的 XGBoost + MLP 使用 MLP 做预测。','',
                     *panel(extra,lookup,t+12,pct,t),'']
    write(DEST/'neurips.md',orig)
    other=['# LassoFlexNet 原论文报告的对照','',
           '[返回方法汇总与排名](README.md)。[ICML 2026 定稿](https://proceedings.mlr.press/v306/lui26a.html)的 §7.1 对比十二个任务。这里单独核对该论文自己的数值。下列结果没有用 NeurIPS 原文的同名行替换，两个来源的重叠行也不重复计数。','',
           '## 表 7 的共同条件','',
           f'[表 7]({LF}#page=19)明确报告独立高斯输入。以下汇总七个多分类任务的 14 个扩列条件，只有 50% 的行按 7 组汇总。本地 Flow 与原表 MLP、FT 及 LassoFlexNet 分别对照。不同预测器的对照仅供参考。','',
           *summarytable(stats7,[m+' + MLP' for m in M]+[m+' + FT' for m in M]+['LassoFlexNet']),'',
           '## 表 8 的两种条件解释','',
           f'[表 8]({LF}#page=20)标题写加噪副本，注释与[附录 C.3]({LF}#page=18)写二阶乘积。与 NeurIPS 共有的 348 个基线数中，297 个吻合加噪副本表，19 个吻合二阶乘积表。该证据不能反推出 LassoFlexNet 自身用了哪组输入。下面把同一行论文数值分别与这两种本地输入对照，不纳入主排名，也不把两种解释当成两份独立结果。','',
           *summarytable(stats8),'',
           '## 两张表的逐项原始数值','',
           '以下单元为 0 到 1 的准确率。表 8 两个本地行表示两种可能对应关系。','']
    for t in (7,8):
        for p in (50,75):
            other += [f'### 原表 {t} · {p}%','',
                      *panel(rows,lookup,t,p,1 if t==7 else None,[(2,'Flow · 副本假设'),(3,'Flow · 乘积假设')]),'']
    write(DEST/'icml.md',other)
    dump(DEST/'summary.json',dict(pdfs=dict(neurips23=HASH[0],icml26=HASH[1]),primary=summary,
                                  condition_ranks=ranks,ft_reference=grouped(ft),native_xgb=grouped(trees),
                                  icml7=stats7,icml8_alternatives=stats8,
                                  rounded_rule='1 + number strictly above at 0.001 precision'))


def higgs_table(papers):
    h=read(BASE/'binary-main/table3.json')['means']['flow']
    i=0
    local=[]
    for t in (1,2,3):
        for p in (50,75):
            local.append((t,p,h[i]))
            i+=1
    rows=[['Flow（AUROC）']+[f'{a:.4f}' for _,_,a in local]+[f'{mean(h):.4f}']]
    for method in M:
        index={(r['table'],r['pct']):r['values']['HI'] for r in papers
               if r['paper']=='neurips23' and r['method']==method+' + MLP'}
        values=[index.get((t,p)) for t,p,a in local]
        rows.append([method+' + MLP']+['—' if a is None else f'{a:.3f}' for a in values]
                    +[f'{mean(values):.4f}' if None not in values else '—'])
    return tbl(['Higgs 98k','高斯 50%','高斯 75%','副本 50%','副本 75%','乘积 50%','乘积 75%','六组均值'],rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--pdfs',nargs=2,type=Path,metavar=('NEURIPS','ICML'))
    args=parser.parse_args()
    DEST.mkdir(parents=True,exist_ok=True)
    if args.pdfs:
        extra=verify_pdfs(args.pdfs,read(BASE/'binary-main/published.json'))
        dump(DEST/'xgboost.json',extra)
        print('Verified 1788 published values and 72 standalone XGBoost values against PDFs')
    render()
