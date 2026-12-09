"""Render fixed vs validation-selected comparisons from checked local predictions."""
from collections import Counter
from statistics import mean
import numpy as np
from check_multiclass_mlp_search import NAMES, ROOT, MC, KINDS, read, stats
from report_multiclass import DISPLAY, LABELS
from paper_table3 import main_section


def compare(rows, suffix):
    s = stats(rows,suffix)
    return (f"{100*s['flow']:.2f}% | {100*s['full']:.2f}% | {s['gap_pp']:+.2f} | "
            f"{s['wins']}/{s['ties']}/{s['losses']}")


def table(items):
    out=['| 数据集或输入 | 固定 Flow | 固定全列 | 差值 | 胜/平/负 | 选优 Flow | 选优全列 | 差值 | 胜/平/负 |',
         '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for label,rows in items:
        out.append(f"| {label} | {compare(rows,'')} | {compare(rows,'_tuned')} |")
    return out


def mlp(rows):
    labels={k:l for k,l in zip(KINDS,LABELS)}
    by_ds=[(DISPLAY[ds],[r for r in rows if r['dataset']==ds]) for ds in NAMES]
    by_kind=[(labels[k],[r for r in rows if r['kind']==k]) for k in KINDS]
    lines=['# 表 3 · 多分类的配对结果与验证集选优','',
           '每组按原始维度选列。两侧使用同一组数据与相同的 5 套 MLP 参数，分别按验证准确率选优。固定结果只使用默认配置。数值为测试准确率，差值为 Flow 减去全列的百分点。胜平负按未舍入的结果统计。六种输入共用一个数据划分。','',
           *table(by_ds+[('总体',rows)]),'','## 按额外特征汇总','',*table(by_kind),'',
           *main_section(),'','## 逐组结果','',
           '配置栏的两个编号依次为 Flow 和全列的胜出配置，编号从 0 起，见[配置表](RUN.md)。固定两列用完全相同的默认 MLP。选优后两列允许不同的获胜配置。每行的输入链接指向两侧完整的验证曲线。','',
           '| 数据集 | 额外特征 | 固定 Flow | 固定全列 | 差值 | 配置 | C 倍数 | 选优 Flow | 选优全列 | 差值 | 论文最佳 MLP |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        ds=r['dataset']
        url=f"search/{ds}/{r['case']}/trials.json"
        lines.append(f"| {DISPLAY[ds]} | [{labels[r['kind']]} {r['pct']}%]({url}) | "
                     f"{100*r['flow']:.2f}% | {100*r['full']:.2f}% | {100*(r['flow']-r['full']):+.2f} | "
                     f"{r['flow_id']} / {r['full_id']} | {r['C_multiplier']:g} | "
                     f"{100*r['flow_tuned']:.2f}% | {100*r['full_tuned']:.2f}% | "
                     f"{100*(r['flow_tuned']-r['full_tuned']):+.2f} | {100*r['paper_best']:.1f}% |")
    lines+=['','## 验证集选择分布','',
            '| 配置 | Flow 入选次数 | 全列入选次数 |','|---|---:|---:|']
    a,b=(Counter(r[k+'_id'] for r in rows) for k in ('flow','full'))
    lines += [f'| {i} | {a[i]} | {b[i]} |' for i in range(5)]
    wins=sum(r['flow_tuned']>r['paper_best'] for r in rows)
    nofs=sum(r['flow_tuned']>r['paper_full'] for r in rows)
    gauss=[r for r in rows if r['paper_lfn'] is not None]
    lines+=['',f'Flow 在 {a[3]+a[4]}/42 组采用了 0.25 倍正则。正则与 MLP 配置一起变化，单靠胜出次数无法断定正则强弱的独立作用。','',
            '## 论文参照','',
            f'调参后 Flow 有 {nofs}/42 组高于论文全列 MLP，{wins}/42 组高于各条件的论文最佳 MLP。'
            f'在有明确对应关系的 {len(gauss)} 组高斯输入上，{sum(r["flow_tuned"]>r["paper_lfn"] for r in gauss)} 组高于 LassoFlexNet 表 7。'
            '论文报告值保留三位小数，本轮的搜索预算、初始化次数也不同。以上只作数值参照。','',
            '[固定配置与论文逐项比较](../table3.md) · [汇总数据](mlp_summary.json) · [运行与复核](RUN.md) · [结果摘要](README.md)']
    return lines


def rf(rows):
    lines=['# 表 2 · 训练集内选择 Flow 正则强度','',
           '固定 X 预训练 1,500 步、Y 预热 3,000 步和 ADMM 6,000 步。对同一训练集分层保留 20% 做内部验证，按 128 棵树的组合分数选择 C。选定后在完整训练集上拟合，以原 500 棵树的设置在原测试集计分。','',
           '| 数据集 | 验证 1× | 验证 0.25× | 验证 4× | 选定倍数 | 首轮 | 选优后 | 分差 | 排名变化 | 最高基线 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for ds,r in rows.items():
        vals=' | '.join(f'{a:.6f}' for a in r['validation'])
        lines.append(f"| [{DISPLAY[ds]}](fsb/{ds}/choice.json) | {vals} | {r['factor']:g}× | "
                     f"{r['first']:.6f} | {r['score']:.6f} | {r['change']:+.6f} | "
                     f"{r['previous_rank']} → {r['rank']} / {r['n']} | {r['best']:.6f} |")
    lines+=['','三个任务按首轮结果选出，因此这次调参属于探索性复查。即使外部成绩下降，也保留验证集选出的配置。HAR 保留首次成绩。','',
            '## 四项固定划分下的完整排名','',
            'Flow 在三项上使用验证集选择的结果，HAR 使用原单次结果。括号内为该列名次，缺失的基线不参与该列排序。','']
    old=read(MC.parent/'binary-main/table2.json')
    data={}
    for ds in ['har','isolet','fashion','mnist']:
        col={r['method']:r['score'] for r in old if r['dataset']==ds}
        col['Flow']=rows[ds]['score'] if ds in rows else read(MC/'fsb/har.json')['score']
        data[ds]=col
    lines+=['| 方法 | '+' | '.join(DISPLAY[ds] for ds in data)+' |','|---|'+'---:|'*4]
    for method in ['Flow']+sorted(set().union(*(set(col) for col in data.values()))-{'Flow'}):
        cells=[]
        for ds,col in data.items():
            if method not in col:
                cells.append('—')
                continue
            value=col[method]
            rank=1+sum(v>value for v in col.values())
            if method=='Flow' and ds in rows:
                assert rank==rows[ds]['rank']
            cell=f'{value:.5f} ({rank})'
            cells.append(f'**{cell}**' if rank==1 else cell)
        lines.append('| '+method+' | '+' | '.join(cells)+' |')
    lines+=['','[首轮分数](../table2.md) · [Mice Protein 与 COIL-20 参考名次](splits.md) · [运行与复核](RUN.md) · [结果摘要](README.md)']
    return lines

def plot(rows):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt, font_manager
    from matplotlib.patches import Rectangle
    names=['Microsoft YaHei','Noto Sans CJK SC','Source Han Sans SC','SimHei']
    font=next(f for f in names if f in font_manager.get_font_names())
    plt.rcParams.update({'font.family':font,'pdf.fonttype':42,'axes.unicode_minus':False})
    ink,muted='#112b43','#446178'
    pos,neg='#006856','#a53e21'
    fig=plt.figure(figsize=(13,7.4),facecolor='white')
    ax=fig.add_axes([0,0,1,1])
    ax.set_xlim(0,13)
    ax.set_ylim(0,7.4)
    ax.axis('off')
    def label(x,y,s,size=10,c=ink,bold=False,ha='center'):
        ax.text(x,y,s,color=c,fontsize=size,fontweight='bold' if bold else 'normal',ha=ha,va='center')
    label(.36,7.02,'同一批数据上，Flow 选列后准确率变化了多少？',17.6,ink,True,'left')
    label(.36,6.59,'每格是 Flow 减去本地全列 MLP 的测试准确率差，单位为百分点。绿色表示选列后更高，橙色表示全列更高。',10.5,muted,False,'left')
    label(.36,5.13,'数据集',9.75,ink,True,'left')
    dslist=list(NAMES)
    loc={(r['dataset'],r['kind'],r['pct']):r for r in rows}
    for i,ds in enumerate(dslist):
        label(.36,4.68-.49*i,DISPLAY[ds],10.1,ink,True,'left')
    label(.36,1.12,'七项均值',10.2,ink,True,'left')
    for col,suffix in enumerate(['','_tuned']):
        first=2.21+5.39*col
        ax.plot([first-.37,first+4.51],[1.39,1.39],lw=.7,color='#98acbc')
        summ=stats(rows,suffix)
        title=['固定同一套默认 MLP','双方各试 5 个配置，按验证集选优'][col]
        label(first+2.07,6.05,title,11.7,ink,True)
        for j,kind in enumerate(KINDS):
            x=first+1.69*j
            label(x+.397,5.56,['高斯噪声','加噪副本','二阶乘积'][j],10,ink,True)
            for h,pct in enumerate((50,75)):
                cx=x+.794*h
                label(cx,5.16,f'{pct}%',9.3,muted)
                diff=[(loc[ds,kind,pct]['flow'+suffix]-loc[ds,kind,pct]['full'+suffix])*100 for ds in dslist]
                for i,v in enumerate(diff+[mean(diff)]):
                    y=4.68-.49*i if i<len(dslist) else 1.12
                    color=pos if v>0 else (neg if v<0 else muted)
                    if i<len(dslist):
                        ax.add_patch(Rectangle((cx-.383,y-.227),.766,.454,color=color,alpha=.06+.24*min(1,abs(v)/4),lw=0))
                    label(cx,y,f'{v:+.2f}'.replace('-','−') if v else '0.00',9.15,color,True)
        label(first+2.07,.69,f"平均 {summ['gap_pp']:+.2f} 个百分点    ·    {summ['wins']} 胜    {summ['ties']} 平    {summ['losses']} 负",10,ink,True)
    label(.36,.26,'50% 和 75% 是新增列占比。每组保留与原始维度相同的列数。结果来自单次初始化，同一数据集的六组共用划分。',9,muted,False,'left')
    for ext in ('png','pdf'):
        fig.savefig(ROOT/f'paired.{ext}',dpi=155,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    records=read(ROOT/'mlp_summary.json')['rows']
    assert len(records)==42
    for name,content in [('table3',mlp(records)),('table2',rf(read(ROOT/'rf_summary.json')))]:
        (ROOT/f'{name}.md').write_text('\n'.join(content)+'\n',encoding='utf8')
    plot(records)
