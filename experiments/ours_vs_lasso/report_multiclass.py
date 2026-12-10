"""Render the two multiclass tables from the independently checked archive."""
import numpy as np
from check_multiclass_results import KINDS, ROOT, REF, NAMES, read

DISPLAY = dict(eye='Eye Movements',gesture='Gesture',covtype='Covertype',aloi='ALOI',
               helena='Helena',jannis='Jannis',otto='Otto',har='HAR',isolet='ISOLET',
               fashion='Fashion-MNIST',mnist='MNIST',mice='Mice Protein',coil20='COIL-20')
LABELS=['高斯','加噪副本','二阶乘积']


def fsb(records):
    lines=['# 表 2 补充 · 多分类选列后的随机森林评价','',
           '本表保留首轮结果，另见[固定步数下的正则强度选择与更新排名](paired/table2.md)。','',
           '每项只训练一次 Flow，选取约一半原始列。主分数是宏平均 AUROC 和宏平均 AP 的几何平均。四项固定划分的结果与[同一原表的已有预测](../binary-main/table2.md#多分类原表)比较，名次包含 Flow。','',
           '| 数据集 | 类数 | 选列 / 总列 | AUROC | AP | 主分数 | 名次 | 最佳基线 | 分差 |',
           '|---|---:|---:|---:|---:|---:|---:|---|---:|']
    for r in records:
        if not r['original']:
            continue
        ds=r['dataset']
        lines.append(f"| [{DISPLAY[ds]}](fsb/{ds}.json) | {r['classes']} | {r['k']:,} / {r['dimension']:,} | "
                     f"{r['auc']:.5f} | {r['ap']:.5f} | **{r['score']:.5f}** | {r['rank']}/{r['n']} | "
                     f"{r['leader']} {r['best']:.5f} | {r['score']-r['best']:+.5f} |")
    lines+=['','分差为 Flow 减去该项分数最高的其他方法。79 份外部预测按原始标签顺序逐一核查，缺失方法不计入分母。不同随机种子下的排名仍未知。','',
            '## 原表口径的两项参考排名','',
            '[原论文和预测文件核查](paired/splits.md)确认不同方法的测试集类别数分布有差异。下表沿用论文制表规则，分母只计有分数的方法，不纳入同划分平均排名。本地用种子 51966 做 70/30 留出。Mice Protein 仅按训练列中位数填充，COIL-20 先按文件名排序。','',
            '| 数据集 | 训练 / 留出行 | 类数 | 选列 / 总列 | AUROC | AP | 主分数 | 参考名次 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    audit=read(ROOT/'paired/split_audit.json')
    for r in records:
        if r['original']:
            continue
        ds=r['dataset']
        a=audit[ds]
        assert r['score']==a['flow']
        tie='并列 ' if a['tied'] else ''
        lines.append(f"| [{DISPLAY[ds]}](fsb/{ds}.json) | {r['rows'][0]:,} / {r['rows'][1]:,} | {r['classes']} | "
                     f"{r['k']:,} / {r['dimension']:,} | {r['auc']:.5f} | {r['ap']:.5f} | {r['score']:.5f} | "
                     f"{tie}{a['rank']}/{a['n']} |")
    lines+=['','## 固定划分下的完整排名','',
            '括号内为加入 Flow 后的名次。名次按未舍入的原始分数计算，完全相同则并列。缺失成绩记为破折号。','']
    fixed=[r for r in records if r['original']]
    board=read(REF/'table2.json')
    values={r['dataset']:{old['method']:old['score'] for old in board if old['dataset']==r['dataset']}
            for r in fixed}
    methods=sorted({m for col in values.values() for m in col})
    for r in fixed:
        values[r['dataset']]['Flow']=r['score']
    lines+=['| 方法 | '+' | '.join(DISPLAY[ds] for ds in values)+' |','|---|'+'---:|'*len(values)]
    for method in ['Flow']+methods:
        cells=[]
        for col in values.values():
            if method not in col:
                cells.append('—')
                continue
            score=col[method]
            rank=1+sum(s>score for s in col.values())
            cell=f'{score:.5f} ({rank})'
            cells.append(f'**{cell}**' if rank==1 else cell)
        lines.append('| '+method+' | '+' | '.join(cells)+' |')
    lines+=['','[运行与复核说明](RUN.md) · [选列分数、预测及配置](fsb/) · [多分类汇总](README.md)']
    return lines


def neurips(records):
    lines=['# 表 3 补充 · 七个多分类任务的扩列评估','',
           '本表保留首轮与文献的对比，另见[本地全列配对和双方各 5 个配置的验证选优](paired/table3.md)。','',
           '下表为固定配置的单次测试准确率，均以百分比表示。每项沿用原数据集的 MLP 和预处理配置。50% 表示添加与原列数相同的额外列，75% 表示添加三倍。两种设置均选择与原列数相同的列数。','',
           '| 数据集 | 类数 | 选列 | 高斯 50% | 高斯 75% | 副本 50% | 副本 75% | 乘积 50% | 乘积 75% | 均值 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    ordered=lambda ds:[next(r for r in records if r['dataset']==ds and r['kind']==kind and r['pct']==pct)
                       for kind in KINDS for pct in [50,75]]
    for ds in NAMES:
        rr=ordered(ds)
        acc=[r['accuracy'] for r in rr]
        lines.append(f"| [{DISPLAY[ds]}](neurips23/{ds}/) | {rr[0]['classes']:,} | {rr[0]['k']} | "
                     + ' | '.join(f'{v*100:.2f}' for v in acc+[np.mean(acc)])+' |')
    means=np.mean([[r['accuracy'] for r in ordered(ds)] for ds in NAMES],axis=0)
    lines+=['| 七项均值 | — | — | '+' | '.join(f'{v*100:.2f}' for v in list(means)+[np.mean(means)])+' |','',
            '## 同一输入下的论文参照','',
            '下表改用 0 至 1 的准确率。全列、Deep Lasso 和最佳 MLP 来自 [NeurIPS 2023 表 1–3 的原文记录](../binary-main/published.md)。LassoFlexNet 仅列公开表 7 的独立高斯结果。表 8 的扩列方式有歧义，未用于比较。','',
            '参考名次把本地结果插入该条件已发表的 MLP 行。最佳 MLP 包括使用全部特征的 MLP，不包含 FT-Transformer 或另列的 LassoFlexNet。论文报告经过搜索的结果，本轮固定配置、每组一次。参考名次无法用于同预算或显著性判断。原值保留三位小数，接近的名次可能受四舍五入影响。','',
            '选回原列表示入选集合包含的原始输入列数。原始列本身可能无关，加噪副本和二阶乘积也可能有预测力，因此这列不等于真特征恢复率。']
    for kind,title in zip(KINDS,LABELS):
        lines+=['',f'### {title}','','| 数据集 | 扩列占比 | 选回原列 | Flow | 全列 | Deep Lasso | 最佳 MLP | 参考名次 | LassoFlexNet |',
                '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in records:
            if r['kind']!=kind:continue
            ds,pct=r['dataset'],r['pct']
            lf='—' if r['lassoflexnet'] is None else f"{r['lassoflexnet']:.3f}"
            lines.append(f"| [{DISPLAY[ds]}](neurips23/{ds}/{kind}-{pct}.json) | {pct}% | {r['original_selected']}/{r['k']} | "
                         f"{r['accuracy']:.4f} | {r['no_fs']:.3f} | {r['reference']['Deep Lasso + MLP']:.3f} | "
                         f"{r['best']:.3f} | {r['ref_rank']}/{r['ref_n']} | {lf} |")
    lines+=['','[全部 42 组对应的 MLP 参照值](summary.json) · [协议与运行记录](RUN.md) · [多分类汇总](README.md)']
    return lines


def plot(records):
    """Each cell shows local test accuracy and its gap to the published full-input MLP."""
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt, font_manager
    from matplotlib.patches import Rectangle
    names=['Microsoft YaHei','Noto Sans CJK SC','Source Han Sans SC','SimHei']
    font=next((f for f in names if f in font_manager.get_font_names()),None)
    if font is None:
        raise RuntimeError('A Simplified Chinese font is required to redraw the plot.')
    plt.rcParams.update({'font.family':font,'pdf.fonttype':42,'axes.unicode_minus':False})
    ink,muted='#112b43','#486178'
    pos,neg='#006954','#a84425'
    fig=plt.figure(figsize=(12,8),facecolor='white')
    ax=fig.add_axes([0,0,1,1])
    ax.set_xlim(0,12)
    ax.set_ylim(0,8)
    ax.axis('off')
    def label(x,y,s,size=10,c=ink,bold=False,ha='center'):
        ax.text(x,y,s,color=c,fontsize=size,fontweight='bold' if bold else 'normal',ha=ha,va='center')
    lookup={(r['dataset'],r['kind'],r['pct']):r for r in records}
    assert len(lookup)==42
    wins=sum(1 for r in records if r['accuracy']>r['no_fs'])
    label(.41,7.58,'扩列后用 Flow 选特征的多分类准确率',18,ink,True,'left')
    label(.41,7.15,f'本地 Flow + MLP 的测试准确率在 42 组中有 {wins} 组高于论文全列 MLP。每格下方为两者相差的百分点。',11,muted,False,'left')
    label(.41,6.35,'数据集',10,ink,True,'left')
    xs=[2.98,4.42,6.02,7.46,9.06,10.50]
    for j,title in enumerate(['独立高斯噪声','原始列的加噪副本','二阶乘积']):
        label((xs[2*j]+xs[2*j+1])/2,6.67,title,11,ink,True)
        for i in range(2):
            label(xs[2*j+i],6.34,['50%','75%'][i],9.5,muted)
    for i,ds in enumerate(NAMES):
        y=5.85-i*.731
        label(.41,y+.045,DISPLAY[ds],10.5,ink,True,'left')
        k=lookup[ds,KINDS[0],50]['k']
        label(.41,y-.18,f'选 {k} 列',8.4,muted,False,'left')
        for j,x in enumerate(xs):
            r=lookup[ds,KINDS[j//2],[50,75][j%2]]
            gap=100*(r['accuracy']-r['no_fs'])
            color=pos if gap>0 else neg
            ax.add_patch(Rectangle((x-.69,y-.334),1.38,.673,color=color,alpha=.055+.15*min(1,abs(gap)/8),lw=0))
            label(x,y+.101,f"{100*r['accuracy']:.2f}%",11,ink,True)
            label(x,y-.141,f"{gap:+.2f}".replace('-','−'),9.2,color)
    label(.41,.70,'占比指新增列占全部输入的比例。每项按原始维度选列。正值表示本地得分较高，负值表示论文全列得分较高。',9.15,muted,False,'left')
    label(.41,.36,'本地使用固定配置和单个种子，论文报告调参后的结果。分差仅作参照，无法单独归因于选列。',9.15,muted,False,'left')
    for ext in ('png','pdf'):
        fig.savefig(ROOT/f'accuracy.{ext}',dpi=150,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    result=read(ROOT/'summary.json')
    for name,body in [('table2',fsb(result['fsb'])),('table3',neurips(result['neurips23']))]:
        (ROOT/f'{name}.md').write_text('\n'.join(body)+'\n',encoding='utf8')
    plot(result['neurips23'])
