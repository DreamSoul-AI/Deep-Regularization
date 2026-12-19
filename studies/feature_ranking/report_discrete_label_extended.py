"""Verify real multiclass and high-dimensional discrete Flow paired results."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean,stdev

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .prepare_discrete_label_comparison import fingerprint


ARMS = ('direct_ce','gaussian_endpoint_mse','discrete_posterior_ce')
LABELS = ('CE + ADMM','Gaussian Flow + ADMM','Discrete Flow + ADMM')
COLORS = ('#626b78','#218aab','#c26834')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_csv(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_selection(record):
    candidates=record['candidates']
    chosen=min(range(len(candidates)),key=lambda j:candidates[j]['validation_loss'])
    assert record['selected_index']==chosen
    candidate=candidates[chosen]
    assert record['selected']==candidate
    assert record['selected_c']==candidate['c']
    score=np.asarray(candidate['scores'])
    assert np.allclose(score,np.asarray(candidate['A'])*np.abs(candidate['gate']),rtol=1e-6,atol=2e-7)
    assert len(candidates)==3
    assert all(c['training']['steps']==6000 for c in candidates)
    order=np.argsort(-score,kind='stable')
    meta=record['contract']['metadata']
    if 'support' in meta:
        ranks=(np.argsort(order)[meta['support']]+1).tolist()
        assert ranks==candidate['truth_ranks']
        assert sum(r<=2 for r in ranks)==candidate['top2_hits']
    else:
        assert candidate['columns']==sorted(order[:54].tolist())
    return candidate


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reference512',type=Path,default=Path('.tmp/discrete-label-gpu-20261219-r2'))
    parser.add_argument('--downstream-reference',type=Path,default=Path('.tmp/downstream-wide-matrix-20261217'))
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    protocol=read(args.input/'protocol.json')
    assert read(args.input/'completed.json')['status']=='completed'
    for name,digest in protocol['sources'].items():
        assert sha256(Path(name).read_bytes()).hexdigest()==digest,f'Changed runtime source: {name}'
    real=[]
    real_detail=[]
    selector_detail=[]
    for expansion in ('random_feats','secondorder_feats'):
        for fraction in (50,75):
            name=f'covtype-{expansion}-{fraction}'
            folder=args.input/name
            contracts={}
            selections={}
            values={}
            for arm in ARMS:
                record=read(folder/f'{arm}.json')
                selected=verify_selection(record)
                selections[arm]=selected['columns']
                meta=record['contract']['metadata']
                contracts[arm]=meta
                group=[]
                for seed in (1,2,3):
                    result=read(folder/'downstream'/f'{arm}-seed{seed}.json')
                    contract=result['contract']
                    assert contract['columns']==selected['columns']
                    assert contract['metadata']==meta
                    assert contract['epochs']==[5,20,40] and contract['seed']==seed
                    epoch=max(result['validation'],key=lambda item:item['scores']['accuracy'])['epoch']
                    assert result['selected_epoch']==epoch
                    baseline=read(args.downstream_reference/name/f'all-seed{seed}.json')
                    assert baseline['contract']['init']==contract['initial_weights_sha256']
                    baseline_streams=[(r['batch_rng'],r['dropout']) for r in baseline['result']['validation']]
                    actual_streams=[(r['batch_rng'],r['dropout']) for r in result['validation']]
                    assert actual_streams==baseline_streams
                    accuracy=result['test']['accuracy']
                    group.append(accuracy)
                    real_detail.append(dict(condition=name,arm=arm,seed=seed,accuracy=accuracy,
                                            selected_epoch=epoch,selected_c=record['selected_c'],
                                            initial_weights_sha256=contract['initial_weights_sha256'],
                                            columns=selected['columns']))
                values[arm]=group
                selector_detail.append(dict(condition=name,arm=arm,selected_c=record['selected_c'],
                                            selected_columns=selected['columns'],
                                            selected_original=sum(j<54 for j in selected['columns']),
                                            x_only_native_accuracy=record['outer_x_only']['x_only_label_accuracy']))
            assert contracts[ARMS[0]]==contracts[ARMS[1]]==contracts[ARMS[2]]
            for seed in (1,2,3):
                ids=[r['initial_weights_sha256'] for r in real_detail if r['condition']==name and r['seed']==seed]
                assert len(set(ids))==1
            row=dict(condition=name,width=meta['expanded_width'],budget=54,
                     all_columns=[read(args.downstream_reference/name/f'all-seed{s}.json')['result']['test']['accuracy'] for s in (1,2,3)],
                     values=values,
                     discrete_minus_continuous_pp=[100*(a-b) for a,b in zip(values[ARMS[2]],values[ARMS[1]])],
                     discrete_minus_ce_pp=[100*(a-b) for a,b in zip(values[ARMS[2]],values[ARMS[0]])],
                     overlap_discrete_continuous=len(set(selections[ARMS[2]])&set(selections[ARMS[1]])))
            real.append(row)
    synthetic=[]
    for dimension in (512,1024,2048):
        for task in ('ring','xor'):
            for fold in range(6):
                for arm in ARMS:
                    if dimension==512:
                        record=read(args.reference512/f'{task}-fold{fold}__{arm}.json')
                        selected=record['selected']
                        assert record['selected_index']==min(range(3),key=lambda j:record['candidates'][j]['validation_loss'])
                        with np.load(record['cell']['path'],allow_pickle=False) as original:
                            permutation=original['permutation']
                            support=original['support']
                    else:
                        record=read(args.input/f'{task}-{dimension}-fold{fold}'/f'{arm}.json')
                        selected=verify_selection(record)
                        meta=record['contract']['metadata']
                        source=Path(meta['source_512'])
                        assert sha256(source.read_bytes()).hexdigest()==meta['source_sha256']
                        assert meta['split_sizes']['train'] in (705,706)
                        permutation=np.asarray(meta['permutation'])
                        support=np.asarray(meta['support'])
                        task_index=1 if task=='ring' else 0
                        expected_permutation=np.random.default_rng(np.random.SeedSequence([0,dimension,fold,task_index,1219])).permutation(dimension)
                        assert np.array_equal(permutation,expected_permutation)
                        assert np.array_equal(support,np.flatnonzero(permutation<2))
                        with np.load(source,allow_pickle=False) as original:
                            fit_order=np.random.default_rng(15).permutation(original['train'])
                            expected_parts=dict(train=fit_order[128:],val=fit_order[:128],test=original['test'])
                            assert meta['split_sha256']=={k:fingerprint(v) for k,v in expected_parts.items()}
                            assert meta['y_sha256']==fingerprint(original['y'])
                            stock=(2*np.random.default_rng(np.random.SeedSequence([0,512,task_index])).random((1000,1536))-1).astype(np.float32)
                            expected_raw=np.column_stack((original['x'].astype(np.float32),stock[:,:dimension-512]))
                            assert meta['raw_x_sha256']==fingerprint(expected_raw)
                    original_ranks={int(permutation[p]):r for p,r in zip(support,selected['truth_ranks'])}
                    synthetic.append(dict(task=task,dimension=dimension,fold=fold,arm=arm,
                                          hits=selected['top2_hits'],truth_ranks=selected['truth_ranks'],
                                          X1_rank=original_ranks[0],X2_rank=original_ranks[1],
                                          any_candidate_both=any(c['top2_hits']==2 for c in record['candidates']),
                                          warm_ranks=record['warmup']['truth_ranks'],selected_c=record['selected_c'],
                                          parameters=record['parameter_count'],
                                          x_only_native_accuracy=record['outer_x_only']['x_only_label_accuracy']))
    write_csv(args.output/'covertype-paired.csv',real_detail)
    write_csv(args.output/'selected-features.csv',selector_detail)
    write_csv(args.output/'synthetic-paired.csv',synthetic)
    summary=dict(covertype=real,synthetic=[])
    for task in ('ring','xor'):
        for dimension in (512,1024,2048):
            for arm in ARMS:
                group=[r for r in synthetic if (r['task'],r['dimension'],r['arm'])==(task,dimension,arm)]
                summary['synthetic'].append(dict(task=task,dimension=dimension,arm=arm,
                                                  both=sum(r['hits']==2 for r in group),folds=6,
                                                  truth_recall=sum(r['hits'] for r in group)/12,
                                                  any_candidate_both=sum(r['any_candidate_both'] for r in group),
                                                  missed_by_selection=sum(r['any_candidate_both'] and r['hits']<2 for r in group),
                                                  warm_both=sum(all(v<=2 for v in r['warm_ranks']) for r in group)))
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')

    fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
    for i,task in enumerate(('ring','xor')):
        for j,arm in enumerate(ARMS):
            data=[r for r in summary['synthetic'] if r['task']==task and r['arm']==arm]
            axes[i].plot(np.arange(3)+(j-1)*.025,[r['both'] for r in data],marker=('s','^','o')[j],
                         color=COLORS[j],label=LABELS[j],alpha=.9)
        axes[i].set(title=task.upper(),xticks=range(3),xticklabels=('512','1024','2048'),
                    xlabel='Original feature count',ylabel='Both true columns in Top-2 (Fold)',ylim=(-.2,6.8),yticks=range(7))
        axes[i].grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle('Matched dimensional scaling | 6 Fold | same labels and rows | Auto C')
    fig.savefig(args.output/'dimensional-ranking.png',dpi=160)
    fig.savefig(args.output/'dimensional-ranking.svg')
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for j,arm in enumerate(ARMS):
        xs=np.arange(4)+(j-1)*.23
        axes[0].bar(xs,[100*mean(r['values'][arm]) for r in real],width=.22,
                    yerr=[100*stdev(r['values'][arm]) for r in real],color=COLORS[j],label=LABELS[j],capsize=2)
    for i,row in enumerate(real):
        axes[1].scatter([i]*3,row['discrete_minus_continuous_pp'],marker='o',color=COLORS[2],alpha=.8)
        axes[1].plot([i-.1,i+.1],[mean(row['discrete_minus_continuous_pp'])]*2,color='black')
    ticks=('Noise 50%','Noise 75%','Order-2 50%','Order-2 75%')
    axes[0].set(title='Same downstream MLP, select 54 columns',ylabel='Test accuracy (%)',xticks=range(4),xticklabels=ticks)
    axes[0].legend(fontsize=8)
    axes[1].axhline(0,color='gray',ls='--',lw=1)
    axes[1].set(title='Discrete minus Gaussian Flow, paired seeds',ylabel='Accuracy difference (percentage points)',xticks=range(4),xticklabels=ticks)
    axes[1].grid(alpha=.2)
    fig.suptitle('Covertype: fixed data split | identical initial weights / batch / dropout | 3 MLP seeds')
    fig.savefig(args.output/'covertype-downstream.png',dpi=160)
    fig.savefig(args.output/'covertype-downstream.svg')
    plt.close(fig)

    text=['# 离散类别 Flow：Covertype 与扩维对照','',
          '本轮保留三组特征选择器：普通CE、连续高斯标签Flow、离散类别Flow。三组均为gate＋ADMM＋各自Auto C。Covertype以相同下游MLP的成绩判断选列；Ring/XOR以已知真值的Top-2判断恢复。两个旧理论继续暂停。','',
          f'Covertype中，离散相对连续的平均下游准确率在{sum(mean(r["discrete_minus_continuous_pp"])>0 for r in real)}/4条件较高，幅度较小。高维排名必须分任务判断；更换为离散目标没有全面解决XOR的扩维退化。','',
          '## Covertype：相同下游模型','',
          '7类别、54原列；四种既有扩列条件宽度108或216，每种方法选54列。沿用原固定seed 0的377657／87152／116203行训练、验证、测试划分。下游为相同384/256/128 MLP，使用原保存的seed 1/2/3初始化，以及相同batch与dropout序列；5/20/40 epoch中只按验证准确率选终点。下游保留全输入宽度，通过固定零掩码只让所选54列参与前向，以保持每个原始位置的初始权重一致。这个下游MLP只评价选列；用来选列的Flow骨干仍为128宽、四个隐藏层，两个模型的职责不同。','',
          '| 条件 | 全列参考 | CE＋ADMM | 连续Flow＋ADMM | 离散Flow＋ADMM | 离散−连续 |',
          '| --- | ---: | ---: | ---: | ---: | ---: |']
    for row in real:
        vals=[f'{100*mean(row["values"][arm]):.2f} ± {100*stdev(row["values"][arm]):.2f}%' for arm in ARMS]
        text.append(f'| {row["condition"]} | {100*mean(row["all_columns"]):.2f}% | {vals[0]} | {vals[1]} | {vals[2]} | {mean(row["discrete_minus_continuous_pp"]):+.2f} pp |')
    text.extend(['','均值±标准差只描述三个下游初始化，不代表三个独立数据划分。配对差使用未四舍五入的逐seed值计算。全列为已保存的同划分、同初始化、同协议参考；本轮没有重复训练全列模型。','',
                 '![Covertype共用下游与配对差](covertype-downstream.png)','',
                 '随机噪声列是额外独立生成的列；二阶扩列是原列乘积，可能有预测价值。原54列没有逐列真值重要性标注，不能把原列保留率当作真实特征选择准确率。','',
                 '### 已知随机噪声列的入选数量','',
                 '| 条件 | CE | 连续Flow | 离散Flow |',
                 '| --- | ---: | ---: | ---: |'])
    for fraction in (50,75):
        name=f'covtype-random_feats-{fraction}'
        counts=[54-next(r['selected_original'] for r in selector_detail if r['condition']==name and r['arm']==arm) for arm in ARMS]
        text.append(f'| 随机噪声{fraction}% | {counts[0]} | {counts[1]} | {counts[2]} |')
    text.extend(['','数量只描述所选54列中有多少是人工加入的独立噪声，不能替代主要下游指标。二阶项不使用这个噪声统计。','',
                 '## Ring／XOR：512→1024→2048维','',
                 '| 数据集 | 维数 | CE＋ADMM | 连续Flow＋ADMM | 离散Flow＋ADMM |',
                 '| --- | ---: | ---: | ---: | ---: |'])
    for task in ('ring','xor'):
        for dimension in (512,1024,2048):
            vals=[next(r['both'] for r in summary['synthetic'] if (r['task'],r['dimension'],r['arm'])==(task,dimension,arm)) for arm in ARMS]
            text.append(f'| {task.upper()} | {dimension} | {vals[0]}/6 | {vals[1]}/6 | {vals[2]}/6 |')
    text.extend(['','表中为双真值进入Top-2的Fold数。512维复用上一轮原件，新增1024/2048维保留同一512列原值、标签、训练/验证/测试行，在原列之后增加嵌套噪声列。各维度和Fold的列置换由已保存的种子规则产生，三组完全一致。每Fold仍只有705或706行拟合，不随维数增加样本。不是旧高维实验的逐位复现。','',
                 '![维数与Top-2](dimensional-ranking.png)','',
                 '### 候选形成与选档的事后诊断','',
                 '| 数据集 | 维数 | 方法 | 预热末双命中 | 实际Auto双命中 | 三档任一双命中 | 有命中候选但未选中 |',
                 '| --- | ---: | --- | ---: | ---: | ---: | ---: |'])
    for row in summary['synthetic']:
        text.append(f'| {row["task"].upper()} | {row["dimension"]} | {LABELS[ARMS.index(row["arm"])]} | {row["warm_both"]}/6 | {row["both"]}/6 | {row["any_candidate_both"]}/6 | {row["missed_by_selection"]} |')
    ring2048=[next(r for r in summary['synthetic'] if (r['task'],r['dimension'],r['arm'])==('ring',2048,arm)) for arm in ARMS]
    text.extend(['','后三项利用已知真值做事后诊断，未反向选C。“三档任一命中”不是算法成绩；实际成绩始终只用最小内层验证目标所选的那档。CSV还保留映回原始X1、X2身份的名次，避免跨维度时混淆列置换。','',
                 f'2048维Ring的三组预热末双命中为{[r["warm_both"] for r in ring2048]}，所选终点为{[r["both"] for r in ring2048]}，分母均为6。离散组保留排名较好，但后续训练与选档阶段仍有退步。这不能证明正则化总有帮助；当前网格只有三个正C，没有C=0或预热模型这一候选。',
                 '优先后续对照是从同一预热状态做等预算关闭ADMM的继续训练，并检查C选档目标与选列质量是否一致。不能仅凭本轮阶段变化把原因完全归给ADMM、骨干或数据。真实多分类的微小差异则需要独立选择器seed和数据划分复验。这些为后续建议，本轮未启动。','',
                 '## 选列模型自身的标签输出检查','',
                 '| 条件 | CE决策 | 连续Flow一次生成 | 离散Flow一次生成 |',
                 '| --- | ---: | ---: | ---: |'])
    for row in real:
        vals=[100*next(r['x_only_native_accuracy'] for r in selector_detail if r['condition']==row['condition'] and r['arm']==arm) for arm in ARMS]
        text.append(f'| {row["condition"]} | {vals[0]:.2f}% | {vals[1]:.2f}% | {vals[2]:.2f}% |')
    text.extend(['','均为只给X、不给真实Y的外层测试检查。两种Flow从噪声／随机类别出发，各生成一次Y；CE取平均类别概率的最大类。单次随机生成与确定性决策不同，不能用此表代替共用下游模型的公平比较，也未在这里估计生成分布的最可能类别。','',
                 '## 固定训练与选档','',
                 '- 每条件三组共用X预训练1500步，gate全1且X阶段不更新gate；随后各自Y联合预热3000步，50%整列dropout。',
                 '- ADMM每档6000步，正式阶段无dropout，AdamW恒定0.001，ρ=0.03，每32步及终点更新Z/u。每组自己的预热末校准三档C，以自身内层验证任务损失选档。',
                 '- Covertype连续标签使用7类的6维Helmert simplex码，输出6维干净端点；离散标签输入仍为合法类别，编码6维，输出7类后验。普通CE的标签入口置零。Y不加可删gate。',
                 '- 输入每列仍为7个高斯响应＋原值，再乘四路局部时间基得到32通道；不改变原MLP隐藏宽度128或四个隐藏层。A取对应首层128×32权重块的Frobenius范数，终点按A|g|排名。',
                 '- 分块验证和生成降低真实数据的峰值显存，训练与GPU接口自检没有CPU回退。CPU只负责预处理、身份检查、汇总和绘图。',
                 '- 不按真值或外层测试调C。三档C全部留存，不能将未选候选的最佳真值命中写成实际成绩。','',
                 '### 当前网络尺寸','',
                 '| 条件 | X列数 | 每列通道 | 首层拼接输入 | 连续／离散输出 |',
                 '| --- | ---: | ---: | ---: | --- |',
                 '| Covertype，50%扩列 | 108 | 32 | 3456＋16时间＋6类别码＝3478 | 6／7 |',
                 '| Covertype，75%扩列 | 216 | 32 | 6912＋16时间＋6类别码＝6934 | 6／7 |',
                 '| Ring/XOR，1024维 | 1024 | 32 | 32768＋16时间＋1类别码＝32785 | 1／2 |',
                 '| Ring/XOR，2048维 | 2048 | 32 | 65536＋16时间＋1类别码＝65553 | 1／2 |','',
                 '普通CE使用与离散分支相同的K维输出，类别码入口固定为零。首层后均为128→128→128→128的普通MLP。本轮不更换为G/Q或其他骨干，新增维数会增大首层参数量。','',
                 '## 原始数据与复核入口','',
                 '[共用下游逐seed表](covertype-paired.csv) · [实际选列](selected-features.csv) · [扩维逐Fold表](synthetic-paired.csv) · [复算汇总](summary.json)。',
                 '运行原件在仓库`.tmp/discrete-label-extended-20261219/`，含冻结源码哈希、数据与划分指纹、每档验证和排名、选中模型、下游初值与随机序列指纹。Covertype源数据来自项目既有AutoGluon/Yandex镜像CSV，未重新下载。',
                 '本轮固定单一数据seed/真实数据划分；结果不能直接外推其他数据预算、多个独立数据seed或全套真实benchmark。'])
    (args.output/'report.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__':
    main()
