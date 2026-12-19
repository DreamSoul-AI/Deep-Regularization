"""Independently verify and summarize the 18-Fold, 2048D duration comparison."""

import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path

# Keep this order on Windows: Torch must initialize before NumPy/Matplotlib.
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


ARMS = ('direct_ce', 'gaussian_endpoint_mse', 'discrete_posterior_ce')
LABELS = dict(zip(ARMS, ('CE', 'Continuous Flow', 'Discrete Flow')))
STAGES = ('warm', 'short', 'long')
BUDGETS = dict(warm=0, short=6000, long=12000)


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(path):
    h = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def csv_file(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def score_check(state, support):
    scores = state['scores']
    assert len(scores) == len(state['gate']) == len(state['A']) == 2048
    assert all(math.isfinite(v) for key in ('scores', 'A', 'gate') for v in state[key])
    assert all(math.isclose(v, a * abs(g), rel_tol=1e-6, abs_tol=2e-7)
               for v, a, g in zip(scores, state['A'], state['gate']))
    order = sorted(range(len(scores)), key=lambda j: (-scores[j], j))
    positions = {j: i + 1 for i, j in enumerate(order)}
    ranks = [positions[j] for j in support]
    assert ranks == state['truth_ranks']
    assert sum(v <= 2 for v in ranks) == state['top2_hits']
    noise = max(scores[j] for j in order if j not in support)
    weakest = min(scores[j] for j in support)
    return ranks, weakest - noise


def verify_data(identities):
    """Reconstruct on CPU; check label formulas separately from the benchmark helper."""
    from .ranking_seed_sweep import generate_cases

    def fingerprint(array):
        array=np.ascontiguousarray(array)
        h=sha256(repr((array.shape,array.dtype.str)).encode('ascii'))
        h.update(array.tobytes())
        return h.hexdigest()

    rows=[]
    for task,index in (('ring',1),('xor',0)):
        for seed in range(3):
            generated=iter(generate_cases(seed,task,512)) if seed else None
            stock=(2*np.random.default_rng(np.random.SeedSequence([seed,512,index])).random((1000,1536))-1).astype(np.float32)
            for fold in range(6):
                meta=identities[task,seed,fold]
                if seed:
                    case=next(generated)
                else:
                    source=Path(meta['source_512'])
                    assert digest(source)==meta['source_sha256']
                    with np.load(source,allow_pickle=False) as loaded:
                        case={key:loaded[key].copy() for key in ('x','y','train','test')}
                raw=np.column_stack((case['x'].astype(np.float32),stock))
                predicted=(np.abs(.5*np.sqrt(raw[:,0]**2+raw[:,1]**2)-.35)<=.1151 if task=='ring'
                           else raw[:,0]*raw[:,1]<=0)
                assert np.array_equal(predicted,case['y'].astype(bool)), 'Label definition differs'
                order=np.random.default_rng(15).permutation(case['train'])
                parts=dict(train=order[128:],val=order[:128],test=case['test'])
                assert fingerprint(raw)==meta['raw_x_sha256'] and fingerprint(case['y'])==meta['y_sha256']
                assert {k:fingerprint(v) for k,v in parts.items()}==meta['split_sha256']
                permutation=np.asarray(meta['permutation'])
                assert np.array_equal(np.sort(permutation),np.arange(2048))
                assert np.flatnonzero(permutation<2).tolist()==meta['support']
                rows.append(dict(task=task,seed=seed,fold=fold,raw_x_sha256=meta['raw_x_sha256'],
                                 y_sha256=meta['y_sha256'],label_formula_agreement=1.,
                                 split_hashes=json.dumps(meta['split_sha256']),train_rows=len(parts['train'])))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference', type=Path, default=Path('.tmp/discrete-label-extended-20261219'))
    parser.add_argument('--check-checkpoints', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = read(args.input / 'protocol.json')
    completion = read(args.input / 'completed.json')
    exit_receipt = read(args.input / 'exit.json')
    release = read(args.input / 'gpu-release.json')
    assert release['decision'] == 'closed' and release['record']['state'] == 'closed'
    assert release['record']['job'] == exit_receipt['job']
    assert completion['status'] == 'completed' and completion['models'] == 108
    assert exit_receipt['exit_code'] == 0 and exit_receipt['trajectory_rows'] == 108
    assert exit_receipt['worker_exited'] and not exit_receipt['launcher_error']
    assert protocol['dimension'] == 2048 and protocol['data_seeds'] == [0, 1, 2]
    assert protocol['admm_budgets'] == [6000, 12000]
    assert protocol['no_C0_or_warm_guard_in_main_selection']
    for path, expected in protocol['sources'].items():
        assert digest(Path(path)) == expected, f'Changed run source: {path}'
    contracts = read(args.input / 'cuda-continuation-contracts.json')
    assert all(contracts['prefix_equal'])
    assert all(r['model_max_abs'] <= 3e-6 and r['auxiliary_max_abs'] <= 3e-6
               and r['optimizer_steps'] == 16 for r in contracts['checks'])

    rows, traces, selections, manifests, checkpoint_rows = [], [], [], [], []
    identities = {}
    result_lookup = {}
    replay_max = 0.
    for task in ('ring', 'xor'):
        for seed in range(3):
            for fold in range(6):
                folder = args.input / f'seed{seed}-{task}-2048-fold{fold}'
                identity = None
                for arm in ARMS:
                    path = folder / f'{arm}.json'
                    r = read(path)
                    assert (r['seed'], r['task'], r['fold'], r['arm']) == (seed, task, fold, arm)
                    meta = r['metadata']
                    assert meta['dimension'] == 2048 and len(meta['support']) == 2
                    assert meta['data_seed'] == seed and r['model_seed'] == seed
                    assert meta['split_sizes']['train'] in (705, 706)
                    assert meta['split_sizes']['val'] == 128
                    assert sum(meta['split_sizes'].values()) == 1000
                    if identity is None:
                        identity = meta
                    assert meta == identity, 'Methods do not share data, split and permutation'
                    candidates = r['candidates']
                    assert len(candidates) == 3 and all(c['c'] > 0 for c in candidates)
                    assert all(math.isfinite(c['validation_loss']) and math.isfinite(c['c']) for c in candidates)
                    chosen = min(range(3), key=lambda i: candidates[i]['validation_loss'])
                    expected = candidates[chosen]
                    assert r['grid'] == [c['c'] for c in candidates]
                    assert expected == r['short']
                    assert r['selected_c'] == r['short']['c'] == r['long']['c']
                    assert r['short']['training']['steps'] == 6000
                    assert r['long']['training']['steps'] == r['long']['training']['offset'] == 6000
                    for candidate in candidates:
                        score_check(candidate, meta['support'])
                    if seed == 0:
                        original_json=read(args.reference/f'{task}-2048-fold{fold}'/f'{arm}.json')
                        assert candidates==original_json['candidates'] and r['short']==original_json['selected']
                        replay = r['seed0_replay']
                        assert replay['within_tolerance'] and replay['readout']['within_tolerance']
                        values = [replay[k] for k in ('model_max_abs', 'z_max_abs', 'dual_max_abs')]
                        values += [replay['readout'][k] for k in ('gate', 'A', 'scores', 'z', 'dual')]
                        replay_max = max(replay_max, *values)
                    else:
                        assert r['seed0_replay'] is None
                    selections.append(dict(task=task,seed=seed,fold=fold,arm=arm,
                                           selected_index=chosen,selected_c=r['selected_c'],
                                           grid=json.dumps(r['grid']),
                                           candidate_native_validation=json.dumps([c['validation_loss'] for c in candidates]),
                                           double_hit_candidates=sum(c['top2_hits']==2 for c in candidates),
                                           reused_unselected_paths=seed==0))
                    for stage in STAGES:
                        state = r[stage]
                        assert math.isfinite(state['validation_loss'])
                        ranks, margin = score_check(state, meta['support'])
                        hit = state['top2_hits'] == 2
                        result_lookup[task,seed,fold,arm,stage] = hit
                        rows.append(dict(task=task,seed=seed,fold=fold,arm=arm,stage=stage,
                                         postwarm_optimizer_steps=BUDGETS[stage],truth_rank_1=ranks[0],truth_rank_2=ranks[1],
                                         both_top2=int(hit),true_features_top2=state['top2_hits'],
                                         weak_truth_minus_strongest_noise=margin,
                                         native_validation=state['validation_loss'],selected_c=r['selected_c'],
                                         train_rows=meta['split_sizes']['train']))
                        if stage != 'warm':
                            for point in state['training']['trace']:
                                tranks, tmargin = score_check(point, meta['support'])
                                traces.append(dict(task=task,seed=seed,fold=fold,arm=arm,step=point['step'],
                                                   truth_rank_1=tranks[0],truth_rank_2=tranks[1],
                                                   both_top2=int(point['top2_hits']==2),margin=tmargin))
                    manifests.append(dict(path=path.relative_to(args.input).as_posix(),sha256=digest(path),bytes=path.stat().st_size))
                    if args.check_checkpoints:
                        for budget in (6000,12000):
                            cp_path = folder / f'{arm}-{budget}.pt'
                            cp = torch.load(cp_path, map_location='cpu', weights_only=True)
                            assert cp['metadata'] == meta and cp['c'] == r['selected_c']
                            counters = sorted({float(v['step']) for v in cp['optimizer']['state'].values()})
                            assert counters == [float(3000+budget)]
                            gate_key = 'gate' if arm == 'gaussian_endpoint_mse' else 'backbone.gate'
                            gate = cp['model'][gate_key].tolist()
                            state = r['short' if budget==6000 else 'long']
                            assert gate == state['gate'] and cp['z'].tolist()==state['z']
                            assert cp['dual'].tolist()==state['dual']
                            if seed==0 and budget==6000:
                                original=torch.load(args.reference/f'{task}-2048-fold{fold}'/f'{arm}.pt',map_location='cpu',weights_only=True)
                                assert set(cp['model'])==set(original['model'])
                                assert all(torch.equal(v,original['model'][k]) for k,v in cp['model'].items())
                                assert torch.equal(cp['z'],original['z']) and torch.equal(cp['dual'],original['dual'])
                                del original
                            weight_key = 'endpoint.0.weight' if arm == 'gaussian_endpoint_mse' else 'backbone.endpoint.0.weight'
                            block = cp['model'][weight_key][:, :2048*32].reshape(128,2048,32)
                            recomputed_a = block.square().sum(dim=(0,2)).sqrt()
                            assert torch.allclose(recomputed_a,torch.tensor(state['A']),rtol=2e-6,atol=2e-7)
                            a_error = float((recomputed_a-torch.tensor(state['A'])).abs().max())
                            checkpoint_rows.append(dict(task=task,seed=seed,fold=fold,arm=arm,budget=budget,
                                                        optimizer_step=counters[0],path=cp_path.relative_to(args.input).as_posix(),
                                                        A_cpu_max_abs=a_error,sha256=digest(cp_path),bytes=cp_path.stat().st_size))
                            del cp,block,recomputed_a
                identities[task,seed,fold] = identity
    for task in ('ring','xor'):
        for seed in range(3):
            assert len({identities[task,seed,f]['raw_x_sha256'] for f in range(6)}) == 1
            assert len({identities[task,seed,f]['y_sha256'] for f in range(6)}) == 1
        assert len({identities[task,s,0]['raw_x_sha256'] for s in range(3)}) == 3
    assert len(rows)==324 and len(selections)==108 and len(manifests)==108
    data_rows=verify_data(identities)
    assert len(completion['rows']) == 108
    for item in completion['rows']:
        seed,task,_,fold = item['case'].split('-')
        for stage in ('short','long'):
            assert result_lookup[task,int(seed[4:]),int(fold[4:]),item['arm'],stage] == (item[stage]==2)

    summary_rows, seed_rows, duration_rows, pair_rows, coverage_rows = [], [], [], [], []
    for task in ('ring','xor'):
        for stage in STAGES:
            for arm in ARMS:
                per_seed = [sum(result_lookup[task,s,f,arm,stage] for f in range(6)) for s in range(3)]
                summary_rows.append(dict(task=task,stage=stage,steps=BUDGETS[stage],arm=arm,both_top2=sum(per_seed),
                                         folds=18,seed0=per_seed[0],new_seeds_1_2=sum(per_seed[1:])))
                for s,value in enumerate(per_seed):
                    seed_rows.append(dict(task=task,stage=stage,arm=arm,seed=s,both_top2=value,folds=6))
            if stage != 'warm':
                for s in range(3):
                    pair = dict(task=task,stage=stage,seed=s,both=0,discrete_only=0,continuous_only=0,neither=0)
                    for f in range(6):
                        d = result_lookup[task,s,f,ARMS[2],stage]
                        c = result_lookup[task,s,f,ARMS[1],stage]
                        pair['both' if d and c else 'discrete_only' if d else 'continuous_only' if c else 'neither'] += 1
                    pair_rows.append(pair)
        for arm in ARMS:
            coverage_rows.append(dict(task=task,arm=arm,folds=18,
                                      any_positive_candidate_double=sum(r['double_hit_candidates']>0 for r in selections
                                                                        if r['task']==task and r['arm']==arm),
                                      actual_auto_double=sum(result_lookup[task,s,f,arm,'short'] for s in range(3) for f in range(6))))
            for seed in range(3):
                gains=losses=kept=misses=0
                for fold in range(6):
                    short=result_lookup[task,seed,fold,arm,'short']
                    long=result_lookup[task,seed,fold,arm,'long']
                    gains += long and not short
                    losses += short and not long
                    kept += short and long
                    misses += not short and not long
                duration_rows.append(dict(task=task,arm=arm,seed=seed,gains=gains,losses=losses,
                                          kept=kept,misses=misses))

    csv_file(args.output/'stages.csv',rows)
    csv_file(args.output/'traces.csv',traces)
    csv_file(args.output/'selection.csv',selections)
    csv_file(args.output/'results-manifest.csv',manifests)
    csv_file(args.output/'summary.csv',summary_rows)
    csv_file(args.output/'per-seed.csv',seed_rows)
    csv_file(args.output/'duration-changes.csv',duration_rows)
    csv_file(args.output/'discrete-continuous-pairs.csv',pair_rows)
    csv_file(args.output/'data-verification.csv',data_rows)
    csv_file(args.output/'candidate-coverage.csv',coverage_rows)
    if checkpoint_rows:
        assert len(checkpoint_rows)==216
        csv_file(args.output/'checkpoints-manifest.csv',checkpoint_rows)

    fig,axes=plt.subplots(1,2,figsize=(9,3.8),sharey=True)
    for ax,task in zip(axes,('ring','xor')):
        for arm in ARMS:
            values=[next(r['both_top2'] for r in summary_rows if (r['task'],r['stage'],r['arm'])==(task,stage,arm))
                    for stage in ('short','long')]
            ax.plot([6000,12000],values,marker='o',label=LABELS[arm],linewidth=2)
        ax.set(title=f'{task.title()} / 2048 features',xlabel='Post-warmup optimizer steps',xticks=[6000,12000],ylim=(-.5,18.8))
        ax.set_yticks(range(0,19,3));ax.grid(alpha=.2)
    axes[0].set_ylabel('Both true features in Top-2 / 18 paired Folds')
    axes[1].legend(fontsize=8,loc='best')
    fig.suptitle('Original positive Auto C at 6000; same C continued to 12000',fontsize=10)
    fig.tight_layout()
    for ext in ('svg','png'):fig.savefig(args.output/f'duration-top2.{ext}',dpi=160)
    plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(9,6),sharey=True)
    for ti,task in enumerate(('ring','xor')):
        for si,stage in enumerate(('short','long')):
            ax=axes[ti,si]
            for ai,arm in enumerate(ARMS):
                values=[next(r['both_top2'] for r in seed_rows if (r['task'],r['stage'],r['arm'],r['seed'])==(task,stage,arm,s)) for s in range(3)]
                ax.bar([s+(ai-1)*.24 for s in range(3)],values,width=.22,label=LABELS[arm])
            ax.set(title=f'{task.title()}, {BUDGETS[stage]} steps',xticks=[0,1,2],xticklabels=['Seed 0 (old)','Seed 1','Seed 2'],ylim=(0,6.8))
            ax.set_yticks(range(7));ax.grid(axis='y',alpha=.2)
    axes[0,0].set_ylabel('Both Top-2 / 6 Folds');axes[1,0].set_ylabel('Both Top-2 / 6 Folds')
    axes[0,1].legend(fontsize=8)
    fig.tight_layout()
    for ext in ('svg','png'):fig.savefig(args.output/f'per-seed-top2.{ext}',dpi=160)
    plt.close(fig)

    summary=dict(status='verified',groups=108,paired_folds_per_task=18,data_model_seed_blocks=3,
                 checkpoints_verified=len(checkpoint_rows),seed0_replay_max_abs=replay_max,
                 data_cases_verified=len(data_rows),
                 summary=summary_rows,per_seed=seed_rows,duration_changes=duration_rows,
                 discrete_continuous_pairs=pair_rows,candidate_coverage=coverage_rows,exit_receipt=exit_receipt)
    (args.output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    text=['# 2048维：18 Fold与延长训练的配对结果','',
          '三组均保留原gate＋ADMM及三档正C Auto；6000步按各自内层验证损失选C，随后固定C与模型、AdamW、Z/u续训至12000步。最终评分均为A|g|，没有额外soft threshold读出。',
          '', '表内分子是**两列真值同时进入Top-2的Fold数**。每任务18个配对Fold来自三个数据／初始化seed块，各六个Fold；不等于18个独立数据集。训练仍为每Fold705/706个有标签样本，内层验证128个，1000行总预算未增加。',
          '', '| 数据 | 正式训练步数 | CE | 连续Flow | 离散Flow |','| --- | ---: | ---: | ---: | ---: |']
    for task in ('ring','xor'):
        for stage in ('short','long'):
            counts=[next(r['both_top2'] for r in summary_rows if (r['task'],r['stage'],r['arm'])==(task,stage,arm)) for arm in ARMS]
            text.append(f"| {task.title()} | {BUDGETS[stage]} | "+' | '.join(f'{n}/18' for n in counts)+' |')
    text += ['', '![同C延长训练](duration-top2.png)','',
             '6000和12000是预先指定的终点。9000等中间记录只用于诊断，没有用真值选时间。各目标原生验证损失的单位不同，不能跨目标直接比较数值。',
             '', '| 数据 | seed | 步数 | CE | 连续Flow | 离散Flow |','| --- | ---: | ---: | ---: | ---: | ---: |']
    for task in ('ring','xor'):
        for seed in range(3):
            for stage in ('short','long'):
                counts=[next(r['both_top2'] for r in seed_rows if (r['task'],r['seed'],r['stage'],r['arm'])==(task,seed,stage,arm)) for arm in ARMS]
                text.append(f'| {task.title()} | {seed} | {BUDGETS[stage]} | '+' | '.join(f'{v}/6' for v in counts)+' |')
    text += ['', '![逐seed配对](per-seed-top2.png)','',
             'seed0的6000步复用旧结果，仅回放已选C以恢复AdamW状态，未重扫另两档；回放与旧终点的模型、gate、A、Z/u最大绝对差为'+str(replay_max)+'。seed1/2各自真实完成三档搜索。',
             '', '| 数据 | 步数 | 两者命中 | 仅离散命中 | 仅连续命中 | 两者均漏 |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    for task in ('ring','xor'):
        for stage in ('short','long'):
            cells=[sum(r[k] for r in pair_rows if r['task']==task and r['stage']==stage) for k in ('both','discrete_only','continuous_only','neither')]
            text.append(f'| {task.title()} | {BUDGETS[stage]} | '+' | '.join(str(v) for v in cells)+' |')
    text += ['', '| 数据 | 方法 | 延长新增命中 | 延长丢失命中 |','| --- | --- | ---: | ---: |']
    for task in ('ring','xor'):
        for arm in ARMS:
            cells=[sum(r[k] for r in duration_rows if r['task']==task and r['arm']==arm) for k in ('gains','losses')]
            text.append(f'| {task.title()} | {LABELS[arm]} | {cells[0]} | {cells[1]} |')
    text += ['', '## 事后选档诊断','',
             '以下只问6000步三档中是否曾有命中模型，不是可部署的选档方法，也没有用于改写主表。三档均漏与验证损失选掉命中档是不同缺口；本轮不改Auto。',
             '', '| 数据 | 方法 | 三档至少一档双命中 | 实际Auto双命中 |',
             '| --- | --- | ---: | ---: |']
    for r in coverage_rows:
        text.append(f"| {r['task'].title()} | {LABELS[r['arm']]} | {r['any_positive_candidate_double']}/18 | {r['actual_auto_double']}/18 |")
    text += ['', '## 运行与核验','',
             '三个目标沿用同一32通道输入骨干：每个原始X列的7个高斯响应加原值，与4路局部时间基相乘，得到32路；同列共用一个gate。拼接后首层投到128维。A是该列对应128×32首层权重块的Frobenius范数。',
             'CE保留相同时间入口但把标签状态槽填0，以真实类别为交叉熵目标；连续Flow输入带高斯噪声的Y并预测干净Y，以MSE训练；离散Flow输入按均匀源类别与真实类别混合得到的离散Y_t，以干净类别后验交叉熵训练。当前只比较选列排名，不把给定Y_t时的原生验证损失当作仅凭X的分类准确率。',
             f'实际退出码0，108组结果齐全，GPU进程已退出。所选6000／12000完整检查点实际核验{len(checkpoint_rows)}份；AdamW计数分别应为9000与15000，包含3000步Y预热。',
             '续训沿用原6000步段末更新，两个段分别每32步及段末更新Z/u，共376次；这是一条6000→12000续训路径，不冒充另一条连续12000步375次Z/u更新的训练。',
             '扩大随机实验的来源是数据seed与模型初始化seed。各方法及各seed沿用同一Y预热随机流seed17、正式阶段随机流seed93，控制batch、t、标签源噪声及dropout序列；没有再独立增加训练随机流重复。Fold训练集有重叠，不按18个独立数据集计算显著性。',
             '', '[逐Fold名次、评分间隔及原生验证损失](stages.csv) · [三档C与实际选档](selection.csv) · [逐seed表](per-seed.csv) · [离散/连续配对胜负](discrete-continuous-pairs.csv) · [续训新增/丢失](duration-changes.csv) · [完整轨迹](traces.csv) · [候选覆盖诊断](candidate-coverage.csv) · [数据复算](data-verification.csv) · [原件哈希](results-manifest.csv) · [汇总JSON](summary.json)',
             '', '原始JSON和完整检查点保留在仓库本地`.tmp/flow-seeds-duration-2048-20261219/`。没有修改默认Auto、增加C=0候选、重跑Covertype、更新论文或恢复旧理论。']
    if checkpoint_rows:text += ['', '[完整检查点核验清单](checkpoints-manifest.csv)']
    (args.output/'report.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(json.dumps({k:summary[k] for k in ('status','groups','checkpoints_verified','seed0_replay_max_abs','summary')},ensure_ascii=False))


if __name__ == '__main__':
    main()
