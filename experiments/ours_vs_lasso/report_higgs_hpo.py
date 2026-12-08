"""Reconstruct every proposal, check locked winners and rescore held-out logits."""
import argparse
from hashlib import sha256
import json

import numpy as np
import optuna
from sklearn.metrics import roc_auc_score
import torch

from higgs_claim_runs import CASES, case_name, put_json
from higgs_hpo import SEEDS, TPE_SEED, TRIALS, draw, sampler_functions
from higgs_hpo_data import BASE, FLOW_REV, REPO, REV, ROOT, RUN, SEARCH_SEED, read
from report_higgs_claims import Replay, original_scorer


def ranking(folder, multiplier, seed, ref):
    rec = read(folder / f'flow-{multiplier:g}-seed{seed}.json')
    assert (rec['case'], rec['factor'], rec['seed']) == (folder.name, multiplier, seed)
    assert rec['flow_revision'] == FLOW_REV and rec['train_input_sha256'] == ref['train_input_sha256']
    cfg = dict(ref['selector'], penalty=BASE*multiplier)
    assert rec['config'] == cfg and len(rec['scores']) == ref['n_inputs']
    scores = torch.tensor(rec['scores'])
    assert torch.isfinite(scores).all() and torch.topk(scores, 28).indices.tolist() == rec['selected']
    return rec['selected']


def history(stats, seed, test):
    vals = stats['validation']
    assert stats['seed'] == seed and stats['epochs'] == len(vals) <= 200
    assert np.isfinite(vals).all() and 0 <= min(vals) <= max(vals) <= 1
    assert stats['val_auroc'] == max(vals) and stats['best_epoch'] == vals.index(max(vals)) + 1
    best_epoch = 1
    for epoch, val in enumerate(vals, 1):
        if val > vals[best_epoch - 1]:
            best_epoch = epoch
        assert epoch - best_epoch <= 20 or epoch == len(vals)
    assert len(vals) == 200 or len(vals) - best_epoch == 21
    expected = {'best_epoch', 'epochs', 'seed', 'val_auroc', 'validation'}
    assert set(stats) == expected | ({'accuracy', 'auroc'} if test else set())


def ledger(folder, method, ref, *, partial=False):
    path = folder / method / 'trials.json'
    body = path.read_bytes()
    doc = json.loads(body)
    meta, trials = doc['meta'], doc['trials']
    sample, source = sampler_functions(method)
    assert meta['case'] == folder.name and meta['method'] == method
    assert meta['source_sha256'] == source and meta['upstream'] == REV
    assert meta['train_input_sha256'] == ref['train_input_sha256'] and meta['hyp'] == ref['hyp']
    assert meta['optuna'] == optuna.__version__ == '3.1.0' and meta['seed'] == TPE_SEED
    assert meta['n_trials'] == TRIALS and 0 < len(trials) <= TRIALS
    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=TPE_SEED))
    for trial in trials:
        t, cfg = draw(study, method, sample)
        assert cfg == trial['config']
        cols = (ranking(folder, cfg['factor'], SEARCH_SEED, ref) if method == 'flow'
                else list(range(ref['n_inputs'])))
        assert trial['selected'] == cols
        history(trial['result'], SEARCH_SEED, False)
        study.tell(t, trial['result']['val_auroc'])
    if partial:
        return len(trials), study.best_value
    assert len(trials) == TRIALS
    winner = read(folder / method / 'winner.json')
    assert winner['ledger_sha256'] == sha256(body).hexdigest()
    assert winner['config'] == trials[study.best_trial.number]['config']
    assert winner['val_auroc'] == study.best_value
    return winner, sum(r['seconds'] for r in trials)


def rescore(path, labels, ids, cols, seed, scorer):
    doc = read(path)
    stats = doc['result']
    history(stats, seed, True)
    archive = path.with_suffix('.npz')
    assert doc['sha256'] == sha256(archive.read_bytes()).hexdigest()
    with np.load(archive) as z:
        if 'meta' in doc:
            assert doc['meta']['selected'] == cols
        else:
            assert np.array_equal(ids, z['test']) and np.array_equal(labels, z['labels'])
            assert doc['selected'] == z['selected'].tolist() == cols
        pred = z['logits']
    assert pred.shape == labels.shape == (19610,) and np.isfinite(pred).all()
    score = roc_auc_score(labels, pred)
    acc = ((pred >= 0) == labels).mean()
    loader = [(torch.from_numpy(pred).reshape(-1, 1), torch.empty(len(labels), 0),
               torch.from_numpy(labels).float())]
    raw = scorer(Replay(), loader, 'binclass', torch.device('cpu'))
    np.testing.assert_allclose([raw['score'], stats['auroc'], stats['accuracy']],
                               [score, score, acc], rtol=0, atol=1e-12)
    return score, acc


def aggregate(values):
    a = np.asarray(values)
    assert a.shape == (10, 2)
    return dict(auc=float(a[:, 0].mean()), sd=float(a[:, 0].std(ddof=1)),
                accuracy=float(a[:, 1].mean()), per_seed=a[:, 0].tolist())


def evaluate_case(i, scorer):
    name = case_name(*CASES[i])
    folder = RUN / name
    ref = read(ROOT / 'claims' / (name + '-flow.json'))
    prev = read(ROOT / 'claims/summary.json')['results'][i]
    assert name == prev['case']
    archive = ROOT / 'claims' / (name + '-flow.npz')
    assert sha256(archive.read_bytes()).hexdigest() == ref['sha256']
    with np.load(archive) as z:
        labels, ids = z['labels'], z['test']
    out = dict(case=name, label=prev['label'], pilot=prev['flow']['auroc'], pilot_all=prev['full']['auroc'],
               paper_all=prev['no_fs_paper'], paper_best=prev['best_paper_mlp'], paper_lfn=prev['printed'])
    for method in ('all', 'flow'):
        win, seconds = ledger(folder, method, ref)
        cfg = win['config']
        vals, kept = [], []
        for seed in SEEDS:
            cols = (ranking(folder, cfg['factor'], seed, ref) if method == 'flow'
                    else list(range(ref['n_inputs'])))
            path = folder / method / f'seed{seed}.json'
            rec = read(path)
            assert rec['config'] == cfg
            vals.append(rescore(path, labels, ids, cols, seed, scorer))
            if seed == SEARCH_SEED:
                replay_error = rec['result']['val_auroc'] - win['val_auroc']
            kept.append(sum(j < 28 for j in cols))
        out[method] = dict(**aggregate(vals), trial=cfg['number'], val=win['val_auroc'],
                           replay_error=replay_error, factor=cfg['factor'], model=cfg['model'],
                           train=cfg['train'], search_seconds=seconds, original_kept=kept)
    flow, full = out['flow'], out['all']
    out.update(delta_all=flow['auc']-full['auc'], delta_pilot=flow['auc']-out['pilot'],
               delta_best=flow['auc']-out['paper_best'], delta_lfn=flow['auc']-out['paper_lfn'],
               delta_lfn_if_acc_pp=100*(flow['accuracy']-out['paper_lfn']),
               wins=sum(a > b for a, b in zip(flow['per_seed'], full['per_seed'])))
    base = dict(model={k: ref['mlp'][k] for k in ('d_embedding', 'd_layers', 'dropout')},
                train={k: float(ref['hyp'][k]) for k in ('lr', 'weight_decay')})
    cfg = read(folder / 'flow/winner.json')['config']
    cross = {}
    for rank, factor in [('base', 1.), ('chosen', flow['factor'])]:
        cols = ranking(folder, factor, SEARCH_SEED, ref)
        prefix = 'base' if factor == 1. else rank
        for tag, mlp in [('default', base), ('chosen', cfg)]:
            vals = []
            for seed in SEEDS:
                path = folder / 'cross' / f'{prefix}-{tag}-{seed}.json'
                assert read(path)['meta'] == dict(config=mlp, selected=cols, selector_seed=SEARCH_SEED, factor=factor)
                vals.append(rescore(path, labels, ids, cols, seed, scorer))
            cross[rank+'_'+tag] = aggregate(vals)
    out['cross'] = cross
    out['cross_seed1_delta'] = cross['chosen_chosen']['per_seed'][1] - flow['per_seed'][1]
    out['mlp_gain_base'] = cross['base_chosen']['auc'] - cross['base_default']['auc']
    out['penalty_gain_default'] = cross['chosen_default']['auc'] - cross['base_default']['auc']
    out['penalty_gain_chosen'] = cross['chosen_chosen']['auc'] - cross['base_chosen']['auc']
    out['joint_gain_fixed_seed'] = cross['chosen_chosen']['auc'] - cross['base_default']['auc']
    return out


def render(rows):
    assert len(rows) == 6
    gains = [r['delta_all'] for r in rows]
    pilot = np.mean([r['pilot'] for r in rows])
    tuned = np.mean([r['flow']['auc'] for r in rows])
    published = np.mean([r['paper_best'] for r in rows])
    lines = ['# Higgs 98k 等预算联合搜索', '',
             f"按六种输入等权汇总，Flow 选列后 MLP 的测试 AUROC 从试跑的 {pilot:.4f} 变为 {tuned:.4f}。"
             f"NeurIPS 每种输入下最佳 MLP 报告值的均值为 {published:.4f}。"
             f"与本地也做过 100 次搜索的全列 MLP 相比，选列在 {sum(r['wins'] for r in rows)}/60 次配对中领先，"
             f"六组平均增益为 {np.mean(gains):+.4f}。六种输入共享同一份原始数据。", '',
             '![选列增益和固定排名的交叉对照](tuned-comparison.png)', '',
             '## 同一划分上，选 28 列与全列训练的测试表现', '',
             '每组各自搜索 100 次，按验证 AUROC 锁定配置。以下是 10 个完整管线种子的测试 AUROC 均值与样本标准差。'
             '每个种子使用相同的训练、验证和测试样本，胜数表示选列后优于全列的配对种子数。', '',
             '| 新增输入 | 全列 MLP | Flow 选列 + MLP | 选列增益 | 胜数 | 调参前 Flow | 现在的准确率 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        f, a = r['flow'], r['all']
        lines.append(f"| {r['label']} | {a['auc']:.4f} ± {a['sd']:.4f} | {f['auc']:.4f} ± {f['sd']:.4f} | "
                     f"{r['delta_all']:+.4f} | {r['wins']}/10 | {r['pilot']:.4f} | {f['accuracy']:.2%} |")
    lines += ['', '原试跑只换下游种子，且使用 CPU。直接比较前后均值不能单独解释某个组件的贡献。', '',
              '## 与论文原数的距离', '',
              '按[公开评分代码](https://github.com/vcherepanova/tabular-feature-selection/blob/' + REV +
              '/deep_tabular/utils/testing.py#L42-L46)将 Higgs 神经网络结果解读为 AUROC。'
              '[NeurIPS 表 1–3](https://proceedings.neurips.cc/paper_files/paper/2023/file/82f39c7409155b74d15d73b048f06771-Paper-Datasets_and_Benchmarks.pdf#page=7)'
              '的最佳值只取相同输入条件下的 MLP 行。'
              '[LassoFlexNet 表 7、8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lui26a/lui26a.pdf#page=19)'
              '报告端到端成绩，表 8 有两种输入解释，后四行只对应两个外部数字。'
              '原数保留三位小数，差值按本地未舍入均值计算。如按表注将 LassoFlexNet 数字视为准确率，见最后一列。'
              '详见[指标及输入核对](CLAIMS.md)。', '',
              '| 新增输入 | 本地 Flow | NeurIPS 全列 | NeurIPS 最佳 MLP | 距最佳 | LassoFlexNet | 距 LFN | 若为准确率，距 LFN（百分点） |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['label']} | {r['flow']['auc']:.4f} | {r['paper_all']:.3f} | {r['paper_best']:.3f} | "
                     f"{r['delta_best']:+.4f} | {r['paper_lfn']:.3f} | {r['delta_lfn']:+.4f} | {r['delta_lfn_if_acc_pp']:+.2f} |")
    for name, indices in [('加噪副本', [0, 1, 2, 3]), ('二阶乘积', [0, 1, 4, 5])]:
        diffs = [rows[i]['delta_lfn'] for i in indices]
        lines += ['', f"若表 8 对应{name}，我们与 LassoFlexNet 四项报告值的平均差为 {np.mean(diffs):+.4f} AUROC。"
                  f"其中有 {sum(abs(d)<.0005 for d in diffs)} 项按三位小数与论文数值相同。"]
    paper = read(ROOT / 'published.json')['neurips23']
    assert paper['columns'] == [r['case'] for r in rows]
    means = [(k, float(np.mean(v))) for k, v in paper['values'].items()
             if k.endswith(' + MLP') and len(v) == 6 and None not in v]
    lines += ['', '## 同一个选择器在六种输入上的平均表现', '',
              '各组最佳 MLP 可能来自不同方法。下表要求同一种方法覆盖全部六组，排除缺少 75% 结果的 AM 和只覆盖部分条件的 FT。'
              '论文行按印刷值计算，原数只保留三位小数。很小的均值差可能来自舍入，不能当作显著排名。', '',
              '| 选择器与下游模型 | 来源 | 六组平均 AUROC |', '|---|---|---:|']
    for method, value in sorted(means + [('Flow + gate + ADMM + MLP', tuned)], key=lambda item: -item[1]):
        source = '本地等预算重训' if method.startswith('Flow') else 'NeurIPS 2023 表 1–3'
        lines.append(f'| {method} | {source} | {value:.4f} |')
    lines += ['', '## 区分更换正则和更换下游配置的影响', '',
              '固定选择器种子 1。每列均为 10 个下游种子的测试 AUROC 均值。'
              '新正则与新 MLP 取自联合搜索选定的同一组参数。交叉对照不另行调参。'
              f"六种输入上，只换 MLP 平均变化 {np.mean([r['mlp_gain_base'] for r in rows]):+.4f}，"
              f"只换正则平均变化 {np.mean([r['penalty_gain_default'] for r in rows]):+.4f}，"
              f"两者同时更换平均变化 {np.mean([r['joint_gain_fixed_seed'] for r in rows]):+.4f}。"
              '单项效果取决于另一项的配置。', '',
              '| 新增输入 | 原正则、默认 MLP | 原正则、新 MLP | 新正则、默认 MLP | 新正则、新 MLP | 换 MLP（原正则） | 换正则（新 MLP） |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        c = r['cross']
        lines.append(f"| {r['label']} | {c['base_default']['auc']:.4f} | {c['base_chosen']['auc']:.4f} | "
                     f"{c['chosen_default']['auc']:.4f} | {c['chosen_chosen']['auc']:.4f} | "
                     f"{r['mlp_gain_base']:+.4f} | {r['penalty_gain_chosen']:+.4f} |")
    lines += ['', '## 验证集选出的配置', '',
              '正则倍数以原值 0.0219353475 为基准。候选编号从 0 开始。', '',
              '| 输入 | 方法 | 候选 | 验证 AUROC | 正则倍数 | 隐藏层宽度 | dropout | 学习率 | 权重衰减 |',
              '|---|---|---:|---:|---:|---|---:|---:|---:|']
    for r in rows:
        for key, name in [('all', '全列'), ('flow', 'Flow')]:
            m = r[key]
            width = ' × '.join(map(str, m['model']['d_layers']))
            lines.append(f"| {r['label']} | {name} | {m['trial']} | {m['val']:.4f} | {m['factor'] or '—'} | "
                         f"{width} | {m['model']['dropout']:.4f} | {m['train']['lr']:.5g} | {m['train']['weight_decay']:.5g} |")
    lines += ['', '本地搜索均在一次固定划分上完成。该数据集先前已用于方法开发。'
              '相同试验次数不能保证相同计算成本，外部报告值也没有逐种子配对。'
              '单个数据集不足以判断整个基准的排名。', '',
              '[实验协议](PROTOCOL.md) · [逐组明细](tuned/summary.json) · [验证记录与测试预测](tuned/) · '
              '[复核程序](../../../experiments/ours_vs_lasso/report_higgs_hpo.py) · '
              '[矢量图](tuned-comparison.pdf) · [绘图源文件](../../../experiments/ours_vs_lasso/plot_higgs_hpo.py)']
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cases', type=int, nargs='+', choices=range(6), default=list(range(6)))
    args = ap.parse_args()
    torch.set_num_threads(1)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    scorer, sha = original_scorer(REPO)
    rows = []
    for i in args.cases:
        r = evaluate_case(i, scorer)
        print(r['label'], r['all']['auc'], r['flow']['auc'], r['delta_best'], r['delta_lfn'],
              r['mlp_gain_base'], r['penalty_gain_chosen'], r['cross_seed1_delta'], flush=True)
        rows.append(r)
    if args.cases == list(range(6)):
        put_json(RUN / 'summary.json', dict(scorer_sha256=sha, n_trials=TRIALS*12, seeds=SEEDS, results=rows))
        (ROOT / 'TUNED.md').write_text(render(rows), encoding='utf-8')
