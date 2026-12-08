"""Audit both possible Table 8 mappings and both interpretations of the HI metric."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import tempfile

import numpy as np
import torch

from higgs_claim_runs import CASES, OUT, REPEATS, case_name
from neurips23_higgs import PARTS, REV, SEEDS
from report_neurips23_higgs import ROOT, verify


TITLES = ('独立高斯 50%', '独立高斯 75%', '加噪副本 50%', '加噪副本 75%', '二阶乘积 50%', '二阶乘积 75%')
PAPER_IDX = (0, 1, 2, 3, 2, 3)


class Replay(torch.nn.Module):
    def forward(self, x_num, x_cat):
        return x_num[:, 0]


def original_scorer(repo):
    def source(name):
        return subprocess.check_output(['git', 'show', f'{REV}:{name}'], cwd=repo)
    body = source('deep_tabular/utils/testing.py')
    assert b'task: binclass' in source('config/dataset/higgs_small.yaml')
    assert b"return stats['val_stats']['score']" in source('tune_full_pipeline.py')
    assert b'val_stats["score"]' in source('train_deep_model.py')
    with tempfile.TemporaryDirectory() as temp:
        file = Path(temp) / 'testing.py'
        file.write_bytes(body)
        scorer = runpy.run_path(str(file))['test_default']
    return scorer, hashlib.sha256(body).hexdigest()


def replay(path, scorer, reference):
    metrics, kept = verify(path, reference, seeds=REPEATS)
    rec = json.loads(path.read_text(encoding='utf-8'))
    prior_path = ROOT / 'evidence' / path.name
    reused = rec['noise'] != 'corrupted_feats'
    assert rec['reused_seeds'] == (list(SEEDS) if reused else [])
    max_diff = 0.
    with np.load(path.with_suffix('.npz')) as z:
        if reused:
            verify(prior_path, reference)
            with np.load(prior_path.with_suffix('.npz')) as old:
                for k in ('scores', 'selected', 'labels', *PARTS):
                    assert np.array_equal(z[k], old[k])
                assert np.array_equal(z['logits'][:len(SEEDS)], old['logits'])
        elif rec['method'] == 'flow':
            ranking = json.loads((path.parent / path.name.replace('-flow.', '-ranking.')).read_text())
            assert np.array_equal(z['scores'], ranking['scores'])
            assert ranking['train_input_sha256'] == rec['train_input_sha256']
        y = torch.from_numpy(z['labels']).float()
        for (acc, auc), pred in zip(metrics, z['logits']):
            # test_default consumes the model's raw logits. Supply exactly the saved test logits.
            x = torch.from_numpy(pred).reshape(-1, 1)
            loader = [(part, torch.empty(len(part), 0), labels)
                      for part, labels in zip(x.split(512), y.split(512))]
            got = scorer(Replay(), loader, 'binclass', torch.device('cpu'))
            assert set(got) == {'score', 'roc_auc'} and got['roc_auc'] == got['score']
            max_diff = max(max_diff, abs(got['score'] - auc))
            assert abs(got['score'] - auc) < 1e-12 and abs(got['score'] - acc / 100) > 1e-3
    return metrics, dict(accuracy_pct=float(metrics[:, 0].mean()), auroc=float(metrics[:, 1].mean()),
                         accuracy_sd_pp=float(metrics[:, 0].std(ddof=1)),
                         auroc_sd=float(metrics[:, 1].std(ddof=1)), kept=kept,
                         max_scorer_error=max_diff, predictions_sha256=rec['sha256'])


def collect(repo):
    torch.set_num_threads(1)
    scorer, code_hash = original_scorer(repo)
    paper = json.loads((ROOT / 'published.json').read_text(encoding='utf-8'))
    assert paper['neurips23']['columns'] == [case_name(k, p) for k, p in CASES]
    lf = paper['icml26']['values']['LassoFlexNet']
    neur = paper['neurips23']['values']
    result = []
    reference = {}
    for i, (kind, frac) in enumerate(CASES):
        case = case_name(kind, frac)
        print('Replaying', case, flush=True)
        ours, selected = replay(OUT / f'{case}-flow.json', scorer, reference)
        full, all_cols = replay(OUT / f'{case}-all.json', scorer, reference)
        score = lf[PAPER_IDX[i]]
        mlps = {m: vals[i] for m, vals in neur.items() if m.endswith('+ MLP') and vals[i] is not None}
        best = max(mlps.values())
        result.append(dict(case=case, label=TITLES[i], table=7 if i < 2 else 8,
                           printed=score, flow=selected, full=all_cols,
                           delta_if_auc=selected['auroc'] - score,
                           delta_if_accuracy_pp=selected['accuracy_pct'] - 100 * score,
                           local_gain_auc=float((ours[:, 1] - full[:, 1]).mean()),
                           local_gain_pp=float((ours[:, 0] - full[:, 0]).mean()),
                           local_wins_auc=int((ours[:, 1] > full[:, 1]).sum()),
                           local_wins_accuracy=int((ours[:, 0] > full[:, 0]).sum()),
                           best_paper_mlp=best, best_methods=[m for m, v in mlps.items() if v == best],
                           delta_best_mlp_if_auc=selected['auroc'] - best,
                           no_fs_paper=mlps['No FS + MLP'], deep_lasso=mlps['Deep Lasso + MLP']))
    mappings = {}
    for kind, indices in [('corrupted_feats', (0, 1, 2, 3)), ('secondorder_feats', (0, 1, 4, 5))]:
        subset = [result[i] for i in indices]
        assert [r['printed'] for r in subset] == lf
        mappings[kind] = dict(cases=[r['case'] for r in subset],
                              paper_mean=float(np.mean(lf)),
                              local_auc=float(np.mean([r['flow']['auroc'] for r in subset])),
                              mean_delta_auc=float(np.mean([r['delta_if_auc'] for r in subset])),
                              mean_delta_accuracy_pp=float(np.mean([r['delta_if_accuracy_pp'] for r in subset])),
                              higher_auc=sum(r['delta_if_auc'] > 0 for r in subset),
                              higher_accuracy=sum(r['delta_if_accuracy_pp'] > 0 for r in subset))
    return dict(upstream=REV, scorer_sha256=code_hash, seeds=list(REPEATS), mappings=mappings,
                prediction_arrays=len(result)*len(REPEATS)*2, test_rows=len(reference['test']),
                results=result)


def tables(summary):
    rows = summary['results']
    assert tuple(r['label'] for r in rows) == TITLES
    audit = json.loads((OUT / 'table-audit.json').read_text(encoding='utf-8'))['matches']
    a, b = (audit['ICML8-NeurIPS' + k] for k in ('2', '3'))
    assert a['cells'] == b['cells'] == 348
    copy, product = (summary['mappings'][k] for k in ('corrupted_feats', 'secondorder_feats'))
    assert [r['case'] for r in rows if r['delta_if_auc'] > 0] == ['secondorder_feats-75']
    assert all(r['delta_if_accuracy_pp'] < 0 and abs(r['delta_if_auc']) > .0005 for r in rows)
    gains = [r['local_gain_auc'] for r in rows]
    lines = [
        '# Higgs 98k 与论文报告值的直接比较',
        '',
        '按 NeurIPS 的二分类评分代码把报告值解读为 AUROC，'
        f"若表 8 对应加噪副本，我们在四个条件下均低于 LassoFlexNet，四项等权平均相差 {copy['mean_delta_auc']:+.4f}。"
        f"若表 8 对应二阶乘积，四项平均相差 {product['mean_delta_auc']:+.4f}，"
        f"仅二阶乘积占 75% 时高于论文值（{rows[5]['delta_if_auc']:+.4f}）。"
        '按表注直读为准确率时，两种解释下均无领先项。以上差值直接对照论文中的端到端模型，未使用本地 LassoFlexNet 复现的分数。',
        '',
        '![按两种指标解释的论文差值](claim-gaps.png)',
        '',
        '## LassoFlexNet 论文数值的两种读法',
        '',
        '以下差值均为我们减去论文原数。若原数是 AUROC，看左侧两列。若原数是准确率，看右侧两列。'
        '± 为同一划分下 10 个下游 MLP 种子的样本标准差。表 8 的两组数分别代入两种特征构造，一共只有四个独立的论文报告值。',
        '',
        '| 本地输入 | ICML 表 | 原数 | 我们的 AUROC | 若为 AUROC，差值 | 我们的准确率 | 若为准确率，差值（百分点） |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        f = r['flow']
        lines.append(f"| {r['label']} | {r['table']} | {r['printed']:.3f} | "
                     f"{f['auroc']:.4f} ± {f['auroc_sd']:.4f} | {r['delta_if_auc']:+.4f} | "
                     f"{f['accuracy_pct']:.2f}% ± {f['accuracy_sd_pp']:.2f} | {r['delta_if_accuracy_pp']:+.2f} |")
    lines += ['', '## 如何判断指标和输入条件', '',
              '1. [NeurIPS 配置](https://github.com/vcherepanova/tabular-feature-selection/blob/' + REV +
              '/config/dataset/higgs_small.yaml)把 Higgs 设为二分类。[测试函数](https://github.com/vcherepanova/tabular-feature-selection/blob/'
              + REV + '/deep_tabular/utils/testing.py#L42-L46)将原始预测的 AUROC 作为 score，'
              '[验证选模](https://github.com/vcherepanova/tabular-feature-selection/blob/' + REV +
              '/train_deep_model.py#L70-L108)和调参使用这项分数。'
              f"用原测试函数回放 {summary['prediction_arrays']} 组本地测试预测，全部与独立复算的 AUROC 一致。"
              '这能核实公开评估代码的行为。两篇论文表注将分类指标写作准确率，'
              '[LassoFlexNet 官方仓库](https://github.com/BorealisAI/lassoflexnet/tree/0f028e8c5d571d80fac34f9e84a85b25a8a41e87)'
              '在核对时只提供 README，尚不能直接验证其端到端模型的计分方式。',
              '2. [ICML 2026 定稿表 7、8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lui26a/lui26a.pdf#page=19)'
              '的表 8 标题写 corrupted features，表下注释和附录 C.3 又写 second-order。'
              f"按数据集、方法、下游模型和比例对齐，表 8 与加噪副本表有 {a['total']}/348 格完全一致，"
              f"与二阶乘积表有 {b['total']}/348 格一致。仅看 Higgs 分别为 {a['by_dataset']['HI']}/29、"
              f"{b['by_dataset']['HI']}/29。比较的是共有基线，不能据此断定 LassoFlexNet 自身的输入。"
              '因此优先查看加噪副本，同时保留二阶乘积的条件比较。', '',
              '## 与 NeurIPS 2023 的同类 MLP 对照', '',
              '根据公开神经网络评分代码，以下将 [NeurIPS 表 1–3](https://proceedings.neurips.cc/paper_files/paper/2023/file/'
              '82f39c7409155b74d15d73b048f06771-Paper-Datasets_and_Benchmarks.pdf#page=7)的 HI 神经网络分数按 AUROC 解读。'
              '只在 MLP 行内取最佳值。最后两列的本地比较使用相同划分和下游种子。'
              f"选列后共 {sum(g > 0 for g in gains)}/6 组均值超过全列，AUROC 变化范围为 {min(gains):+.4f} 至 {max(gains):+.4f}。",
              '', '| 本地输入 | 论文全列 | 论文 Deep Lasso | 论文最佳 MLP | 我们的 AUROC | 与论文最佳差值 | 本地全列 AUROC | 本地选列增益 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        names = '、'.join(m.removesuffix(' + MLP') for m in r['best_methods'])
        lines.append(f"| {r['label']} | {r['no_fs_paper']:.3f} | {r['deep_lasso']:.3f} | "
                     f"{names} {r['best_paper_mlp']:.3f} | {r['flow']['auroc']:.4f} | "
                     f"{r['delta_best_mlp_if_auc']:+.4f} | {r['full']['auroc']:.4f} | {r['local_gain_auc']:+.4f} |")
    lines += ['', '## 比较范围', '',
              '统一用 63,732 行训练、14,708 行验证和 19,610 行测试。Flow + gate + ADMM 每个条件仅训练一次，'
              '对 56 或 112 列排序并取前 28 列。全列和选列后的 MLP 均用种子 0 至 9、固定默认配置。'
              '在验证集上按 AUROC 早停，在测试集上同时计算 AUROC 和 logit 阈值 0 的准确率。'
              '复用原四组已核验的 0 至 2 号种子，其他预测均为新运行。作者报告的 100 次超参数搜索未在本地执行。'
              '同一划分的重复初始化无法反映样本划分或选列重训带来的不确定性。原表只保留三位小数。'
              '比较不构成显著性检验或同预算排名。', '',
              '[矢量图](claim-gaps.pdf) · [论文原表和早期本地复现](COMPARISON.md) · [实验记录](PROTOCOL.md) · '
              '[逐组差值](claims/summary.json) · [跨表核对](claims/table-audit.json) · [逐样本预测](claims/)']
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--upstream', type=Path, default=Path('.tmp/neurips23-upstream'))
    report = collect(ap.parse_args().upstream)
    (OUT / 'summary.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    (ROOT / 'CLAIMS.md').write_text(tables(report), encoding='utf-8')
    for r in report['results']:
        print(r['label'], r['flow']['auroc'], r['delta_if_auc'], r['delta_if_accuracy_pp'])
