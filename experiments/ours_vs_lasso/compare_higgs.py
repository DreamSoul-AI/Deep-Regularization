"""Rebuild the Higgs paper and local comparison after auditing per-example predictions."""
import json

import numpy as np
from sklearn.metrics import roc_auc_score
import torch

from higgs_lassoflexnet import SETTINGS, sha
from neurips23_higgs import CONDITIONS, K, PARTS, REV, SEEDS
from report_neurips23_higgs import ROOT, verify


HEAD = ['随机 50%', '随机 75%', '二阶 50%', '二阶 75%']
LABELS = {'flow': '我们的方法 → MLP', 'mlp': '本地 LassoFlexNet → MLP',
          'univariate': '单变量 F 检验 → MLP', 'all': '全列 MLP', 'native': '本地 LassoFlexNet 端到端'}


def table(head, rows):
    return '\n'.join('| ' + ' | '.join(row) + ' |' for row in
                     [head, ['---'] + ['---:'] * (len(head) - 1), *rows])


def read_papers():
    ref = json.loads((ROOT / 'published.json').read_text(encoding='utf-8'))
    assert ref['columns'] == [f'{kind}-{int(p*100)}' for kind, p in CONDITIONS]
    n, l = (ref[k]['values'] for k in ('neurips23', 'icml26'))
    assert set(l) - set(n) == {'LassoFlexNet'} and set(n) <= set(l)
    assert len(n) == 20 and sum(x is not None for v in n.values() for x in v) == 87
    assert sum(x is not None for v in l.values() for x in v) == 62
    assert ref['neurips23']['columns'][0:2] + ref['neurips23']['columns'][4:] == ref['columns']
    for m in n:
        assert len(n[m]) == 6 and len(l[m]) == 4
        for start in (0, 2, 4):
            assert all((a is None) == (b is None) for a, b in zip(n[m][start:start+2], l[m][:2]))
    return ref, n, l


def paper_table(ref, n, l):
    def source_rows(data):
        return [[m, *['—' if v is None else f'{v:.3f}' for v in row]] for m, row in data.items()]

    def matches(n_start, l_start):
        return sum(n[m][n_start+i] == l[m][l_start+i] for m in n for i in (0, 1)
                   if n[m][n_start+i] is not None)

    assert (matches(0, 0), matches(2, 2), matches(4, 2)) == (22, 26, 3)
    return [
        '## 论文原表中的 Higgs 98k（HI）',
        '两篇论文表注都把分类指标写作准确率。'
        '[NeurIPS 二分类测试代码](https://github.com/vcherepanova/tabular-feature-selection/blob/'
        + REV + '/deep_tabular/utils/testing.py#L43-L46)返回 AUROC。'
        '缺少作者逐样本预测，无法据此确定 LassoFlexNet 的 HI 行具体使用了哪种指标。'
        '下表保留论文小数，不将它们换算为本地准确率，也不计算跨来源名次。',
        '### NeurIPS 2023',
        f"[表 1、2、3]({ref['neurips23']['source']}#page=7)分别为独立高斯噪声、"
        '原始特征加噪后的副本和两列的乘积。当前本地试跑对应表 1、3。'
        'FT 代表 FT-Transformer。破折号表示主表未报告。',
        table(['方法', *HEAD[:2], '加噪副本 50%', '加噪副本 75%', *HEAD[2:]], source_rows(n)),
        '### ICML 2026  LassoFlexNet',
        f"[表 7、8]({ref['icml26']['source']}#page=19)中的表 7 是独立高斯噪声。"
        '表 8 标题写 corrupted features，表注后半段和附录 C.3 又写 second-order features。'
        '逐个核对同一方法、骨干和比例下的 HI 三位小数，29 个共有基线值中，表 7 与 NeurIPS 表 1 有 22 个相同。'
        '表 8 与 NeurIPS 表 2 有 26 个相同，与表 3 只有 3 个相同。'
        '仅凭这些数字无法判定作者训练 LassoFlexNet 时究竟用了哪一种扩列方式，因此单列原表编号。',
        table(['方法', *HEAD[:2], '表 8 · 50%', '表 8 · 75%'], source_rows(l)),
        'ICML 定稿附录 C.2 描述了 100 次 Optuna 搜索及 10 次随机初始化。'
        'LassoFlexNet 直接预测并自行稀疏化，未指定保留 28 列。'
        '预印本中对应的是[表 3、4](https://arxiv.org/html/2603.20631v1#S7.SS1)。'
        'TabZilla 中的同名任务和另一类扰动实验不计入这四组。',
    ]


def verify_flex(case, ref, reference):
    result, archives = {}, {}
    for phase in ('native', 'mlp'):
        path = ROOT / 'flex' / f'{case}-{phase}.json'
        rec = json.loads(path.read_text(encoding='utf-8'))
        assert rec['case'] == case and rec['phase'] == ('fit' if phase == 'native' else 'mlp')
        assert rec['upstream'] == REV and rec['input_sha256'] == ref['train_input_sha256']
        assert rec['n_inputs'] == ref['n_inputs'] and rec['config'] == SETTINGS
        assert rec['sha256'] == sha(path.with_suffix('.npz'))
        with np.load(path.with_suffix('.npz'), allow_pickle=False) as z:
            for key in (*PARTS, 'labels'):
                assert np.array_equal(z[key], reference[key])
            scores, top = z['scores'], z['selected']
            assert scores.shape == (ref['n_inputs'],) and np.isfinite(scores).all()
            assert np.array_equal(torch.topk(torch.as_tensor(scores), K).indices.numpy(), top)
            if phase == 'native':
                assert len(z['fit']) == 50985 and len(z['inner_val']) == 12747
                assert np.array_equal(np.sort(np.r_[z['fit'], z['inner_val']]), np.sort(reference['train']))
                for key in ('fit', 'inner_val'):
                    assert np.array_equal(z[key], reference.setdefault(key, z[key].copy()))
                history = rec['history'][1:]
                assert len(history) == SETTINGS['path_size'] or history[-1]['active'] == 0
                best = min(history, key=lambda h: h['validation_bce'])
                assert best['penalty'] == rec['selected_lambda'] and rec['selected_lambda'] > 0
                assert best['validation_bce'] == rec['selected_validation_bce']
                assert max(h['max_update_hierarchy_violation'] for h in history) <= 1e-6
                assert np.count_nonzero(scores) == rec['active'] == best['active']
                native_scores = scores.copy()
                results = [rec]
            else:
                assert np.array_equal(scores, native_scores) and rec['parent'] == archives['native']['sha256']
                assert rec['mlp'] == ref['mlp'] and rec['hyp'] == ref['hyp']
                assert rec['original_kept'] == int((top < K).sum())
                results = rec['results']
                assert tuple(r['seed'] for r in results) == SEEDS
            pred = np.atleast_2d(z['logits'])
            assert pred.shape == (len(results), len(z['test'])) and np.isfinite(pred).all()
            vals = np.array([[np.mean((p >= 0) == z['labels']), roc_auc_score(z['labels'], p)]
                             for p in pred])
            np.testing.assert_allclose(vals, [[r['accuracy'], r['auroc']] for r in results],
                                       rtol=0, atol=1e-12)
            vals[:, 0] *= 100
            result[phase] = vals
            archives[phase] = rec
    return result, archives


def collect():
    ref, n, l = read_papers()
    reference, rows, details = {}, [], []
    for case in ref['columns']:
        cell = {}
        for method in ('flow', 'univariate', 'all'):
            path = ROOT / 'evidence' / f'{case}-{method}.json'
            cell[method], _ = verify(path, reference)
        flow = json.loads((ROOT / 'evidence' / f'{case}-flow.json').read_text(encoding='utf-8'))
        scores, meta = verify_flex(case, flow, reference)
        cell.update(scores)
        rows.append(cell)
        details.append(meta)
    return ref, n, l, rows, details


def build(ref, n, l, rows, details):
    diff = np.stack([r['flow'] - r['mlp'] for r in rows])
    wins = (diff > 0).sum(axis=(0, 1))
    joint = (diff > 0).all(axis=-1).sum()
    output = ['# Higgs 98k 论文结果与本地复现',
              f'同样选 28 列再训练 MLP，Flow + gate + ADMM 在四种设置上的平均准确率比本地 LassoFlexNet 选列高 '
              f'{diff[:, :, 0].mean():.2f} 个百分点，平均 AUROC 高 {diff[:, :, 1].mean():.4f}。'
              f'分别统计 12 次下游种子配对，准确率领先 {wins[0]} 次，AUROC 领先 {wins[1]} 次，'
              f'两项同时领先 {joint} 次。所有配对共用同一数据划分，不能当作 12 次独立数据抽样。',
              '四列分别对应 28 或 84 个独立高斯特征、28 或 84 个二阶乘积特征。'
              '比例按新增特征占总输入列数计算。所有本地方法共用 19,610 个测试样本。']
    for i, metric in enumerate(('测试准确率', '测试 AUROC')):
        fmt = (lambda v: f'{v:.2f}%') if i == 0 else (lambda v: f'{v:.4f}')
        lines = [[label, *[fmt(r[k][:, i].mean()) for r in rows]] for k, label in LABELS.items()]
        units = '（百分点）' if i == 0 else ''
        delta = [f'{d:+.2f}' if i == 0 else f'{d:+.4f}' for d in diff[:, :, i].mean(1)]
        lines.append(['我们减 LassoFlexNet 选列版' + units, *delta])
        output += ['## 本地' + metric, table(['方法', *HEAD], lines)]
    output += ['前三行都从全部候选列里选出 28 列。所有 MLP 行按相同的三个下游种子取均值。'
               '端到端行每组只有一个训练种子。差值基于舍入前的同种子 MLP 结果计算。',
               '![论文报告值及本地复现](higgs-comparison.png)',
               '## 本地 LassoFlexNet 的筛选结果',
               table(['指标', *HEAD], [
                   ['输入列数', *[str(m['native']['n_inputs']) for m in details]],
                   ['端到端保留的非零列数', *[str(m['native']['active']) for m in details]],
                   ['选出的 28 列中原始列数', *[str(m['mlp']['original_kept']) for m in details]],
                   ['选定 λ', *[f"{m['native']['selected_lambda']:.6g}" for m in details]],
                   ['我们在三个下游种子中的准确率胜数', *[f'{int((d > 0).sum())}/3' for d in diff[:, :, 0]]],
               ]),
               '二阶乘积列也可能有预测价值。端到端非零列数由模型自行确定，不能等同于统一取前 28 列的预算。'
               '本地 LassoFlexNet 在训练集内部划出 20% 选模型，实际用 50,985 行更新网络，'
               '我们的选择器用 63,732 行。两者下游 MLP 均用 63,732 行训练。',
               *paper_table(ref, n, l),
               '[实验记录](PROTOCOL.md) · [论文数值](published.json) · [原试跑结果](README.md) · '
               '[本地 LassoFlexNet 预测](flex/) · [矢量版](higgs-comparison.pdf) · '
               '[复核脚本](../../../experiments/ours_vs_lasso/compare_higgs.py)']
    return '\n\n'.join(output) + '\n'


if __name__ == '__main__':
    args = collect()
    text = build(*args)
    (ROOT / 'COMPARISON.md').write_text(text, encoding='utf-8')
    print(text.split('## 论文原表')[0])
