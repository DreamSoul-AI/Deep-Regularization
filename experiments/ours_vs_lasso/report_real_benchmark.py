"""Build an auditable score and competition-rank table from original and new predictions."""
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

DATASETS = [
    'arcene', 'madelon', 'dexter', 'dorothea', 'gisette', 'fashion', 'isolet', 'mice', 'har',
    'mnist', 'coil20'
]
BINARY = DATASETS[:5]
LOCAL = {'flow': 'Ours · Flow + gate + ADMM', 'flex': 'LassoFlexNet · 本地二分类复现'}
UNKNOWN_SPLIT = {'mice', 'coil20'}


def metrics(y, prob):
    if prob.ndim == 2 and prob.shape[1] == 2:
        prob = prob[:, 1]
    if prob.ndim == 1:
        return roc_auc_score(y, prob), average_precision_score(y, prob)
    return roc_auc_score(y, prob, multi_class='ovr'), np.mean(
        [average_precision_score(y == c, prob[:, c]) for c in range(prob.shape[1])])


def read_results(benchmark, run, profile):
    src = (benchmark / 'make-real-benchmark-table.py').read_text(encoding='utf-8')
    tree = ast.parse(src)
    methods = next(
        ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'METHOD_NAMES')
    results = {}
    for ds in DATASETS:
        hashes = set()
        for method in [*methods, *LOCAL]:
            local = method in LOCAL
            filename = f'{ds}-{method}'
            path = (run if local else benchmark / 'results/external-data') / (filename + '.json')
            if not path.exists():
                continue
            record = json.loads(path.read_bytes())
            if local:
                assert ds in BINARY
                if record.get('profile', 'full') != profile or record.get(
                        'evaluation_sklearn') != '1.3.2' or record.get(
                            'evaluation_numpy') != '1.24.4':
                    raise ValueError(f'Unexpected budget or evaluation environment in {filename}')
                with np.load(run / (filename + '-pred.npz')) as pred, np.load(
                        run / (filename + '.npz')) as fit:
                    y, prob = pred['y'], pred['prob']
                    selected = np.argsort(fit['scores'])[-record['k']:]
                    assert np.array_equal(selected, pred['selected'])
                    assert fit['scores'].shape == (record['features'], )
            else:
                y, prob = np.asarray(record['y']), np.asarray(record['y-hat'])
            auc, ap = metrics(y, prob)
            if not np.allclose([auc, ap], [record['auroc'], record['aupr']], rtol=0, atol=1e-6):
                raise ValueError(f'Metric recheck failed for {filename}')
            h = hashlib.sha256(y.astype(np.int64).tobytes()).hexdigest()
            hashes.add(h)
            if local and h != record['test_hash']:
                raise ValueError(f'Evaluation labels changed in {filename}')
            # The original table stores both component metrics in float32 before ranking.
            official_score = float(np.sqrt(
                np.float32(record['auroc']) * np.float32(record['aupr'])))
            results[method, ds] = (float(auc), float(ap), official_score, h)
        if ds not in UNKNOWN_SPLIT and len(hashes) != 1:
            raise ValueError(f'Inconsistent fixed test labels: {ds}')
    return [*LOCAL, *methods], results


def build(benchmark, run, out, profile, control=None):
    methods, results = read_results(benchmark, run, profile)
    out.mkdir(parents=True, exist_ok=True)
    evidence = out / 'evidence'
    evidence.mkdir(exist_ok=True)
    for method, dataset in results:
        if method not in LOCAL:
            continue
        for suffix in ('.json', '.npz', '-pred.npz'):
            name = f'{dataset}-{method}{suffix}'
            if (run / name).resolve() != (evidence / name).resolve():
                shutil.copyfile(run / name, evidence / name)
    ranks = {(m, d): 1 + sum(results[j, d][2] > r[2] for j in methods if (j, d) in results)
             for (m, d), r in results.items() if d not in UNKNOWN_SPLIT}
    with (out / 'scores.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow([
            'dataset', 'method', 'source', 'auroc', 'average_precision', 'score', 'rank',
            'number_scored', 'test_labels_sha256', 'status'
        ])
        for ds in DATASETS:
            count = sum((j, ds) in results for j in methods)
            for m in methods:
                r = results.get((m, ds))
                status = ('archived_unmatched_splits' if ds in UNKNOWN_SPLIT else 'scored'
                          ) if r else ('out_of_scope_multiclass' if m in LOCAL and ds not in BINARY
                                       else 'no_local_result' if m in LOCAL else 'archive_missing')
                w.writerow([
                    ds,
                    LOCAL.get(m, m), 'local' if m in LOCAL else 'upstream', *(r[:3] if r else
                                                                              ('', '', '')),
                    ranks.get((m, ds), ''), count, r[3] if r else '', status
                ])
    lines = [
        '# Feature-Selection-Benchmark 真实数据选列比较', '',
        ('Flow + gate + ADMM 和 LassoFlexNet 本地复现使用相同的 75% 训练样本选列。归档基线用全量训练样本选列。'
         '五项二分类任务都使用各自完整的官方训练集拟合下游随机森林，在官方验证集上排名。' if profile == 'reduced' else
         '本表保存已完成的全量选列对照。未完成的组合留空。'), '', '分数为 AUROC 与平均精确率的几何平均。各格按显示舍入前的原表精度排名，同分共享名次。', '',
        '| 二分类任务 | 我们的方法（分数 / 名次） | LassoFlexNet 本地复现（分数 / 名次） | 归档最佳基线 | 有成绩的方法数 |',
        '|---|---:|---:|---|---:|'
    ]
    for d in BINARY:
        sample = [(r[2], m) for (m, ds), r in results.items() if ds == d and m not in LOCAL]
        best_score, best_name = max(sample)
        cells = [
            f'{results[m,d][2]:.4f} / {ranks[m,d]}' if (m, d) in results else '—' for m in LOCAL
        ]
        lines.append('| ' + ' | '.join([
            d, *cells, f'{best_name} ({best_score:.4f})',
            str(sum((m, d) in results for m in methods))
        ]) + ' |')
    if control is not None:
        lines += [
            '', '### 相同选列预算的随机森林对照', '', '三种方法使用同一批 75% 训练样本选列，选列数和下游评价相同。下表的 RF 用特征重要性选列，主表排名只计入原仓库的全量 RF。',
            '', '| 数据集 | 我们的方法 | LassoFlexNet 本地复现 | RF 选列 |', '|---|---:|---:|---:|'
        ]
        for d in BINARY:
            file = control / f'{d}-rf.json'
            if not file.exists():
                continue
            row = json.loads(file.read_bytes())
            assert row['profile'] == 'reduced' and row['evaluation_sklearn'] == '1.3.2'
            assert row['evaluation_numpy'] == '1.24.4' and row['dataset'] == d
            with np.load(control / f'{d}-rf.npz') as rf_scores, np.load(control /
                                                                        f'{d}-rf-pred.npz') as pred:
                auc, ap = metrics(pred['y'], pred['prob'])
                assert np.allclose([auc, ap], [row['auroc'], row['aupr']])
                assert np.isclose(np.sqrt(auc * ap), row['score'])
                assert np.array_equal(np.argsort(rf_scores['scores'])[-row['k']:], pred['selected'])
                assert hashlib.sha256(pred['y'].astype(np.int64).tobytes()).hexdigest() == results['rf', d][3]
                for m in LOCAL:
                    if (m, d) in results:
                        with np.load(run / f'{d}-{m}.npz') as fit:
                            assert np.array_equal(rf_scores['rows'], fit['rows'])
            for suffix in ('.json', '.npz', '-pred.npz'):
                name = d + '-rf' + suffix
                if (control / name).resolve() != (evidence / name).resolve():
                    shutil.copyfile(control / name, evidence / name)
            cells = [f'{results[m,d][2]:.4f}' if (m, d) in results else '—' for m in LOCAL]
            lines.append('| ' + ' | '.join([d, *cells, f'{row["score"]:.4f}']) + ' |')
    lines += [
        '', '### 全部方法与数据集', '', '| 方法 | ' + ' | '.join(DATASETS) + ' |',
        '|---|' + '---:|' * len(DATASETS)
    ]
    for m in methods:
        cells = []
        for d in DATASETS:
            r = results.get((m, d))
            if r is None:
                cells.append('—')
            else:
                rank = ranks.get((m, d))
                cells.append(f'{r[2]:.4f}' + (f' ({rank})' if rank is not None else ''))
        lines.append('| ' + LOCAL.get(m, m) + ' | ' + ' | '.join(cells) + ' |')
    lines += [
        '', '五项二分类任务使用挑战赛固定训练集与验证集。其余六项只显示原表基线。'
        'Mice Protein 和 COIL-20 的归档标签序列分属多个随机划分，保留各自发表分数，省略跨划分名次。'
        '破折号表示没有该方法的相应结果。', '', '[逐项指标与状态](scores.csv) · [逐列分数及逐样本预测](evidence/) · ' +
        ('[实验设置](PROTOCOL.md) · [已完成的全量选列对照](full/README.md) · '
         if profile == 'reduced' else '[实验设置](../PROTOCOL.md) · ') +
        '[上游原始预测](https://github.com/AntoinePassemiers/Feature-Selection-Benchmark/tree/8bebfde4cf51554393cda904e088e3f64ad3e350/results/external-data)'
    ]
    (out / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('Verified original and local rows:', len(results), flush=True)
    for d in BINARY:
        print(d, [(m, round(results[m, d][2], 6), ranks[m, d]) for m in LOCAL if (m, d) in results],
              flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--benchmark', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--profile', choices=['full', 'reduced'], required=True)
    p.add_argument('--control', type=Path, help='Same-budget RF control directory')
    a = p.parse_args()
    build(a.benchmark, a.run, a.out, a.profile, a.control)
