"""Build the offline benchmark explorer from frozen results, without model inference."""
import json
from pathlib import Path
import subprocess

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from experiments.ours_vs_lasso.plot_dag_benchmark import DOC, REV, checked_means
from experiments.ours_vs_lasso.neural_baselines import NEURAL_METHODS, local_flex_points

ROOT = Path(__file__).resolve().parents[2]
DEST = DOC / 'dimension-benchmark'
GIT_RESULTS = 'Feature-Selection-Benchmark/results/external-data'
DIMS = [128, 256, 512, 1024, 2048]
TASKS = {'ring+xor': ('Ring + XOR', 4), 'xor': ('XOR', 2), 'ring': ('Ring', 2),
         'ring+xor+sum': ('Ring + XOR + Sum', 6)}
REAL_NAMES = {'arcene': 'Arcene', 'coil20': 'COIL-20', 'dexter': 'Dexter', 'dorothea': 'Dorothea',
              'fashion': 'Fashion-MNIST', 'gisette': 'Gisette', 'har': 'HAR', 'isolet': 'ISOLET',
              'madelon': 'Madelon', 'mice': 'Mice', 'mnist': 'MNIST'}


def read(path):
    return json.loads(path.read_bytes())


def dimension_tasks():
    points = read(DEST / 'points.json')
    assert len(points) == 452
    flex = local_flex_points(ROOT)
    visible = set(NEURAL_METHODS) | {'on', 'off'}
    result = []
    for task, (name, k) in TASKS.items():
        series = {}
        for row in points:
            if row['task'] == task and row['method'] in visible:
                values = series.setdefault(row['method'], {'v': [None] * len(DIMS)})['v']
                idx = DIMS.index(row['dimension'])
                assert values[idx] is None
                values[idx] = round(row['recall'] * 100, 6)
        assert series.keys() == visible
        series['flex'] = {'v': [round(100 * flex[task,'flex',d], 6) if (task,'flex',d) in flex else None
                                for d in DIMS]}
        result.append(dict(id=task, name=name, kind='dim', k=k, x=DIMS, series=series))
    return result


def dag_tasks():
    data = read(DOC / 'dag-benchmark/plot-data.json')
    assert data['benchmark_commit'] == REV
    methods = {key: data['benchmark_percent'][label] for key, label in NEURAL_METHODS.items()}
    methods.update(on=checked_means(data['current_folds']), off=checked_means(data['off_folds']))
    output = []
    for i, (task, label, k) in enumerate([('chain','DAG · Chain',7), ('fork','DAG · Chain + Fork',81)]):
        series = {m: {'v': [round(v,6) for v in vs[2*i:2*i+2]]} for m, vs in methods.items()}
        output.append(dict(id=task, name=label, kind='dag', k=k, x=[k,2*k], series=series))
    return output


def real_tasks():
    tree = REV + ':' + GIT_RESULTS
    files = subprocess.check_output(['git','ls-tree','--name-only',tree], cwd=ROOT).decode().splitlines()
    grid = np.linspace(0, 1, 101)
    result = {t: dict(id=t, name=n, kind='roc', x=[0, *range(101)], series={}) for t,n in REAL_NAMES.items()}
    for filename in files:
        task, method = Path(filename).stem.split('-', 1)
        if method not in NEURAL_METHODS:
            continue
        raw = json.loads(subprocess.check_output(['git','show',tree+'/'+filename], cwd=ROOT))
        y, score = np.asarray(raw['y']), np.asarray(raw['y-hat'])
        auc = roc_auc_score(y, score, multi_class='ovr')
        assert abs(auc - raw['auroc']) < 1e-7, filename
        predictions = [(y, score)] if score.ndim == 1 else [(y == c, score[:,c]) for c in range(score.shape[1])]
        curves = []
        for labels, probabilities in predictions:
            fpr, tpr, _ = roc_curve(labels, probabilities, drop_intermediate=False)
            curves.append(np.interp(grid, fpr, tpr))
        v = np.r_[0., np.mean(curves, axis=0)] * 100
        result[task]['series'][method] = dict(v=v.round(4).tolist(), auc=round(auc, 8))
    assert all(t['series'] for t in result.values())
    return list(result.values())


if __name__ == '__main__':
    tasks = dimension_tasks() + dag_tasks() + real_tasks()
    template = Path(__file__).with_name('benchmark_explorer.template.html').read_text(encoding='utf-8-sig')
    token = '__TASK_DATA__'
    assert template.count(token) == 1
    packed = json.dumps(tasks, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    (DEST/'benchmark-explorer.html').write_text(template.replace(token, packed), encoding='utf-8')
    print(len(tasks), 'task views;', sum(len(t['series']) for t in tasks), 'clickable series')
