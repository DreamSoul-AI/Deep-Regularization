"""Recompute local Recall@k from score vectors. Audit the original baseline table separately."""
import argparse
from collections import defaultdict
import csv
import json
import shutil
from pathlib import Path
import numpy as np
from main_tables import OUT, CACHE, ROOT, table, write, dump, read

TASKS = {'xor':2,'ring':2,'ring+xor':4,'ring+xor+sum':6}
DIMS = [128,256,512,1024,2048]
GRID = [(task, d) for task in TASKS for d in DIMS]
DIR = CACHE/'synthetic'


def official(base):
    ref = base/'docs/ours-vs-lasso/flow-dimension-dag'
    result = defaultdict(dict)
    for r in csv.DictReader((ref/'dimension_points.csv').read_text().splitlines()):
        if r['source'] != 'benchmark':
            continue
        task, method, d = r['task'],r['method'],int(r['dimension'])
        path = base/'Feature-Selection-Benchmark/results'/f'{method}-{task}-1000.txt'
        raw = [line.split() for line in path.read_text().splitlines()]
        assert 'bestk' in raw[0][1].lower()
        vals = [float(x[1]) for x in raw[1:] if x and x[0]==f'{task}_{d}_1000']
        assert len(vals)==1 and abs(vals[0]*100-float(r['mean_recall_percent']))<1e-6,(r,vals)
        result[method][task,d] = vals[0]
    assert len(result)==21 and all(set(x)==set(GRID) for x in result.values())
    return result


def verify(meta, scores, support):
    task, d, f = meta['task'],meta['d'],meta['fold']
    k = TASKS[task]
    assert len(support)==k and len(set(support))==k and max(support)<d and min(support)>=0
    assert len(scores)==d and np.isfinite(scores).all()
    order = np.argsort(-np.asarray(scores),kind='stable')
    top = list(map(int,order[:k]))
    hits = len(set(support).intersection(top))
    assert top==meta['metrics']['top_k'] and abs(meta['metrics']['recall_at_k']-hits/k)<1e-10
    v = np.asarray(scores)
    cutoff = v[order[k-1]]
    hi, eq = set(np.flatnonzero(v>cutoff)), set(np.flatnonzero(v==cutoff))
    correct = len(hi.intersection(support))
    needed = k-len(hi)
    low = correct+max(0,needed-len(eq.difference(support)))
    high = correct+min(needed,len(eq.intersection(support)))
    assert low<=hits<=high
    return dict(task=task, d=d, fold=f, k=k, hits=hits, recall=hits/k, top=top,
                support=support, low=low/k, high=high/k, seed=meta.get('seed'), method=meta['method'],
                source=meta.get('source','fresh'), case=meta['sha'])


def evidence(methods):
    cases = read(Path('docs/ranking-dashboard/512/cases.json'))
    existing = {}
    for line in Path('docs/ranking-dashboard/512/verified_results.jsonl').read_bytes().splitlines():
        r = json.loads(line)
        name = {'cae_keras':'cae','lassoflexnet_reimpl_sequential_feasible':'flex'}.get(r['method'], r['method'])
        existing[name,r['task'],r['fold']] = r
    rows, vectors, missing = [], {}, []
    for task,d in GRID:
        for f in range(6):
            key = f'0-{d}-{task}-{f}'
            with np.load(DIR/'mrmr'/(key+'.npz')) as z:
                ref = json.loads(str(z['record']))
                assert ref['data_seed']==0 and ref['n']==(833 if f<4 else 834)
                support = ref['support']
            if d==512:
                assert cases[f'{task}-fold{f}']['support']==support
            for method in methods:
                path = DIR/method/(key+'.npz')
                if path.exists():
                    with np.load(path) as z:
                        meta, scores = json.loads(str(z['record'])), z['scores']
                    assert (meta['method'],meta['task'],meta['d'],meta['fold'])==(method,task,d,f)
                    assert meta['sha']==ref['sha'] and meta['support']==support
                elif d==512 and method not in ('chosen','mrmr'):
                    r = existing[method,task,f]
                    assert r['status']=='ok'
                    meta = dict(r,d=512,method=method,source='dashboard512',sha=ref['sha'])
                    scores = np.asarray(r['scores'])
                else:
                    missing.append((method,task,d,f))
                    continue
                rec = verify(meta,scores,support)
                if method == 'chosen':
                    cfg = meta['config']
                    assert meta['seed']==0 and cfg['batch_size']==256
                    assert (cfg['x_steps'],cfg['warmup_steps'],cfg['admm_steps'])==(1500,3000,6000)
                    rec['config']=cfg
                    rec['factor']=meta['factor']
                if method == 'flex':
                    rec['selected_lambda']=meta['selected_lambda']
                    if 'history' in meta:
                        path=[point for point in meta['history'] if point['penalty']>0]
                        assert min(path,key=lambda e:e['validation_bce'])['penalty']==meta['selected_lambda']
                        rec['history']=meta['history']
                rec['elapsed_seconds']=meta['seconds']
                rows.append(rec)
                if rec['source']=='fresh':
                    vectors[f'{method}/{key}'] = scores
    return rows, vectors, missing


def grid(values):
    result = []
    for method, points in values.items():
        cells = []
        for task in TASKS:
            cells.append(' / '.join('—' if (task,d) not in points else f'{100*points[task,d]:.1f}' for d in DIMS))
        overall = f'{100*np.mean(list(points.values())):.2f}' if len(points)==20 else '—'
        result.append([{'chosen':'Flow + gate + ADMM','flex':'LassoFlexNet 本地复现'}.get(method,method),
                       *cells,overall])
    return table(['方法','XOR','Ring','Ring+XOR','Ring+XOR+Sum','宏平均'],result)


def report(base, strict):
    archive = official(base)
    methods = ['chosen','flex',*sorted(archive)]
    rows, vectors, missing = evidence(methods)
    print('420 official cells checked. Local folds',len(rows),'missing',len(missing),flush=True)
    if strict:
        assert not missing and len(rows)==23*120
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['method'], row['task'], row['d']].append(row)
    values, points = {m:{} for m in methods}, []
    for (name,task,d), chunk in grouped.items():
        if len(chunk)<6:
            continue
        assert sorted(x['fold'] for x in chunk)==list(range(6))
        v = np.array([x['recall'] for x in chunk])
        values[name][task,d] = float(v.mean())
        points.append(dict(method=name, task=task, dimension=d, mean=float(v.mean()),
                           sd=float(v.std(ddof=1)), all_true=int((v==1).sum()), source=chunk[0]['source'],
                           tie_sensitive=sum(x['low']!=x['high'] for x in chunk)))
    for p in points:
        key = p['task'],p['dimension']
        other = [v[key] for v in values.values() if key in v]
        p.update(rank=1+sum(x>p['mean']+1e-12 for x in other), n=len(other))
    details = []
    for p in points:
        if p['method']!='chosen':
            continue
        key = p['task'],p['dimension']
        others = {method:v[key] for method,v in values.items() if key in v and method!='chosen'}
        best = max(others.values())
        winners = [m for m,v in others.items() if abs(v-best)<1e-12]
        details.append([p['task'],p['dimension'],f"{p['mean']*100:.1f} ± {p['sd']*100:.1f}",
                        f"{p['all_true']}/6",f"{p['rank']}/{p['n']}",f"{(p['mean']-best)*100:+.1f}",
                        ', '.join(winners) if len(winners)<6 else f'{len(winners)} 种基线并列'])
    lines = ['# 表 1 · 合成任务的真特征恢复率', '',
             '每格为 6 折 Recall@k 的均值，单位为百分比。四项任务的 k 依次为 2、2、4、6。'
             '同一格内从左到右为 128、256、512、1024、2048 维。宏平均给 20 个条件相同权重。', '',
             *grid(values),'','## Flow 逐条件结果','',
             *table(['任务','维度','均值 ± 标准差','找齐','本地名次','距最佳基线（百分点）','最佳基线'],details),'',
             '同分共用名次。边界同分按置换后的稳定列序取前 k，逐折明细另列最好和最差命中范围。'
             '每个任务和维度共用一个生成种子和 6 个折，折间训练样本有重叠。', '',
             '## 原仓库报告值', '',
             '以下 420 个数逐格对照[上游原文件](https://github.com/AntoinePassemiers/Feature-Selection-Benchmark/tree/8bebfde4cf51554393cda904e088e3f64ad3e350/results)。'
             '原仓库和本地的列置换、归一化、归因样本和排序规则有差异，原表只作参照。', '',
             *grid(archive),'','[逐折命中与来源](folds.json) · [逐格统计](table1.json) · [实验口径](PROTOCOL.md)']
    write(OUT/'table1.md', lines)
    dump(OUT/'table1.json', dict(points=points,missing=missing,official=[dict(method=m,task=t,d=d,value=x)
          for m,vals in archive.items() for (t,d),x in vals.items()]))
    dump(OUT/'folds.json',rows)
    if strict:
        dev=read(CACHE/'synthetic-dev.json')
        for task in TASKS:
            selected=dev[task]['factor']
            scores=dev[task]['dev']
            assert float(max(scores,key=scores.get))==selected
            assert all(r['factor']==selected for r in rows if r['task']==task and r['method']=='chosen')
            for m,v in scores.items():
                filename=f'dev{float(m):g}/1729-1024-{task}-0'
                with np.load(DIR/(filename+'.npz')) as z:
                    meta=json.loads(str(z['record']))
                    assert meta['data_seed']==1729
                    assert verify(meta,z['scores'],meta['support'])['recall']==v
                    vectors[filename]=z['scores']
                    vectors[filename+'-support']=np.array(meta['support'])
        np.savez_compressed(OUT/'ranking-scores.npz', **vectors)
        shutil.copy2(CACHE/'synthetic-dev.json',OUT/'synthetic-dev.json')


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--base',type=Path,required=True)
    ap.add_argument('--strict',action='store_true')
    a = ap.parse_args()
    report(a.base,a.strict)
