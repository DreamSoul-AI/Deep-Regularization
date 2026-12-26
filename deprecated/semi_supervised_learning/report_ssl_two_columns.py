"""Rebuild per-Fold predictions and paired SSL contrasts from the two-column run."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import torch
import numpy as np

from . import ssl_two_columns as s


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def require(value, detail):
    if not value:
        raise ValueError(detail)


def metrics(logits, y):
    z = logits.astype(np.float64)
    require(z.shape == (len(y), 2) and np.isfinite(z).all(), 'Invalid per-row logits')
    loss = np.logaddexp(z[:, 0], z[:, 1]) - z[np.arange(len(y)), y]
    return dict(correct=int((z.argmax(1) == y).sum()), n_test=len(y),
                accuracy=float((z.argmax(1) == y).mean()), nll=float(loss.mean()))


def diagnostics(d, prefix, task, x, y):
    real = prefix == 'real'
    weak = x[d['hidden']] if real else d['pool']
    rule = y[d['hidden']] if real else s.labels_from_coordinates(task, weak)
    if not real:
        require(np.array_equal(rule, d['rule']), 'Oracle answer mismatch')
    require(np.isfinite(weak).all(), 'Nonfinite inputs')
    valid = np.abs(weak).max(1) <= 1
    labeled, ids, conf, pseudo, mask, views = [d[prefix + '_' + key] for key in
         ('labeled', 'draws', 'confidence', 'pseudo', 'accepted', 'strong')]
    require(all(v.shape == (s.STEPS, s.BATCH) for v in (labeled, ids, conf, pseudo, mask))
            and views.shape == (*ids.shape, 2), 'Invalid step count')
    require(labeled.min() >= 0 and labeled.max() < len(d['few' if real else 'train'])
            and ids.min() >= 0 and ids.max() < len(weak), 'Index outside pool')
    require(np.isfinite(views).all() and (conf >= .499999).all() and (conf <= 1).all()
            and np.isin(pseudo, [0, 1]).all(), 'Bad confidence or view')
    require(mask.dtype == bool and np.array_equal(mask, valid[ids] & (conf >= .95)), 'Acceptance mismatch')
    count = int(mask.sum())
    truth = rule[ids[mask]]
    strong = views[mask]
    in_domain = np.abs(strong).max(1) <= 1
    cross = s.labels_from_coordinates(task, strong[in_domain]) != truth[in_domain]
    row = dict(pool=len(weak), outside=int((~valid).sum()), draws=ids.size,
               invalid_draws=int((~valid[ids]).sum()), accepted=count,
               accepted_distinct=len(np.unique(ids[mask])), correct=int((pseudo[mask] == truth).sum()),
               confidence_sum=float(conf.sum(dtype=np.float64)),
               accepted_confidence_sum=float(conf[mask].sum(dtype=np.float64)),
               strong_outside=int((~in_domain).sum()), strong_flips=int(cross.sum()))
    if not real:
        row['condition_correct'] = int((rule[valid] == d['condition'][valid]).sum())
    return row


def paired_summary(rows, a, b):
    da = [r[b + '_accuracy'] - r[a + '_accuracy'] for r in rows]
    dn = [r[b + '_nll'] - r[a + '_nll'] for r in rows]
    by_seed = [mean(v for r, v in zip(rows, da) if r['seed'] == seed) for seed in range(3)]
    return dict(base=a, arm=b, delta_pp=100*mean(da), delta_nll=mean(dn),
                seed_pp=[100*v for v in by_seed],
                wtl=[sum(v > 0 for v in da), sum(v == 0 for v in da), sum(v < 0 for v in da)],
                ceiling=mean(r[a + '_accuracy'] for r in rows) > .99,
                advance=mean(da) >= .01 and min(by_seed) > 0 and mean(dn) <= 0)


def summarize(rows):
    summary = {}
    for task in s.TASKS:
        data = [r for r in rows if r['task'] == task]
        require(len(data) == 18, f'Incomplete {task}')
        scores = {arm: {m: mean(r[arm+'_'+m] for r in data) for m in ('accuracy','nll')} for arm in s.ARMS}
        pairs = {key: paired_summary(data, *pair) for key, pair in s.COMPARISONS.items()}
        totals = {k: sum(r[k] for r in data) for k in data[0] if k.startswith(('gen_', 'real_'))}
        summary[task] = dict(scores=scores, pairs=pairs, diagnostics=totals)
    return summary


def rebuild(folder, source=s.ORIGINAL):
    config = load(folder / 'protocol.json')
    require(config['cells_sha256'] == s.INDEX_SHA and tuple(config['arms']) == s.ARMS,
            'Data or arms changed')
    require(all(s.sha(s.ROOT / item) == digest for item, digest in config['sources'].items()),
            'Source differs from the frozen run')
    completed = load(folder / 'complete.json')['results']
    records = {entry['case']: entry for entry in completed}
    require(len(records) == len(completed) == 36, 'Missing or duplicate entries')
    rows = []
    for case, x, y, split in s.all_inputs(source):
        name = case['name']
        info = load(folder / (name + '.json'))
        path = folder / (name + '.npz')
        require(info == records[name] and info['sha256'] == s.sha(path)
                and info['source'] == case['sha256'], name)
        few, hidden = s.hide_labels(split['train'], s.case_seed(case))
        with np.load(path, allow_pickle=False) as d:
            for k, indices in dict(train=split['train'], test=split['test'], few=few, hidden=hidden).items():
                require(np.array_equal(d[k], indices), f'{name} {k} mismatch')
            require(d['pool'].shape == (4*len(split['train']), 2)
                    and tuple(d['arms']) == s.ARMS and len(d['logits']) == 5, name)
            row = {k: case[k] for k in ('task', 'seed', 'fold')}
            row.update(fit=len(split['train']), labeled=len(few), source=info['source'],
                       init=info['init_sha256'], raw=info['sha256'])
            for arm, logits in zip(s.ARMS, d['logits']):
                for k, v in metrics(logits, y[split['test']]).items():
                    row[arm+'_'+k] = v
            for prefix in ('gen','real'):
                for k, v in diagnostics(d, prefix, case['task'], x, y).items():
                    row[prefix+'_'+k] = v
            rows.append(row)
    return rows, summarize(rows)


def boundary_distance(task, xy):
    """Descriptive only. No thresholds are selected from these distances."""
    if task == 'xor':
        return np.abs(xy).min(axis=-1)
    if task == 'ring':
        return np.abs(np.abs(np.linalg.norm(xy, axis=-1) - .7) - .2302)
    raise ValueError(task)


def boundary_diagnostic(folder, source=s.ORIGINAL):
    """Compare actual training exposure to held-out mistakes, after training only."""
    groups = {t: {k: [] for k in ('error', 'drawn', 'accepted', 'first_step')} for t in s.TASKS}
    for case, x, y, split in s.all_inputs(source):
        task = case['task']
        group = groups[task]
        test = split['test']
        with np.load(folder / (case['name'] + '.npz'), allow_pickle=False) as d:
            mistakes = d['logits'][0].argmax(1) != y[test]
            group['error'].append(boundary_distance(task, x[test][mistakes]))
            weak = d['pool'][d['gen_draws']]
            mask = d['gen_accepted']
            group['drawn'].append(boundary_distance(task, weak[(np.abs(weak) <= 1).all(-1)]))
            group['accepted'].append(boundary_distance(task, weak[mask]))
            when = np.flatnonzero(mask.any(axis=1))
            group['first_step'].append(int(when[0]+1) if len(when) else None)
    result = {}
    for task, samples in groups.items():
        first = samples.pop('first_step')
        result[task] = {'first_accepted_step_by_fold': first}
        for k, chunks in samples.items():
            values = np.concatenate(chunks)
            result[task][k] = dict(n=len(values), median=float(np.median(values)) if len(values) else None)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--source', type=Path, default=s.ORIGINAL)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows, summary = rebuild(args.run, args.source)
    args.report.mkdir(parents=True, exist_ok=False)
    with (args.report / 'folds.csv').open('x', newline='', encoding='utf-8') as stream:
        table = csv.DictWriter(stream, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    s.save_json(args.report / 'summary.json', summary)
    s.save_json(args.report / 'boundary.json', boundary_diagnostic(args.run, args.source))
    print(json.dumps(summary, ensure_ascii=True, indent=2))


if __name__ == '__main__':
    main()
