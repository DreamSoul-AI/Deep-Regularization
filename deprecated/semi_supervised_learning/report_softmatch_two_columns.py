"""After training only. Verify paired traces and independently reconstruct SoftMatch weights."""
import argparse
import csv
import json
from pathlib import Path

import torch
import numpy as np

from . import softmatch_two_columns as sm
from . import ssl_two_columns as s
from .report_ssl_two_columns import metrics, boundary_distance, require

ARMS = ('plain', 'fix', 'soft')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def verify_weights(probs, weights):
    shape = (s.STEPS, s.BATCH)
    require(probs.shape == (*shape, 2) and weights.shape == shape, 'Invalid trace size')
    require(np.allclose(probs.sum(-1), 1.) and (probs >= 0).all(), 'Invalid probabilities')
    require(((weights > 0) & (weights <= 1)).all(), 'Invalid weights')
    # Independent CPU/float64 EMA using class ratios, not the training implementation.
    p = probs.astype('f8')
    av = p.mean(1)
    for i in range(1, len(av)):
        av[i] += .999 * (av[i-1] - av[i])
    z = p / (av[:, None, :] + 1.e-6)
    c = z.max(-1) / z.sum(-1)
    mu, var = c.mean(1), c.var(axis=1, ddof=1)
    last_mu, last_var = .5, 1.
    for i in range(len(mu)):
        last_mu = mu[i] = .999 * last_mu + .001 * mu[i]
        last_var = var[i] = .999 * last_var + .001 * var[i]
    expected = np.exp(-.5 * (np.minimum(c - mu[:, None], 0.) / (.5 * np.sqrt(var[:, None]))) ** 2)
    err = abs(expected - weights).max()
    require(err < 5e-5, f'Weight mismatch {err}')
    return dict(max_abs_error=float(err), final_mu=float(mu[-1]), final_variance=float(var[-1]))


def near(task, x):
    mask = np.zeros(len(x), bool)
    mask[np.argsort(boundary_distance(task, x), kind='stable')[:len(x)//10]] = True
    return mask


def diagnostic(task, x, y, test, hidden, old, new, base, curves):
    probs, weights = new['probs'], new['weights']
    row = verify_weights(probs, weights)
    nb = near(task, x[test])
    row.update(n=len(test), near_n=int(nb.sum()))
    right = {}
    for key, z in zip(ARMS, (*base, new['logits'])):
        stats = metrics(z, y[test])
        right[key] = z.argmax(1) == y[test]
        row.update({key+'_'+m: stats[m] for m in ('correct', 'accuracy', 'nll')})
        row[key+'_near_correct'] = int(right[key][nb].sum())
    for ref in ('plain', 'fix'):
        row['gains_vs_'+ref] = int((right['soft'] & ~right[ref]).sum())
        row['losses_vs_'+ref] = int((~right['soft'] & right[ref]).sum())
    draw = old['real_draws']
    label = y[hidden][draw]
    is_near = near(task, x[hidden])[draw]
    correct = probs.argmax(2) == label
    require(np.array_equal(old['real_accepted'], old['real_confidence'] >= .95), 'FixMatch mask')
    for region, mask in [('near', is_near), ('far', ~is_near)]:
        row[region+'_draws'] = int(mask.sum())
        for key, w, pseudo in [('fix', old['real_accepted'], old['real_pseudo']),
                               ('soft', weights, probs.argmax(2))]:
            row[key+'_'+region+'_weight'] = float(w[mask].sum(dtype='f8'))
            row[key+'_'+region+'_right'] = float(w[mask & (pseudo == label)].sum(dtype='f8'))
        # Post-hoc time windows. No classifier or checkpoint is selected here.
        weighted = weights * mask
        curves[task][region] += np.stack([mask, weighted, weighted * correct]).reshape(
            3, 12, -1).sum(2, dtype='f8')
        for phase, sl in [('start', slice(100)), ('mid', slice(100, -100)), ('end', slice(-100, None))]:
            key = region+'_'+phase
            row[key+'_mass'] = float(weights[sl][mask[sl]].sum(dtype='f8'))
            row[key+'_correct'] = float(weights[sl][mask[sl] & correct[sl]].sum(dtype='f8'))
    row['soft_first100'] = float(weights[:100].mean(dtype='f8'))
    row['soft_last100'] = float(weights[-100:].mean(dtype='f8'))
    return row


def verify(run, replay, original):
    a, b = read(run/'complete.json'), read(replay/'complete.json')
    require(a['model_sha'] == b['model_sha'] == s.sha(Path(s.__file__)), 'Model code changed')
    require(a['train_sha'] == s.sha(Path(sm.__file__)), 'Training code changed')
    src = s.SHARED/sm.PREP
    require(a['manifest_sha'] == b['manifest_sha'] == sm.MANIFEST == s.sha(src/'manifest.json'), 'Inputs')
    raw = read(original/'complete.json')['results']
    old = {r['case']: r for r in raw}
    new = {r['name']: r for r in a['records']}
    past = {r['name']: r for r in b['records']}
    require(len(old) == len(raw) == len(new) == len(past) == len(a['records']) == len(b['records']) == 36,
            'Missing or duplicated Fold')
    rows, same_x = [], {}
    curves = {t: {region: np.zeros((3, 12)) for region in ('near', 'far')} for t in s.TASKS}
    for cell, x, y, split in s.all_inputs():
        task, seed, fold, name = (cell[k] for k in ('task', 'seed', 'fold', 'name'))
        require(np.array_equal(same_x.setdefault((seed, fold), x), x), 'Different coordinates')
        r, prev, orig = new[name], past[name], old[name]
        file, replay_file = run/(name+'.npz'), replay/(name+'.npy')
        raw_file, red_file = original/file.name, src/file.name
        require(s.sha(file) == r['output'] and s.sha(replay_file) == prev['logits'] and
                s.sha(raw_file) == orig['sha256'] and s.sha(red_file) == prev['sha'] == r['sha'], name)
        require(s.case_seed(cell) == r['seed'] == prev['seed'] == orig['seed'] and
                r['init_sha256'] == orig['init_sha256'] and orig['source'] == cell['sha256'], name)
        few, hidden = s.hide_labels(split['train'], r['seed'])
        test = split['test']
        with np.load(red_file, allow_pickle=False) as red:
            for k, val in [('labeled_x', x[few]), ('labeled_y', y[few]),
                           ('unlabeled_x', x[hidden]), ('test_x', x[test])]:
                require(np.array_equal(red[k], val), name+' '+k)
        with np.load(file, allow_pickle=False) as d, np.load(raw_file, allow_pickle=False) as past_data:
            for k in ('labeled', 'draws', 'strong'):
                require(s.fingerprint(past_data['real_'+k]) == r['trace'][k] == prev['trace'][k], name+' '+k)
            for k, indices in [('test', test), ('few', few), ('hidden', hidden)]:
                require(np.array_equal(past_data[k], indices), name+' '+k)
            base = np.load(replay_file, allow_pickle=False)
            require(np.array_equal(base, past_data['logits'][3:]), name+' replay')
            row = diagnostic(task, x, y, test, hidden, past_data, d, base, curves)
        rows.append(dict(task=task, seed=seed, fold=fold, **row))
    require(len(rows) == 36 and len(same_x) == 18, 'Incomplete experiment')
    return rows, curves


def plot(curves, font, output):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt, font_manager

    font_manager.fontManager.addfont(font)
    plt.rcParams['font.family'] = font_manager.FontProperties(fname=font).get_name()
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.7))
    fig.subplots_adjust(left=.068, right=.966, bottom=.20, top=.745, wspace=.15)
    fig.text(.055, .91, 'SoftMatch 训练中，哪些伪标签逐渐变准了？', fontsize=17, color='#153349')
    t = np.arange(100, 1201, 100)
    for ax, task in zip(axes, s.TASKS):
        ax.set_title(task.upper() if task == 'xor' else 'Ring', fontsize=13, loc='left')
        ax.set(ylim=(40, 104), xlim=(55, 1245), xticks=[100, 300, 600, 900, 1200],
               yticks=list(range(40, 101, 10)))
        ax.set_yticklabels([str(v)+'%' for v in range(40, 101, 10)])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors='#425e6c')
        ax.grid(axis='y', color='#e4ebef')
        n, w, right = curves[task]['near']
        _, other, other_right = curves[task]['far']
        ax.plot(t, 100*w/n, color='#67728d', lw=2, ls='--', label='边界附近的平均权重')
        ax.plot(t, 100*right/w, color='#bf5128', lw=2.4, marker='o', ms=4, label='边界附近的伪标签正确率')
        ax.plot(t, 100*other_right/other, color='#007e76', lw=2.4, marker='o', ms=4, label='其余位置的伪标签正确率')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper right', bbox_to_anchor=(.98, .9),
               ncol=3, frameon=False, fontsize=10)
    fig.text(.055, .055, '每 100 步合并 18 个 Fold 的实际抽样。边界附近取各 Fold 最近的一成无标签行。正确率按训练权重计算。',
             fontsize=10, color='#425e6c')
    with output.open('xb') as stream:
        fig.savefig(stream, format='png', dpi=126)
    plt.close(fig)


def summarize(rows):
    def total(k):
        return sum(r[k] for r in rows)
    def avg(k):
        return total(k)/len(rows)
    require(len(rows) == 18 and total('n') == 3000 and total('near_n') == 288, 'Incomplete task')
    for arm in ARMS:
        print(arm, 'accuracy / NLL / boundary hits / seed accuracy %',
              round(100*avg(arm+'_accuracy'), 4), round(avg(arm+'_nll'), 6), total(arm+'_near_correct'),
              [round(100*np.mean([r[arm+'_accuracy'] for r in rows if r['seed'] == seed]).item(), 4)
               for seed in range(3)])
    for ref in ('plain', 'fix'):
        print('soft vs', ref, 'gains/losses', total('gains_vs_'+ref), total('losses_vs_'+ref))
    for arm in ('fix', 'soft'):
        for region in ('near', 'far'):
            weight = total(arm+'_'+region+'_weight')
            print(arm, region, 'weight, weighted precision %', round(100*weight/total(region+'_draws'), 4),
                  round(100*total(arm+'_'+region+'_right')/weight, 4) if weight else None)
    print('avg first and last 100 weights / final variance / max error',
          avg('soft_first100'), avg('soft_last100'), avg('final_variance'), max(r['max_abs_error'] for r in rows))
    for region in ('near', 'far'):
        print(region, 'early, middle, final weighted precision %',
              [round(100*total(region+'_'+p+'_correct')/total(region+'_'+p+'_mass'), 3)
               for p in ('start', 'mid', 'end')])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--replay', type=Path, required=True)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--csv', type=Path)
    parser.add_argument('--plot', type=Path)
    parser.add_argument('--font', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows, curves = verify(args.run, args.replay, args.original)
    for t in s.TASKS:
        print(t)
        summarize([r for r in rows if r['task'] == t])
    if args.plot:
        if not args.font:
            parser.error('--plot requires --font')
        plot(curves, args.font, args.plot)
    if args.csv:
        with args.csv.open('x', encoding='utf-8', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
