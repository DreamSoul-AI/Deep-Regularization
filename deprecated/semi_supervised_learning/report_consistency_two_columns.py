"""Verify held-out predictions, freeze paired near-boundary groups and plot the input distribution."""
import argparse
import csv
from pathlib import Path

import torch
import numpy as np

from . import consistency_two_columns as cs
from . import report_softmatch_two_columns as previous
from .report_ssl_two_columns import require, metrics

s, sm = cs.s, cs.sm
ARMS = ('plain', 'fix', 'soft', 'vat', 'mt', 'ema', 'soft99')
NAMES = ('普通监督', 'FixMatch', 'SoftMatch 0.999', 'VAT', 'Mean Teacher 学生',
         'Mean Teacher 教师', 'SoftMatch 0.99')


def low_weights(probs):
    """Compute EMAs in float64 by cumulative weighted sums, independently of torch."""
    m = .99
    def ema(x, init):
        power = m**np.arange(1, len(x)+1, dtype=float)
        power = power.reshape((-1,) + (1,)*(x.ndim-1))
        return power * (init + (1-m)*np.cumsum(x/power, axis=0))
    p = probs.astype('f8')
    pmean = p.mean(1)
    ratio = p / (ema(pmean, pmean[0])[:, None, :] + 1e-6)
    score = ratio.max(2)/ratio.sum(2)
    mu = ema(score.mean(1), .5)
    var = ema(score.var(1, ddof=1), 1.)
    return np.exp(-2 * np.minimum(0., score-mu[:, None])**2/var[:, None])


def changes(right, ref, mask):
    return int((mask & right & ~ref).sum()), int((mask & ~right & ref).sum())


def count_row(task, seed, fold, target, pred, arm, boundary):
    stats = metrics(pred[arm], target)
    right = pred[arm].argmax(1) == target
    fields = {}
    for ref in ('plain', 'soft'):
        base = pred[ref].argmax(1) == target
        for k, mask in [('all', np.ones(len(target), bool)), ('near', boundary)]:
            plus, minus = changes(right, base, mask)
            fields[k+'_gains_vs_'+ref] = plus
            fields[k+'_losses_vs_'+ref] = minus
    return dict(task=task, seed=seed, fold=fold, method=arm, **stats,
                near_n=int(boundary.sum()), near_correct=int(right[boundary].sum()),
                near_nll=metrics(pred[arm][boundary], target[boundary])['nll'], **fields)


def verify(run, replay, original, soft):
    baseline, _ = previous.verify(soft, replay, original)
    prior = {(r['task'], r['seed'], r['fold']): r for r in baseline}
    meta = previous.read(run/'complete.json')
    require(meta['train_sha'] == s.sha(Path(cs.__file__)) and meta['soft_sha'] == s.sha(Path(sm.__file__))
            and meta['model_sha'] == s.sha(Path(s.__file__)) and meta['manifest_sha'] == sm.MANIFEST,
            'Training sources or inputs differ')
    require(meta['momentum'] == meta['ema'] == .99 and tuple(meta['arms']) == cs.OUTPUTS and
            np.isclose(meta['eps'], .02*np.sqrt(2)) and meta['xi'] == .001, 'Protocol changed')
    records = {r['name']:r for r in meta['records']}
    olds = {r['name']:r for r in previous.read(soft/'complete.json')['records']}
    require(len(records) == len(meta['records']) == 36 and records.keys() == olds.keys(), 'Case coverage')
    rows, audits, inputs = [], [], {}
    for c, x, y, split in s.all_inputs():
        name, t, seed, fold = (c[k] for k in ('name','task','seed','fold'))
        r, old = records[name], olds[name]
        filename = name + '.npz'
        require(s.sha(run/filename) == r['output'] and r['trace'] == old['trace'] and
                r['seed'] == old['seed'] and r['init_sha256'] == old['init_sha256']
                and r['sha'] == old['sha'], 'Pair mismatch '+name)
        few, hid = s.hide_labels(split['train'], r['seed'])
        test = split['test']
        target = y[test]
        nb = previous.near(t, x[test])
        require(len(few) == 70 and nb.sum() == 16 and len(hid) in (635,636), name)
        if seed == fold == 0:
            inputs[t] = x, y, few, hid
        baseline_pred = np.load(replay/(name+'.npy'), allow_pickle=False)
        with np.load(run/filename, allow_pickle=False) as d, np.load(soft/filename, allow_pickle=False) as b:
            pred = dict(zip(ARMS, (*baseline_pred, b['logits'], *d['logits']), strict=True))
            probs, weights, losses = d['probs'], d['weights'], d['losses']
            require(np.isfinite(losses).all() and losses.shape == (1200, 5) and
                    losses[0,0] == losses[0,1] and np.allclose(probs.sum(2), 1.) and
                    np.array_equal(probs[0], b['probs'][0]), 'Bad initial state or trace '+name)
            require(weights.shape == (1200,128) and np.all((weights>=0) & (weights<=1)), name)
            err = np.max(np.abs(low_weights(probs)-weights))
            require(err < 1.e-4, f'{name}: weights {err}')
        with np.load(original/filename, allow_pickle=False) as f:
            draws = f['real_draws']
            local = previous.near(t, x[hid])[draws]
            right = probs.argmax(2) == y[hid][draws]
            # Check first losses against untrained weights without exposing any new labels to training.
            idx = few[f['real_labeled'][0]]
            init = s.classifier(r['seed']+3)
            with torch.no_grad():
                logits = init(torch.from_numpy(x[idx]))
                initial = torch.nn.functional.cross_entropy(logits, torch.from_numpy(y[idx]))
            require(abs(float(initial)-losses[0,0]) < 1.e-5, name+' loss')
        audits.append(dict(task=t,seed=seed,fold=fold,labeled=len(few),unlabeled=len(hid),
                           val=len(split['val']),test=len(test),labeled_ones=int(y[few].sum()),
                           hidden_ones=int(y[hid].sum()),total_ones=int(y.sum()),
                           labeled_near=int(previous.near(t,x[split['train']])[np.isin(split['train'],few)].sum()),
                           near_draws=int(local.sum()),weight=float(weights[local].sum(dtype='f8')),
                           right=float(weights[local & right].sum(dtype='f8')),weight_error=float(err),
                           vat_fallback=int(losses[:,4].sum()),train_seconds=r['seconds'],
                           seed_and_split=c['identity']['split_sha256']['train'],input_sha=r['sha'],
                           prediction_sha=r['output']))
        for arm in ARMS:
            row = count_row(t, seed, fold, target, pred, arm, nb)
            if arm in ('plain','fix','soft'):
                require(prior[t,seed,fold][arm+'_near_correct'] == row['near_correct'] and
                        prior[t,seed,fold][arm+'_correct'] == row['correct'], name+' baseline')
            rows.append(row)
    return rows, audits, inputs


def summarize(rows, audits):
    result = []
    for task in s.TASKS:
        audit = [a for a in audits if a['task'] == task]
        def total(k):
            return sum(a[k] for a in audit)
        print(task, 'labeled class 1 range', min(a['labeled_ones'] for a in audit),
              max(a['labeled_ones'] for a in audit), 'labels near',total('labeled_near')/18,
              'weight and precision',total('weight')/total('near_draws'),total('right')/total('weight'),
              'fallback',total('vat_fallback'), 'max error',max(a['weight_error'] for a in audit))
        for arm in ARMS:
            a = [r for r in rows if r['task']==task and r['method']==arm]
            def count(k):
                return sum(r[k] for r in a)
            def mean(k):
                return float(np.mean([r[k] for r in a]))
            require(len(a)==18 and count('near_n')==288 and count('n_test')==3000, arm)
            seed_delta = [sum(r['near_gains_vs_plain'] - r['near_losses_vs_plain'] for r in a if r['seed']==j)
                          for j in range(3)]
            n = count('near_correct')
            result.append(dict(task=task, method=arm, accuracy=mean('accuracy'), nll=mean('nll'),
                correct=count('correct'), near_correct=n, near_accuracy=n/288, near_nll=mean('near_nll'),
                far_accuracy=(count('correct')-n)/2712, near_gains=count('near_gains_vs_plain'),
                near_losses=count('near_losses_vs_plain'), seed0=seed_delta[0],seed1=seed_delta[1],seed2=seed_delta[2]))
            print(arm, round(100*mean('accuracy'),3), round(mean('nll'),5), count('correct'),
                  n, round(100*n/288,2), count('near_gains_vs_plain'), count('near_losses_vs_plain'),
                  seed_delta, round(100*(count('correct')-n)/2712,2))
    return result


def draw(inputs, summary, font, output):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt, font_manager
    from matplotlib.patches import Circle

    font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=font).get_name(),
                         'axes.unicode_minus': False})
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 8.2),
                             gridspec_kw={'height_ratios': [1.19, 1.]})
    fig.subplots_adjust(left=.146, right=.987, top=.861, bottom=.10, hspace=.35, wspace=.50)
    fig.text(.065, .946, '相同的两列坐标，两种不同的分类边界', color='#142f46', fontsize=18)
    fig.text(.065, .907, '上图用 seed 0、Fold 0 的训练集举例。灰点只有 X，彩色点有真实标签。虚线只用于事后解释。',
             color='#455d6b', fontsize=11)
    for i, task in enumerate(s.TASKS):
        ax = axes[0,i]
        x,y,few,hid = inputs[task]
        ax.scatter(*x[hid].T, s=8, c='#b2c0cc', alpha=.72, linewidth=0)
        for j, color in enumerate(('#146d99','#d75430')):
            ax.scatter(*x[few[y[few]==j]].T, c=color, s=28, edgecolor='white', linewidth=.55, zorder=4)
        style = dict(lw=1.3, color='#152f45', ls='--')
        if i:
            ax.axvline(0, **style)
            ax.axhline(0, **style)
        else:
            for radius in (.4698, .9302):
                ax.add_patch(Circle((0,0), radius, fill=False, **style))
        ax.set_title(('Ring' if not i else 'XOR')+f'    {len(few)} 条有标签，{len(hid)} 条无标签', fontsize=11, pad=9)
        ax.set(xlim=(-1,1),ylim=(-1,1),aspect='equal',xticks=[-1,0,1],yticks=[-1,0,1])
        for spine in ax.spines.values():
            spine.set_color('#c7d2da')
        ax.tick_params(colors='#658090', length=0, labelsize=9)
        a = axes[1,i]
        methods = [m for m in ARMS if m!='ema']
        vals = [next(r['near_correct'] for r in summary if r['task']==task and r['method']==m)
                for m in methods]
        y0 = np.arange(len(vals))
        a.set_xlim(0, 288)
        a.barh(y0, vals, color=['#506a80']*3+['#008379']*3, height=.62)
        a.axvline(vals[0], color='#a53d21', lw=1.2, ls='--')
        a.set(yticks=y0,yticklabels=[NAMES[ARMS.index(m)].replace(' 学生','') for m in methods],
              xticks=[])
        a.set_title(('Ring' if not i else 'XOR')+'  边界测试答对数 / 288', fontsize=12, loc='left')
        for idx,v in enumerate(vals):
            a.text(v+4,idx,str(v) if idx==0 else f'{v}  ({v-vals[0]:+d})',
                   va='center', color='#142f46', fontsize=10)
        a.invert_yaxis()
        a.tick_params(length=0, labelsize=10)
        a.spines[:].set_visible(False)
    fig.text(.065,.04,'下图汇总各自 18 个 Fold。每份测试集取距离边界最近的 16 个点，括号内为比普通监督多答对的个数。',
             fontsize=10, color='#455d6b')
    with output.open('xb') as stream:
        fig.savefig(stream, format='png', dpi=124)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    for arg in ('run','replay','original','soft'):
        parser.add_argument('--'+arg,type=Path,required=True)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--font',type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows, audits, inputs = verify(args.run,args.replay,args.original,args.soft)
    summary = summarize(rows,audits)
    if args.output:
        if args.font:
            draw(inputs, summary, args.font, args.output/'consistency.png')
        for key, data in [('comparison',summary),('folds',rows),('inputs',audits)]:
            with (args.output/('consistency-'+key+'.csv')).open('x',encoding='utf-8',newline='') as out:
                writer = csv.DictWriter(out, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)


if __name__ == '__main__':
    main()
