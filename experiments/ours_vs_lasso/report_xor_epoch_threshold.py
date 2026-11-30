"""Read back the 12 fitted models and export epoch-by-fold trajectories."""
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from experiments.ours_vs_lasso import report_xor_gate_budget as evaluation
from experiments.ours_vs_lasso import xor_gate_budget as base
from experiments.ours_vs_lasso.diagnose_xor_checkpoints import independent_inputs
from experiments.ours_vs_lasso.effective_gate_legacy_recipe import LegacyRecipeMLP
from experiments.ours_vs_lasso.xor_epoch_threshold import ARMS, EPSILON, LOCAL, REFERENCES, REPORT
from experiments.ours_vs_lasso.validate_current_dropout import ROOT, sha


def check_independent_predictions(state, probe, truth, expected):
    """Independent NumPy forward, enumerating absolute signs in fixed order."""
    w = {k: t.numpy() for k, t in state['model'].items()}
    predicted = []
    for a, b in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        x = probe.copy()
        x[:, truth] = np.abs(x[:, truth]) * (a, b)
        x = ((x - state['mean'].numpy()) / state['std'].numpy()).astype(np.float32)
        linear = (x * w['gate']) @ w['linear.weight'].T + w['linear.bias']
        square = ((x*x - w['square_mean']) * w['gate']) @ w['square_weight'].T
        hidden = np.maximum(linear + square, 0) @ w['layers.1.weight'].T + w['layers.1.bias']
        predicted.append((np.maximum(hidden, 0) @ w['layers.3.weight'].T + w['layers.3.bias']).ravel() >= 0)
    p = np.array(predicted)
    correct = p == np.array([False, True, True, False])[:, None]
    edges = ((0, 1), (0, 2), (1, 3), (2, 3))
    assert correct.mean() == expected['four_signs_correct']
    assert np.mean([p[a] != p[b] for a, b in edges]) == expected['switch_rate']
    assert np.mean([correct[a] & correct[b] for a, b in edges]) == expected['both_ends_correct']


def score_arm(row, arm, model, truth, raw, labels, probe, control):
    path = LOCAL / f"{arm}-fold-{row['fold']}.pt"
    saved = torch.load(path, map_location='cpu', weights_only=True)
    assert saved['identity'] == dict(manifest=sha(LOCAL / 'manifest.json'), case=row['case_sha256'],
                                     control=row['checkpoint_sha256'], arm=arm)
    state = saved['state']
    before, after, masks = [state[k].numpy() for k in ('before', 'after', 'active')]
    assert before.shape == after.shape == masks.shape == (240, 512)
    assert np.array_equal(masks, np.logical_and.accumulate(before > EPSILON, axis=0))
    assert not before[1:][~masks[:-1]].any() and np.array_equal(after > 0, masks)
    expected = np.where(masks, before, 0) if arm == 'hard' else np.maximum(before - EPSILON, 0)
    np.testing.assert_allclose(after, expected, rtol=2e-6, atol=1e-9)
    metrics = evaluation.evaluate(model, state['model'], state, raw, labels, probe, truth)
    w = state['model']
    v = np.abs(w['gate'].numpy()) * np.linalg.norm(
        np.vstack((w['linear.weight'].numpy(), w['square_weight'].numpy())), axis=0)
    selected = [int(i) for i in np.argsort(-v, kind='stable')[:2] if v[i] > 0]
    assert selected == metrics['ranking']['selected']
    check_independent_predictions(state, probe.numpy(), truth, metrics['independent'])
    exits = []
    for col in truth:
        locked = np.flatnonzero(~masks[:, col])
        exits.append(int(locked[0] + 1) if locked.size else None)
    counts = masks.sum(axis=1).tolist()
    if arm == 'hard' and counts[-1] == 512:
        assert all(torch.equal(tensor, control['model'][key]) for key, tensor in state['model'].items())
    incoming = np.vstack((np.ones((1, 512), dtype=bool), masks[:-1]))
    first_removal = next((i for i, n in enumerate(counts, 1) if n < 512), None)
    all_removed = next((i for i, n in enumerate(counts, 1) if n == 0), None)
    return (dict(fold=row['fold'], arm=arm, true_columns_shuffled=truth, exit_epochs=exits, final_active=counts[-1],
                 first_removal_epoch=first_removal, all_removed_epoch=all_removed,
                 minimum_amplitude_before_threshold=float(before[incoming].min()),
                 case_sha256=row['case_sha256'], checkpoint_sha256=sha(path), **metrics), counts, before[0].copy())


def write_trajectories(counts):
    path = REPORT / 'active-by-epoch.csv'
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['epoch', *[f'{arm}_fold{fold}' for arm in ARMS for fold in range(6)]])
        for idx in range(240):
            writer.writerow([idx + 1, *[counts[arm, fold][idx] for arm in ARMS for fold in range(6)]])
    return path


def plot_trajectories(counts):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.45), sharey=True, layout='constrained')
    for ax, horizon in zip(axes, (12, 240)):
        x = np.arange(horizon + 1)
        for arm, color in zip(ARMS, ('#28658e', '#bd531e')):
            values = np.array([[512, *counts[arm, f][:horizon]] for f in range(6)])
            ax.fill_between(x, values.min(0), values.max(0), step='post', color=color, alpha=.18)
            ax.step(x, values.mean(0), where='post', color=color, linewidth=2, label=arm.capitalize())
        ax.set(xlim=(0, horizon), ylim=(-14, 528), xlabel='Completed epochs',
               title='First 12 epochs' if horizon == 12 else 'Full training run')
        ax.grid(axis='y', color='#dddddd', linewidth=.6)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Active original features')
    axes[1].legend(loc='center right', frameon=False)
    fig.savefig(REPORT / 'active-features.png', dpi=160)
    plt.close(fig)


def run():
    torch.set_num_threads(1)
    manifest = json.loads((LOCAL / 'manifest.json').read_bytes())
    assert manifest['epsilon'] == EPSILON and all(sha(ROOT / p) == h for p, h in manifest['sources'].items())
    prior = [json.loads(p.read_bytes()) for p in REFERENCES]
    counts, rows = {}, []
    for row in base.controls():
        f = row['fold']
        raw, y, perm = base.read_case(row)
        truth = np.argsort(perm)[:2].tolist()
        raw, labels = torch.from_numpy(raw.copy()), torch.from_numpy(y).bool()
        assert torch.equal(raw[:, truth].prod(1) < 0, labels)
        probe = torch.from_numpy(independent_inputs(512)[:, perm].copy())
        control = base.read_control(row)
        model = LegacyRecipeMLP(512, control['model']['square_mean'], base.CONFIG.hidden_size, recipe=base.DROPOUT)
        old_folds = [next(v for v in ref['folds'] if v['fold'] == f) for ref in prior]
        baseline = evaluation.evaluate(model, control['model'], control, raw, labels, probe, truth)
        assert all(baseline == v['control'] for v in old_folds)
        first = []
        for arm in ARMS:
            result, counts[arm, f], scores = score_arm(row, arm, model, truth, raw, labels, probe, control)
            first.append(scores)
            rows.append(result)
        assert np.array_equal(first[0], first[1])
    table = write_trajectories(counts)
    summary = {}
    for arm in ARMS:
        group = [r for r in rows if r['arm'] == arm]
        summary[arm] = dict(final_active_mean=mean(r['final_active'] for r in group),
                            true_survivors=sum(sum(e is None for e in r['exit_epochs']) for r in group),
                            **evaluation.averages(group))
    record = dict(manifest=manifest, analysis_sha256=sha(Path(__file__)), epoch_counts_sha256=sha(table),
                  summary=summary, folds=rows, controls=dict(full=prior[0]['reused_control'],
                  first24=prior[0]['summary'][-1], first36=prior[1]['summary'][-1]))
    temp = REPORT / 'results.partial'
    temp.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    temp.replace(REPORT / 'results.json')
    plot_trajectories(counts)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    run()
