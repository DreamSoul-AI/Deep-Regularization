"""Audit saved pruning paths and measure paired prediction changes after training."""
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from experiments.ours_vs_lasso.current_method import CONFIG, DROPOUT
from experiments.ours_vs_lasso.diagnose_xor_checkpoints import fraction, independent_inputs
from experiments.ours_vs_lasso.effective_gate_legacy_recipe import LegacyRecipeMLP
from experiments.ours_vs_lasso.validate_current_dropout import DOC, ROOT, rank, sha
from experiments.ours_vs_lasso.xor_gate_budget import CUTS, LOCAL, REPORT, controls, read_case, read_control


def flip_metrics(predict, raw, labels, truth):
    predictions = []
    for columns in ([], truth[:1], truth[1:], truth):
        changed = raw.clone()
        changed[:, columns] *= -1
        predictions.append(predict(changed))
    base, first, second, _ = predictions
    p = torch.stack(predictions)
    correct = p == torch.stack((labels, ~labels, ~labels, labels))
    # The four undirected edges of the square each flip exactly one true column.
    edges = ((0, 1), (0, 2), (1, 3), (2, 3))
    switches = torch.stack([p[a] != p[b] for a, b in edges])
    valid = torch.stack([correct[a] & correct[b] for a, b in edges])
    return dict(original_correct=fraction(base == labels),
                flip_one_correct=fraction(torch.stack((first, second)) != labels),
                single_switch_from_original=fraction(torch.stack((first, second)) != base),
                anchor_both_ends_correct=fraction(correct[0] & correct[1:3]),
                four_signs_correct=fraction(correct), switch_rate=fraction(switches),
                both_ends_correct=fraction(valid), all_four_correct=fraction(correct.all(dim=0)))


@torch.inference_mode()
def evaluate(model, weights, state, raw, y, probe, truth):
    model.load_state_dict(weights)
    model.eval()

    def predict(batch):
        return model(((batch - state['mean']) / state['std']).float()).flatten() >= 0

    return dict(ranking=rank(model.effective_gate().abs(), truth),
                train=flip_metrics(predict, raw, y, truth),
                independent=flip_metrics(predict, probe, probe[:, truth].prod(1) < 0, truth))


def audit_fold(row, historical, manifest_hash):
    path = LOCAL / f"fold-{row['fold']}.pt"
    saved = torch.load(path, weights_only=True, map_location='cpu')
    assert saved['identity'] == dict(manifest=manifest_hash, case=row['case_sha256'], control=row['checkpoint_sha256'])
    state, control = saved['state'], read_control(row)
    raw, labels, perm = read_case(row)
    raw, y = torch.from_numpy(raw.copy()), torch.from_numpy(labels).bool()
    truth = np.argsort(perm)[:2].tolist()  # Original feature 0, then original feature 1.
    assert torch.equal(y, raw[:, truth].prod(1) < 0)
    assert torch.equal(control['mean'], state['mean']) and torch.equal(control['std'], state['std'])
    probe = torch.from_numpy(independent_inputs(512)[:, perm].copy())
    model = LegacyRecipeMLP(512, control['model']['square_mean'], CONFIG.hidden_size, recipe=DROPOUT)
    baseline = evaluate(model, control['model'], control, raw, y, probe, truth)
    prior = historical['stages']['240']
    assert baseline['ranking']['hits'] == row['metrics']['support']['hits'] == prior['hits']
    assert baseline['train']['flip_one_correct'] == prior['flip_one_correct']
    assert baseline['independent']['four_signs_correct'] == prior['independent']['four_signs_correct']
    assert len(state['trace']) == 240 and sorted(state['stages']) == [*CUTS, 240]
    previous = np.ones(512, dtype=bool)
    stages = []
    exits = [None, None]
    for epoch, snapshot in state['stages'].items():
        before = snapshot['before'].numpy()
        active = snapshot['active'].numpy()
        ids = np.flatnonzero(previous)
        order = ids[np.argsort(-before[ids], kind='stable')]
        budget = CUTS.get(epoch, 2)
        assert np.isfinite(before).all() and not before[~previous].any()
        assert np.array_equal(np.sort(order[:budget]), np.flatnonzero(active))
        tie = budget < len(order) and before[order[budget-1]] == before[order[budget]]
        ranks = [int(np.flatnonzero(order == j)[0]) + 1 if previous[j] else None for j in truth]
        for i, j in enumerate(truth):
            if previous[j] and not active[j]:
                exits[i] = epoch
        weights = snapshot['model']
        for key in ('gate', 'linear.weight', 'square_weight'):
            assert not torch.count_nonzero(weights[key][..., ~active])
        metrics = evaluate(model, weights, state, raw, y, probe, truth)
        assert set(metrics['ranking']['selected']).issubset(np.flatnonzero(active))
        stages.append(dict(epoch=epoch, budget=budget, true_ranks_before=ranks, cut_tie=bool(tie),
                           surviving_true=active[truth].tolist(), retained_original=sorted(perm[active].tolist()),
                           **metrics))
        previous = active
    return dict(fold=row['fold'], shuffled_true_columns=truth, exit_epochs=exits, stages=stages, control=baseline,
                budget_checkpoint_sha256=sha(path), case_sha256=row['case_sha256'],
                control_checkpoint_sha256=row['checkpoint_sha256'])


def averages(group):
    return dict(recall=mean(g['ranking']['recall'] for g in group),
                **{split: {k: mean(g[split][k] for g in group) for k in group[0][split]}
                   for split in ('train', 'independent')})


def summarize():
    torch.set_num_threads(1)
    manifest_path = LOCAL / 'manifest.json'
    manifest = json.loads(manifest_path.read_bytes())
    assert all(sha(ROOT / k) == h for k, h in manifest['sources'].items())
    previous = json.loads((DOC / 'xor-diagnosis.json').read_bytes())
    old = {r['fold']: r for r in previous['folds'] if (r['dimension'], r['arm']) == (512, 'on')}
    folds = [audit_fold(r, old[r['fold']], sha(manifest_path)) for r in controls()]
    summary = []
    for i, stage in enumerate(folds[0]['stages']):
        group = [f['stages'][i] for f in folds]
        summary.append(dict(epoch=stage['epoch'], budget=stage['budget'],
                            true_columns=sum(sum(g['surviving_true']) for g in group),
                            folds_with_both=sum(all(g['surviving_true']) for g in group), **averages(group)))
    return dict(manifest=manifest, analysis_sha256=sha(Path(__file__)), reused_control=averages([f['control'] for f in folds]),
                summary=summary, folds=folds)


if __name__ == '__main__':
    results = summarize()
    (REPORT / 'results.json').write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(results['summary'][-1], indent=2))
