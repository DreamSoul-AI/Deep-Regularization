"""Measure learned XOR sign responses in frozen effective-gate checkpoints."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from experiments.ours_vs_lasso.effective_gate_legacy_recipe import LegacyRecipe, LegacyRecipeMLP
from experiments.ours_vs_lasso.validate_current_dropout import DOC, ROOT, digest, rank, sha
from src.effective_gate import EffectiveGateMLP


def ranked_positions(scores, truth):
    order = torch.argsort(scores, descending=True, stable=True)
    positions = torch.argsort(order) + 1
    return positions[truth].tolist()


@lru_cache(maxsize=4)
def independent_inputs(dimension):
    rng = np.random.default_rng(np.random.SeedSequence([20261201, dimension]))
    return rng.uniform(-1, 1, (1024, dimension))


def fraction(mask):
    return mask.double().mean().item()


def sign_response(logits, raw, labels, truth):
    base = logits(raw)
    correct_base = (base >= 0) == labels
    flipped = []
    for subset in ([truth[0]], [truth[1]], truth):
        panel = raw.clone()
        panel[:, subset] *= -1
        flipped.append(logits(panel))
    flip_a, flip_b, flip_both = flipped
    correct_one = torch.stack([(flip_a >= 0) != labels, (flip_b >= 0) != labels])
    correct_two = (flip_both >= 0) == labels
    correct_panel = torch.stack([correct_base, *correct_one, correct_two])
    # Mean logit on opposite-sign inputs minus mean logit on same-sign inputs.
    contrast = ((base.double() + flip_both) - (flip_a.double() + flip_b)) * (labels.double() - 0.5)
    return dict(original_correct=fraction(correct_base), flip_one_correct=fraction(correct_one),
                four_signs_correct=fraction(correct_panel), all_four_correct=fraction(correct_panel.all(dim=0)),
                positive_xor_contrast=fraction(contrast > 0), mean_xor_logit_contrast=contrast.mean().item())


def measure(state, raw, labels, probe, truth, *, initial=False):
    weights = state['initial'] if initial else state['model']
    args = (raw.shape[1], weights['square_mean'], state['config']['hidden_size'])
    model = (LegacyRecipeMLP(*args, recipe=LegacyRecipe(**state['recipe']))
             if 'dropout_rng' in weights else EffectiveGateMLP(*args))
    model.load_state_dict(weights)
    model.eval()
    scores = model.effective_gate().abs()
    if not initial:
        assert torch.equal(scores, state['scores'])

    def logits(batch):
        return model(((batch - state['mean']) / state['std']).float()).flatten()

    def keep_columns(batch, keep):
        # Omitted columns contribute their training expectation in BOTH channels.
        # Simply setting x=0 would leave a nonzero centered-square contribution.
        x = ((batch - state['mean']) / state['std']).float()
        gate = model.gate * keep
        hidden = model.linear(x * gate) + torch.nn.functional.linear(
            (x.square() - model.square_mean) * gate, model.square_weight)
        return model.layers(hidden).flatten()

    signal = torch.zeros_like(model.gate, dtype=torch.bool)
    signal[truth] = True
    train_response = sign_response(logits, raw, labels, truth)
    probe_labels = probe[:, truth].prod(1) < 0
    probe_response = sign_response(logits, probe, probe_labels, truth)
    signal_response = sign_response(lambda x: keep_columns(x, signal), probe, probe_labels, truth)
    donor = torch.roll(raw, 1, dims=0)
    donor[:, truth] = raw[:, truth]
    donor_prediction = logits(donor) >= 0
    recovered = rank(scores, truth)
    z = None if initial else state['z']
    return dict(
        hits=recovered['hits'], ranks=ranked_positions(scores, truth),
        true_scores=scores[truth].tolist(), noise_max=scores[[j for j in range(len(scores)) if j not in truth]].max().item(),
        gate_ranks=ranked_positions(model.gate.abs(), truth),
        linear_only_ranks=ranked_positions(model.gate.abs() * model.linear.weight.norm(dim=0), truth),
        z_active_true=None if z is None else z[truth].ne(0).tolist(),
        z_active_total=None if z is None else z.count_nonzero().item(),
        replace_noise_correct=fraction(donor_prediction == labels),
        matches_noise_donor_label=fraction(donor_prediction == torch.roll(labels, 1)),
        train_noise_only_correct=fraction((keep_columns(raw, ~signal) >= 0) == labels),
        independent_truth_only_correct=signal_response['four_signs_correct'],
        **train_response, independent=probe_response,
    )


@torch.inference_mode()
def audit():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    records = []
    ledgers = [DOC / 'results.jsonl', DOC / 'highdim/results.jsonl']
    for ledger in ledgers:
        for line in ledger.read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            if row['task'] != 'xor':
                continue
            dim, fold, arm = row['dimension'], row['fold'], row['arm']
            ck = ROOT / row['checkpoint']
            assert sha(ck) == row['checkpoint_sha256']
            data_dir = 'current-dropout-transfer-v1' if dim <= 512 else 'current-dropout-highdim-v1'
            with np.load(ROOT / '.tmp' / data_dir / f'{dim}-xor-{fold}.npz', allow_pickle=False) as data:
                assert digest(dict(data)) == row['case_sha256']
                perm = data['permutation']
                raw = torch.from_numpy(data['x'][data['train']][:, perm].copy())
                labels = torch.from_numpy(data['y'][data['train']]).bool()
                truth = np.flatnonzero(perm < 2).tolist()
            assert not (raw[:, truth] == 0).any()
            assert torch.equal((raw[:, truth].prod(1) < 0), labels)
            assert truth == row['metrics']['support']['truth']
            probe = torch.from_numpy(independent_inputs(dim)[:, perm].copy())
            saved = torch.load(ck, map_location='cpu', weights_only=True)
            final = saved['final'] if dim == 512 else saved['state']
            assert final['completed_epochs'] == 240 and final['warmup_epochs'] == 0
            assert np.allclose(raw.numpy().mean(0), final['mean'].numpy())
            assert np.allclose(raw.numpy().std(0) + 1e-8, final['std'].numpy())
            stages = {'0': measure(final, raw, labels, probe, truth, initial=True)}
            if dim == 512:
                middle = saved['stages'][120]
                assert middle['completed_epochs'] == 120
                stages['120'] = measure(middle, raw, labels, probe, truth)
            stages['240'] = measure(final, raw, labels, probe, truth)
            assert stages['240']['hits'] == row['metrics']['support']['hits']
            trace = final['trace']
            assert len(trace) == 240
            assert all(item['phase'] == 'admm' and item['prox']['certified'] for item in trace)
            records.append(dict(dimension=dim, fold=fold, arm=arm, train_rows=len(labels),
                                truth=truth, case_sha256=row['case_sha256'],
                                min_active_z=min(t['active_z'] for t in trace),
                                checkpoint_sha256=row['checkpoint_sha256'], stages=stages))
    assert {(r['dimension'], r['fold'], r['arm']) for r in records} == {
        (d, f, a) for d in (128, 512, 1024, 2048) for f in range(6) for a in ('on', 'off')}
    assert len(records) == 48
    summary = []
    for dim in (128, 512, 1024, 2048):
        for arm in ('on', 'off'):
            rows = [r for r in records if (r['dimension'], r['arm']) == (dim, arm)]
            for stage in rows[0]['stages']:
                group = [r['stages'][stage] for r in rows]
                metrics = ('original_correct', 'flip_one_correct', 'four_signs_correct', 'all_four_correct',
                           'replace_noise_correct', 'matches_noise_donor_label',
                           'train_noise_only_correct', 'independent_truth_only_correct',
                           'positive_xor_contrast', 'mean_xor_logit_contrast')
                summary.append(dict(dimension=dim, arm=arm, epoch=int(stage),
                                    recall=sum(g['hits'] for g in group) / 12,
                                    independent_four_signs_correct=mean(g['independent']['four_signs_correct'] for g in group),
                                    **{k: mean(g[k] for g in group) for k in metrics}))
    return dict(ledgers={p.relative_to(ROOT).as_posix(): sha(p) for p in ledgers},
                independent_probe=dict(seed=20261201, backgrounds_per_dimension=1024,
                                       sign_settings=4, distribution='independent uniform [-1,1] in original column order'),
                summary=summary, folds=records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = audit()
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result['summary'], indent=2))
