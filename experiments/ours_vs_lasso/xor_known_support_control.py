"""Fix the 510 nuisance inputs to zero; reuse the paired full-input XOR models."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import platform
from statistics import mean

import numpy as np
import torch

from experiments.ours_vs_lasso.current_method import CONFIG, DROPOUT, fit_current
from experiments.ours_vs_lasso.diagnose_xor_checkpoints import independent_inputs, sign_response
from experiments.ours_vs_lasso.effective_gate_legacy_recipe import LegacyRecipeMLP
from experiments.ours_vs_lasso.validate_current_dropout import DOC, ROOT, digest, sha


def fit_fold(row, source_hashes):
    fold = row['fold']
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    full_path = ROOT / row['checkpoint']
    assert sha(full_path) == row['checkpoint_sha256']
    full = torch.load(full_path, weights_only=True, map_location='cpu')['final']
    with np.load(ROOT / '.tmp/current-dropout-transfer-v1' / f'512-xor-{fold}.npz') as data:
        assert digest(dict(data)) == row['case_sha256']
        perm = data['permutation']
        truth = np.flatnonzero(perm < 2).tolist()
        raw = data['x'][data['train']][:, perm]
        labels = data['y'][data['train']]
    assert row['metrics']['support']['truth'] == truth
    assert np.array_equal(raw[:, truth].prod(1) < 0, labels)
    masked = np.zeros_like(raw)
    masked[:, truth] = raw[:, truth]
    path = ROOT / '.tmp/xor512-known-support-v1' / f'fold-{fold}.pt'
    identity = dict(case=row['case_sha256'], full=row['checkpoint_sha256'], sources=source_hashes)
    if not path.exists():
        state = fit_current(masked, labels)
        temp = path.with_suffix('.partial')
        torch.save(dict(identity=identity, state=state), temp)
        temp.replace(path)
    saved = torch.load(path, weights_only=True, map_location='cpu')
    assert saved['identity'] == identity
    state = saved['state']
    assert state['config'] == full['config'] == asdict(CONFIG)
    assert state['recipe'] == full['recipe'] == asdict(DROPOUT)
    assert state['seed'] == full['seed'] == state['warmup_epochs'] == full['warmup_epochs'] == 0
    assert state['completed_epochs'] == full['completed_epochs'] == len(state['trace']) == 240
    assert all(t['phase'] == 'admm' and t['prox']['certified'] for t in state['trace'])
    assert torch.equal(state['torch_rng'], full['torch_rng'])
    assert torch.equal(state['model']['dropout_rng'], full['model']['dropout_rng'])
    model = LegacyRecipeMLP(512, state['model']['square_mean'], CONFIG.hidden_size, recipe=DROPOUT)
    for name, _ in model.named_parameters():
        assert torch.equal(state['initial'][name], full['initial'][name])
    for key in ('mean', 'std'):
        assert torch.equal(state[key][truth], full[key][truth])
    assert torch.equal(state['model']['square_mean'][truth], full['model']['square_mean'][truth])
    noise = np.flatnonzero(perm >= 2).tolist()
    assert state['model']['square_mean'][noise].count_nonzero().item() == 0
    model.load_state_dict(state['model'])
    model.eval()
    with torch.inference_mode():
        def logits(batch):
            return model(((batch - state['mean']) / state['std']).float()).flatten()

        probe = torch.from_numpy(independent_inputs(512)[:, perm].copy())
        probe[:, noise] = 0.
        measured = sign_response(logits, probe, probe[:, truth].prod(1) < 0, truth)
        train_correct = ((logits(torch.from_numpy(masked)) >= 0) == torch.from_numpy(labels).bool()).double().mean().item()
    print(f'fold {fold}: independent four signs {measured["four_signs_correct"]:.2%}', flush=True)
    return dict(fold=fold, case_sha256=row['case_sha256'], reused_full_sha256=row['checkpoint_sha256'],
                known_support_checkpoint_sha256=sha(path), train_correct=train_correct, independent=measured)


if __name__ == '__main__':
    import itertools
    from pathlib import Path

    source_paths = [Path(__file__), *(Path(__file__).with_name(name + '.py') for name in
                    ('current_method', 'effective_gate_legacy_recipe', 'effective_gate_warmup', 'diagnose_xor_checkpoints',
                     'validate_current_dropout')), ROOT / 'src/effective_gate.py']
    sources = {p.relative_to(ROOT).as_posix(): sha(p) for p in source_paths}
    manifest = json.loads((DOC / 'manifest.json').read_bytes())
    assert (platform.python_version(), np.__version__, torch.__version__) == tuple(manifest[k] for k in ('python', 'numpy', 'torch'))
    assert all(sources[k] == manifest['sources'][k] for k in sources.keys() & manifest['sources'].keys())
    rows = [json.loads(s) for s in (DOC / 'results.jsonl').read_text().splitlines()]
    controls = [r for r in rows if (r['dimension'], r['arm'], r['task']) == (512, 'on', 'xor')]
    assert sorted(r['fold'] for r in controls) == list(range(6))
    (ROOT / '.tmp/xor512-known-support-v1').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        folds = list(pool.map(fit_fold, controls, itertools.repeat(sources)))
    assert all(sha(ROOT / p) == h for p, h in sources.items())
    result = dict(sources=sources, python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                  folds=folds, independent_four_signs_correct=mean(r['independent']['four_signs_correct'] for r in folds))
    (DOC / 'xor-known-support.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
