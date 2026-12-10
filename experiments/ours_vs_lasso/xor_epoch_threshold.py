"""Apply a fixed post-ADMM threshold every epoch, on the effective-gate scale."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import platform
from unittest.mock import patch

import numpy as np
import torch

from experiments.ours_vs_lasso import xor_gate_budget as base
from experiments.ours_vs_lasso.validate_current_dropout import DOC, ROOT, sha


EPSILON = 0.05
ARMS = ('hard', 'soft')
REPORT = DOC / 'xor-epoch-threshold'
LOCAL = ROOT / '.tmp/xor-epoch-threshold-005-v1'
REFERENCES = [DOC / name / 'results.json' for name in ('xor-budget', 'xor-budget-first36')]


@torch.no_grad()
def threshold_gate(model, optimizer, z, dual, active, epsilon, *, arm):
    if epsilon <= 0 or arm not in ARMS:
        raise ValueError('Expected a positive threshold and a hard or soft arm')
    scores = model.effective_gate().abs()
    assert torch.isfinite(scores).all()
    removed = active & (scores <= epsilon)
    active[removed] = False
    if arm == 'soft':
        a = scores[active]
        model.gate[active] *= (a - epsilon) / a
    for p in (model.gate, model.linear.weight, model.square_weight):
        p[..., removed] = 0
        for key in ('exp_avg', 'exp_avg_sq'):
            optimizer.state[p][key][..., removed] = 0
    z[removed] = 0
    dual[removed] = 0
    return scores


def compact(state, arm):
    """Verify every snapshot, retaining gate trajectories and final weights."""
    before, after, masks = [], [], []
    prev = torch.ones(512, dtype=torch.bool)
    final_model = state['stages'][base.CONFIG.epochs]['model']
    for epoch in range(1, base.CONFIG.epochs + 1):
        s = state['stages'].pop(epoch)
        a, keep, w = s['before'], s['active'], s['model']
        assert torch.equal(prev & (a > EPSILON), keep) and not a[~prev].count_nonzero()
        for key in ('gate', 'linear.weight', 'square_weight'):
            assert not w[key][..., ~keep].count_nonzero()
        effective = (w['gate'] * torch.cat((w['linear.weight'], w['square_weight'])).norm(dim=0)).abs()
        expected = torch.where(keep, a, 0.) if arm == 'hard' else (a - EPSILON).clamp_min(0)
        if arm == 'hard':
            assert torch.equal(effective, expected)
        else:
            torch.testing.assert_close(effective, expected, rtol=2e-6, atol=1e-9)
        assert torch.equal(effective > 0, keep)
        before.append(a)
        after.append(effective)
        masks.append(keep)
        prev = keep
    del state['stages']
    return dict(**state, model=final_model, before=torch.stack(before), after=torch.stack(after),
                active=torch.stack(masks))


def worker(job):
    row, arm, manifest_hash = job
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    identity = dict(manifest=manifest_hash, case=row['case_sha256'], control=row['checkpoint_sha256'], arm=arm)
    path = LOCAL / f"{arm}-fold-{row['fold']}.pt"
    if path.exists():
        assert torch.load(path, weights_only=True, map_location='cpu')['identity'] == identity
        return
    raw, labels, _ = base.read_case(row)
    control = base.read_control(row)
    schedule = dict.fromkeys(range(1, base.CONFIG.epochs + 1), EPSILON)
    # Each worker invokes only one fit at a time. The frozen trainer supplies
    # the original dropout, optimizer and certified ADMM update for both arms.
    with patch.multiple(base, CUTS=schedule, prune=partial(threshold_gate, arm=arm)):
        state = base.fit_budget(raw, labels, control)
    state = compact(state, arm)
    temp = path.with_suffix('.partial')
    torch.save(dict(identity=identity, state=state), temp)
    temp.replace(path)
    print(f"Saved fold {row['fold']} {arm}", flush=True)


def run():
    rows = base.controls()
    refs = [json.loads(p.read_bytes()) for p in REFERENCES]
    old = refs[0]['manifest']
    assert (platform.python_version(), np.__version__, str(torch.__version__)) == tuple(
        old[k] for k in ('python', 'numpy', 'torch'))
    assert all(sha(ROOT / k) == v for k, v in old['sources'].items())
    for row in rows:
        base.read_case(row)
        base.read_control(row)
        for ref, dirname in zip(refs, ('xor-gate-budget-512-v1', 'xor-gate-budget-512-first36-v1')):
            f, = [entry for entry in ref['folds'] if entry['fold'] == row['fold']]
            assert f['case_sha256'] == row['case_sha256'] and f['control_checkpoint_sha256'] == row['checkpoint_sha256']
            assert sha(ROOT / '.tmp' / dirname / f"fold-{row['fold']}.pt") == f['budget_checkpoint_sha256']
    paths = [Path(__file__), REPORT / 'PROTOCOL.md', *REFERENCES,
             Path(__file__).with_name('report_xor_gate_budget.py'), Path(__file__).with_name('diagnose_xor_checkpoints.py')]
    sources = {**old['sources'], **{p.relative_to(ROOT).as_posix(): sha(p) for p in paths}}
    manifest = {k: v for k, v in old.items() if k not in ('cuts', 'sources')}
    manifest.update(epsilon=EPSILON, arms=list(ARMS), epochs=list(range(1, base.CONFIG.epochs + 1)), sources=sources)
    LOCAL.mkdir(exist_ok=True, parents=True)
    path = LOCAL / 'manifest.json'
    if path.exists():
        assert json.loads(path.read_bytes()) == manifest
    else:
        path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    manifest_hash = sha(path)
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(worker, [(r, a, manifest_hash) for r in rows for a in ARMS]))
    assert all(sha(ROOT / k) == v for k, v in sources.items())


if __name__ == '__main__':
    run()
