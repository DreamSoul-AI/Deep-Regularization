"""Fixed, irreversible input budgets on the paired 512-dimensional XOR folds."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import repeat
import json
from pathlib import Path
import platform

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from experiments.ours_vs_lasso.current_method import CONFIG, DROPOUT
from experiments.ours_vs_lasso.effective_gate_legacy_recipe import LegacyRecipeMLP
from experiments.ours_vs_lasso.validate_current_dropout import DOC, ROOT, digest, sha
from src.effective_gate import load_retained_prox


CUTS = {24: 256, 48: 128, 72: 64, 96: 32, 120: 16, 144: 8, 168: 4, 192: 2}
LOCAL = ROOT / '.tmp/xor-gate-budget-512-v1'
REPORT = DOC / 'xor-budget'


@torch.no_grad()
def prune(model, optimizer, z, dual, active, budget):
    scores = model.effective_gate().abs()
    candidates = torch.where(active)[0]
    assert 0 < budget < len(candidates) and torch.isfinite(scores).all()
    order = candidates[torch.argsort(scores[candidates], descending=True, stable=True)]
    removed = order[budget:]
    for parameter in (model.gate, model.linear.weight, model.square_weight):
        parameter[..., removed] = 0
        for key in ('exp_avg', 'exp_avg_sq'):
            optimizer.state[parameter][key][..., removed] = 0
    z[removed] = 0
    dual[removed] = 0
    active[removed] = False
    return scores


def model_copy(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def fit_budget(raw, labels, control):
    """Train using the retained update order. The control only checks pairing."""
    torch.manual_seed(0)
    mean, std = raw.mean(0), raw.std(0) + 1e-8
    x = torch.tensor((raw - mean) / std, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.float32)
    model = LegacyRecipeMLP(x.shape[1], x.square().mean(0), CONFIG.hidden_size, recipe=DROPOUT)
    assert all(torch.equal(v, control['initial'][k]) for k, v in model.state_dict().items())
    assert torch.equal(torch.tensor(mean), control['mean']) and torch.equal(torch.tensor(std), control['std'])
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG.learning_rate, weight_decay=0.)
    loader = DataLoader(TensorDataset(x, y), batch_size=CONFIG.batch_size, shuffle=True, num_workers=0)
    prox, _ = load_retained_prox()
    z = model.effective_gate().detach().clone()
    dual = torch.zeros_like(z)
    active = torch.ones_like(z, dtype=torch.bool)
    stages, trace = {}, []
    for epoch in range(1, CONFIG.epochs + 1):
        total = 0.
        for xx, yy in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(model(xx).flatten(), yy)
            objective = loss + .5 * CONFIG.rho * (model.effective_gate() - z + dual).square().sum()
            if not torch.isfinite(objective):
                raise FloatingPointError('Non-finite budget-arm objective')
            objective.backward()
            optimizer.step()
            total += float(loss.detach()) * len(xx)
        with torch.no_grad():
            g = model.effective_gate()
            previous = z
            z, info = prox(g + dual, CONFIG.penalty / CONFIG.rho)
            dual = dual + g - z
            assert info['certified'] and torch.isfinite(dual).all()
            for v in (model.gate, model.linear.weight, model.square_weight, g, z, dual):
                assert not torch.count_nonzero(v[..., ~active])
            event = dict(task_loss=total / len(x), primal=float((g-z).norm()),
                         dual_residual=float(CONFIG.rho * (z-previous).norm()))
            if epoch <= min(CUTS):
                assert all(value == control['trace'][epoch-1][key] for key, value in event.items())
            trace.append(event)
            if epoch in CUTS or epoch == CONFIG.epochs:
                before = (prune(model, optimizer, z, dual, active, CUTS[epoch])
                          if epoch in CUTS else g.abs())
                stages[epoch] = dict(before=before.clone(), active=active.clone(), model=model_copy(model))
    assert {int(s['step']) for s in optimizer.state.values()} == {3360}
    assert torch.equal(torch.get_rng_state(), control['torch_rng'])
    assert torch.equal(model.dropout_rng, control['model']['dropout_rng'])
    return dict(mean=torch.tensor(mean), std=torch.tensor(std), stages=stages, trace=trace)


def controls():
    ledger = [json.loads(s) for s in (DOC / 'results.jsonl').read_text().splitlines()]
    rows = [r for r in ledger if (r['dimension'], r['task'], r['arm']) == (512, 'xor', 'on')]
    assert sorted(r['fold'] for r in rows) == list(range(6))
    return rows


def read_case(row):
    fold = row['fold']
    with np.load(ROOT / '.tmp/current-dropout-transfer-v1' / f'512-xor-{fold}.npz', allow_pickle=False) as data:
        assert digest(dict(data)) == row['case_sha256']
        perm = data['permutation']
        return data['x'][data['train']][:, perm], data['y'][data['train']], perm


def read_control(row):
    path = ROOT / row['checkpoint']
    assert sha(path) == row['checkpoint_sha256']
    state = torch.load(path, weights_only=True, map_location='cpu')['final']
    assert state['config'] == asdict(CONFIG) and state['recipe'] == asdict(DROPOUT)
    assert state['completed_epochs'] == 240 and state['seed'] == state['warmup_epochs'] == 0
    return state


def run_fold(row, manifest):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    raw, y, _ = read_case(row)
    control = read_control(row)
    identity = dict(manifest=manifest, case=row['case_sha256'], control=row['checkpoint_sha256'])
    path = LOCAL / f"fold-{row['fold']}.pt"
    if path.exists():
        assert torch.load(path, weights_only=True)['identity'] == identity
        return
    state = fit_budget(raw, y, control)
    tmp = path.with_suffix('.partial')
    torch.save(dict(identity=identity, state=state), tmp)
    tmp.replace(path)
    print(f"Saved XOR budget fold {row['fold']}", flush=True)


def run():
    rows = controls()
    old = json.loads((DOC / 'manifest.json').read_bytes())
    env = dict(python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__))
    assert all(old[k] == v for k, v in env.items())
    for row in rows:
        read_case(row)
        read_control(row)
    paths = [Path(__file__), REPORT / 'PROTOCOL.md', DOC / 'results.jsonl', ROOT / 'src/effective_gate.py']
    paths += [Path(__file__).with_name(k + '.py') for k in
              ('effective_gate_warmup', 'effective_gate_legacy_recipe', 'current_method', 'validate_current_dropout')]
    sources = {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}
    assert all(sources[k] == old['sources'][k] for k in sources.keys() & old['sources'].keys())
    manifest = dict(**env, cuts={str(k): v for k, v in CUTS.items()}, config=asdict(CONFIG),
                    recipe=asdict(DROPOUT), sources=sources, device='cpu', threads_per_fit=1, seed=0)
    LOCAL.mkdir(exist_ok=True, parents=True)
    path = LOCAL / 'manifest.json'
    if path.exists():
        assert json.loads(path.read_bytes()) == manifest
    else:
        path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(run_fold, rows, repeat(sha(path))))
    assert all(sha(ROOT / k) == h for k, h in sources.items())


if __name__ == '__main__':
    run()
