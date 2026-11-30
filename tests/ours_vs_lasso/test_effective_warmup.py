"""Phase-boundary and retained-update regressions, not benchmark experiments."""
from dataclasses import replace

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.effective_gate import EffectiveGateConfig, EffectiveGateMLP, fit_effective_gate
from experiments.ours_vs_lasso.effective_gate_warmup import fit, prepare_cases


def inputs():
    rng = np.random.default_rng(981)
    return rng.normal(size=(24, 6)), np.tile([0., 1.], 12)


def test_no_warmup_retains_original_updates():
    torch.set_num_threads(1)
    x, y = inputs()
    config = replace(EffectiveGateConfig(), epochs=4, batch_size=8, hidden_size=4)
    _, original = fit_effective_gate(x, y, seed=11, config=config)
    current, stages = fit(x, y, warmup_epochs=0, seed=11, config=config, save_epochs=(2,))
    for key, value in original['model'].items():
        torch.testing.assert_close(value, current['model'][key], rtol=0, atol=0)
    for key in ('z', 'dual'):
        torch.testing.assert_close(original[key], current[key], rtol=0, atol=0)
    for old, new in zip(original['trace'], current['trace']):
        for key in old:
            assert old[key] == new[key]
    assert len(stages[2]['trace']) == 2


def test_warmup_is_exact_bce_and_adam_continues():
    torch.set_num_threads(1)
    raw, target = inputs()
    config = replace(EffectiveGateConfig(), epochs=4, batch_size=8, hidden_size=4)
    # Independent BCE-only reference: no ADMM state, penalty, or prox available.
    torch.manual_seed(11)
    x = torch.tensor((raw - raw.mean(0)) / (raw.std(0) + 1e-8), dtype=torch.float32)
    y = torch.tensor(target, dtype=torch.float32)
    model = EffectiveGateMLP(6, x.square().mean(0), 4)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=0.)
    loader = DataLoader(TensorDataset(x, y), batch_size=8, shuffle=True, num_workers=0)
    for _ in range(2):
        for xx, yy in loader:
            optimizer.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(model(xx).flatten(), yy).backward()
            optimizer.step()
    state, stages = fit(raw, target, warmup_epochs=2, config=config, seed=11, save_epochs=(2,))
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, stages[2]['model'][key], rtol=0, atol=0)
    assert stages[2]['z'] is None and stages[2]['dual'] is None
    assert [r['phase'] for r in state['trace']] == ['bce_only', 'bce_only', 'admm', 'admm']
    assert all('prox' not in r for r in state['trace'][:2])
    assert state['transition'] == dict(epoch=2, initial_primal=0., initial_dual=0., optimizer_steps=[6])
    assert {int(s['step']) for s in state['optimizer']['state'].values()} == {12}


def test_regenerated_cases_are_reproducible_and_disclose_identity(tmp_path):
    cases = prepare_cases(tmp_path / 'cases')
    again = prepare_cases(tmp_path / 'again')
    assert cases == again
    assert len(cases) == 6
    assert {r['train_rows'] for r in cases} == {833, 834}
    assert all(r['historical_bytes_equal'] == (r['sha256'] == r['historical_sha256']) for r in cases)
    assert len({r['arrays_sha256'] for r in cases}) == 6
