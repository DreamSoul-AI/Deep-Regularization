"""Small implementation regressions; these are not XOR benchmark fits."""
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn

from src.effective_gate import EffectiveGateConfig, EffectiveGateMLP
from src.feature_selection import RankingConfig
from experiments.ours_vs_lasso import effective_gate_warmup as base
from experiments.ours_vs_lasso.effective_gate_legacy_recipe import LegacyRecipe, LegacyRecipeMLP, fit


@pytest.mark.parametrize('warmup', [0, 2])
def test_neutral_recipe_exactly_preserves_loop_and_rng(warmup):
    torch.set_num_threads(1)
    x = np.random.default_rng(981).normal(size=(24, 6))
    y = np.tile([0., 1.], 12)
    config = replace(EffectiveGateConfig(), epochs=4, batch_size=8, hidden_size=4)
    reference, _ = base.fit(x, y, warmup_epochs=warmup, config=config, seed=11)
    neutral = LegacyRecipe(activation='relu', feature_dropout=0., dropout=0., weight_decay=0.)
    result, _ = fit(x, y, recipe=neutral, warmup_epochs=warmup, config=config, seed=11)
    for key in ('model', 'initial'):
        for name, value in reference[key].items():
            assert torch.equal(value, result[key][name])
    for key in ('scores', 'z', 'dual', 'torch_rng'):
        assert torch.equal(reference[key], result[key])
    assert result['trace'] == reference['trace'] and result['transition'] == reference['transition']
    assert base.EffectiveGateMLP is EffectiveGateMLP


def test_recipe_constants_and_adam_cover_gate_and_square():
    torch.set_num_threads(1)
    recipe, legacy = LegacyRecipe(), RankingConfig()
    for name in ('feature_dropout', 'dropout', 'weight_decay'):
        assert getattr(recipe, name) == getattr(legacy, name)
    x = np.random.default_rng(8).normal(size=(12, 6))
    config = replace(EffectiveGateConfig(), epochs=3, batch_size=6, hidden_size=4)
    original_adam = torch.optim.Adam
    result, stages = fit(x, np.tile([0., 1.], 6), warmup_epochs=2, config=config, save_epochs=(2,))
    assert torch.optim.Adam is original_adam and base.EffectiveGateMLP is EffectiveGateMLP
    model = LegacyRecipeMLP(6, np.ones(6), 4)
    parameters = list(model.named_parameters())
    group = result['optimizer']['param_groups'][0]
    assert len(parameters) == len(group['params']) == len(result['optimizer']['state'])
    assert group['weight_decay'] == .001
    assert {'gate', 'square_weight'} <= {n for n, p in parameters}
    assert {int(s['step']) for s in result['optimizer']['state'].values()} == {6}
    assert stages[2]['z'] is None and stages[2]['dual'] is None
    assert result['transition']['optimizer_steps'] == [4]


def test_dropout_is_checkpointed_and_does_not_change_sampler_rng():
    torch.manual_seed(4)
    model = LegacyRecipeMLP(6, torch.ones(6), 4)
    x = torch.randn(8, 6)
    saved = {k: v.clone() for k, v in model.state_dict().items()}
    global_rng = torch.get_rng_state().clone()
    out = model(x)
    assert torch.equal(global_rng, torch.get_rng_state())
    assert not torch.equal(saved['dropout_rng'], model.dropout_rng)
    model.load_state_dict(saved)
    assert torch.equal(out, model(x))
    model.eval()
    private = model.dropout_rng.clone()
    expected = model.layers(model.linear(x * model.gate) + nn.functional.linear(
        (x.square() - model.square_mean) * model.gate, model.square_weight))
    assert torch.equal(model(x), expected)
    assert torch.equal(private, model.dropout_rng)
    assert isinstance(model.layers[0], nn.Mish) and isinstance(model.layers[2], nn.Mish)


def test_feature_dropout_masks_both_parent_channels():
    torch.manual_seed(4)
    recipe = LegacyRecipe(dropout=0.)
    model = LegacyRecipeMLP(6, torch.ones(6), 4, recipe=recipe)
    with torch.no_grad():
        model.square_weight.fill_(.3)
    x = torch.randn(8, 6)
    generator = torch.Generator().set_state(model.dropout_rng)
    dropped = torch.rand(6, generator=generator) <= recipe.feature_dropout
    assert dropped.any() and (~dropped).any()
    saved = {k: v.clone() for k, v in model.state_dict().items()}
    out = model(x)
    changed = x.clone()
    changed[:, dropped] += 100.
    model.load_state_dict(saved)
    assert torch.equal(out, model(changed))
    g = model.gate * torch.cat([model.linear.weight, model.square_weight]).norm(dim=0)
    assert torch.equal(model.effective_gate(), g)


def test_constructor_bindings_are_restored_on_failure():
    original_adam = torch.optim.Adam
    with pytest.raises(ValueError, match='Require'):
        fit(np.ones((4, 6)), np.zeros(4), warmup_epochs=4, config=replace(EffectiveGateConfig(), epochs=4))
    assert torch.optim.Adam is original_adam and base.EffectiveGateMLP is EffectiveGateMLP
