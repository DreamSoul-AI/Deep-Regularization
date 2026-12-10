import numpy as np
import torch

from experiments.ours_vs_lasso.current_method import CONFIG, DROPOUT, fit_current
from experiments.ours_vs_lasso.recipe_ablation import recipe
from experiments.ours_vs_lasso.validate_current_dropout import rank


def test_public_ranking_recipe():
    assert DROPOUT == recipe('010')
    x = np.random.default_rng(701).normal(size=(18, 5))
    state = fit_current(x, np.tile([0., 1.], 9))
    assert state['warmup_epochs'] == 0 and len(state['trace']) == CONFIG.epochs == 240
    assert state['scores'].shape == (5,) and torch.isfinite(state['scores']).all()
    assert state['optimizer']['param_groups'][0]['weight_decay'] == 0.
    assert not torch.equal(state['initial']['dropout_rng'], state['model']['dropout_rng'])


def test_nonzero_ranking_and_tie_bounds():
    for k in (2,4,6,7,81):
        scores = torch.ones(k+2)
        scores[0] = 2.
        truth = list(range(k))
        result = rank(scores, truth)
        assert result['hits'] == k and result['boundary_tie']
        assert result['hit_range'] == [max(1,k-2),k]
        scores[1:] = 0.
        result = rank(scores,truth)
        assert result['selected'] == [0] and result['hit_range'] == [1,1]
