"""Selected CPU feature-ranking method. Call sequentially in each process."""
from dataclasses import replace

import torch

from src.effective_gate import EffectiveGateConfig
from experiments.ours_vs_lasso.effective_gate_legacy_recipe import LegacyRecipe, fit

CONFIG = replace(EffectiveGateConfig(), epochs=240)
DROPOUT = LegacyRecipe(activation='relu', feature_dropout=.6,
                       dropout=.04308691548552568, weight_decay=0., dropout_seed=1000003)


def fit_current(inputs, targets, *, seed=0):
    """Train from scratch and return the final state; scores are abs(effective_gate)."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    state, _ = fit(inputs, targets, config=CONFIG, warmup_epochs=0, seed=seed, recipe=DROPOUT)
    return state
