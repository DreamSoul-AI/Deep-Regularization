"""Scoring is read-only and has no access to labels or known support."""
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class FeatureScores:
    values: np.ndarray
    original_feature_ids: tuple[int, ...]
    score_rule: str
    method_id: str


@torch.no_grad()
def abs_effective_gate(model, original_feature_ids) -> FeatureScores:
    if not callable(getattr(model, "effective_gates", None)):
        raise ValueError("abs_effective_gate readout is unsupported by this model")
    scores = model.effective_gates().abs().detach().cpu().numpy().copy()
    return FeatureScores(scores, tuple(original_feature_ids), "abs_effective_gate_v1", "gated_mlp_v1")
