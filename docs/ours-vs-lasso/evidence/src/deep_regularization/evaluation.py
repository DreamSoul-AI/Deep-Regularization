"""Fixed final-state evaluation and original-variable Top-K selection."""
import numpy as np
import torch

from .readouts import FeatureScores


def select_top_k(scores: FeatureScores, k: int) -> list[int]:
    values, ids = np.asarray(scores.values), np.asarray(scores.original_feature_ids)
    if (values.ndim != 1 or ids.shape != values.shape or ids.dtype.kind not in "iu"
            or len(np.unique(ids)) != len(ids) or np.any(ids < 0)
            or not np.isfinite(values).all() or np.any(values < 0)):
        raise ValueError("feature scores must be finite, nonnegative and mapped to unique original IDs")
    if isinstance(k, bool) or not isinstance(k, int) or not 0 < k <= len(values):
        raise ValueError("K must be an integer in [1, n_features]")
    order = np.lexsort((ids, -values))
    return [int(ids[i]) for i in order if values[i] > 0][:k]


def evaluate_features(scores: FeatureScores, k: int, support) -> dict:
    if support is None or not len(support):
        raise ValueError("recall_at_k requires explicitly supplied nonempty support")
    truth = set(map(int, support))
    if len(truth) != len(support) or not truth <= set(scores.original_feature_ids):
        raise ValueError("support must contain unique known feature IDs")
    selected = select_top_k(scores, k)
    return {"recall_at_k": len(truth.intersection(selected)) / len(truth),
            "selected_original_features": selected, "k": k,
            "selected_count": len(selected), "score_rule": scores.score_rule}


@torch.no_grad()
def binary_accuracy(model, x: torch.Tensor, y: torch.Tensor) -> float:
    if len(y) == 0:
        raise ValueError("binary_accuracy requires a declared nonempty evaluation split")
    was_training = model.training
    model.eval()
    try:
        device = next(model.parameters()).device
        logits = model(x.to(device)).squeeze(-1)
        if logits.shape != y.shape or not torch.isfinite(logits).all():
            raise ValueError("invalid binary prediction")
        return float(((logits >= 0).long() == y.to(device)).float().mean())
    finally:
        model.train(was_training)
