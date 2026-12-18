"""Short random inputs only. No benchmark evaluation in these tests."""
from unittest.mock import patch

import numpy as np
import pytest
import torch

from experiments.ours_vs_lasso import fm_mlp50_steps as s


def test_design():
    cfg = s.arms(s.GRID)
    assert len(cfg) == 11 and len([a for a in cfg.values() if sum(a) == 10500]) == 5
    assert s.cost(s.GRID) == 52500
    assert len({v[-1] for v in s.cases()}) == 12
    assert len(s.INITS) == 2
    assert len(s.streams(20, 5, s.GRID)["rows"]) == 12000


def test_scores():
    assert s.select(np.array([-3., 1., 0.]), np.array([1., 4., 1.]), 2) == [1, 0]
    for x in ([1., 1., 1.], [np.nan, 2., 3.]):
        with pytest.raises(ValueError):
            s.select(np.array(x), np.ones(3), 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay")
@pytest.mark.parametrize("init", [0, 1])
def test_paired_paths_match_standalone(init):
    rng = np.random.default_rng(177)
    x = rng.uniform(-1, 1, (41, 13)).astype("f4")
    y = rng.choice([-1., 1.], (41, 1)).astype("f4")
    grid = {5: {11: (17, 33, 70), 20: (37,)}, 8: {11: (49,)}}
    seen = {}

    def record(key, m):
        assert key not in seen
        seen[key] = (s.ref.digest(m.state_dict()), (m.gate.abs()*m.column_norm()).detach().cpu())

    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        s.train(torch.tensor(x, device="cuda"), torch.tensor(y, device="cuda"),
                init, grid, s.streams(41, 13, grid), record)
        assert seen.keys() == s.arms(grid).keys()
        for key, (nx, ny, ns) in s.arms(grid).items():
            with patch.multiple(s.flow, X_STEPS=nx, WARMUP_STEPS=ny, ADMM_STEPS=ns):
                ref = s.main.fit_current(x, y, device="cuda", seed=init)
            assert seen[key][0] == s.ref.digest(ref["model"]), key
            assert torch.equal(seen[key][1], ref["scores"]), key
