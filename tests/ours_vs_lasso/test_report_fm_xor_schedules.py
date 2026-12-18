from copy import deepcopy

import numpy as np
import pytest

from experiments.ours_vs_lasso import report_fm_xor_schedules as r


def test_seven_comparisons():
    rows = [dict(seed=seed, arm=a, hits=h) for seed in r.SEEDS
            for a,h in zip(r.ARMS, [0,1,0,2,1,2,1,0])]
    answers = r.aggregate(rows)
    pairs = answers["contrasts.csv"]
    assert len(pairs) == 7
    assert [item["control"] for item in pairs] == ["p2_fixed"]*4+["centered_fixed"]*3
    assert [item["net_hits"] for item in pairs] == [6,0,12,6,6,0,-6]
    assert pairs[0]["p"] == 1/32 and pairs[0]["holm"] == 7/32
    assert pairs[1]["ties"] == 6 and pairs[1]["p"] == 1.
    assert not pairs[6]["candidate"] and pairs[6]["losses"] == 6
    assert answers["summary.csv"][4]["partial"] == 6
    with pytest.raises(AssertionError):
        r.aggregate(rows[::-1])


def test_penalty_check_detects_one_bad_value():
    from experiments.ours_vs_lasso import fm_xor_schedules as s
    cfg = {"grid":s.schedule_grid(), "c":s.old.C}
    assert len(r.verify_coefficients(cfg)) == 188
    edited = deepcopy(cfg)
    edited["grid"]["values"]["delay"][22] = cfg["c"]
    with pytest.raises(AssertionError):
        r.verify_coefficients(edited)


def test_input_permutation():
    from experiments.ours_vs_lasso import fm_xor_schedules as s
    for seed in r.SEEDS:
        sample, p = s.ref.sample(seed)
        cfg = {"samples":{str(seed): dict(train=s.ref.digest(sample), perm=s.ref.digest(dict(p=p)))}}
        x, order = r.inputs(seed,cfg)
        np.testing.assert_array_equal(x,sample["x"])
        np.testing.assert_array_equal(order,p)
        truth = np.argsort(p)[:2]
        g = np.zeros(1024, dtype=np.float32)
        g[truth] = [-2.,1.]
        checks = r.ranks(g,np.ones_like(g),p,truth.tolist())
        assert checks["hits"] == 2 and checks["exact"] == 1
        g[np.argsort(p)[2]] = 1.
        with pytest.raises(AssertionError):
            r.ranks(g,np.ones_like(g),p,truth.tolist())
