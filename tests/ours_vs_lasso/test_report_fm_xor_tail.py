import numpy as np
import pytest

from experiments.ours_vs_lasso import report_fm_xor_tail as report


def rows(a, b):
    return [dict(seed=s,arm=arm,hits=v)
            for s,x,y in zip(report.SEEDS,a,b)
            for arm,v in zip(report.ARMS,(x,y))]


def test_paired_recovery():
    a = [1,0,0,2,1,0]
    b = [2,0,2,2,0,0]
    result = report.aggregate(rows(a,b))
    comp, = result["contrasts.csv"]
    assert [v["hits"] for v in result["summary.csv"]] == [4,6]
    assert result["summary.csv"][1]["exact"] == 3
    assert (comp["wins"],comp["ties"],comp["losses"]) == (2,3,1)
    assert comp["net_hits"]==2 and comp["candidate"] and comp["p"]==1.
    assert comp["delta_pp"] == pytest.approx(100/6)
    ties, = report.aggregate(rows(a,a))["contrasts.csv"]
    assert ties["ties"]==6 and not ties["candidate"] and ties["p"]==1.
    wins, = report.aggregate(rows([0]*6,[1]*6))["contrasts.csv"]
    assert wins["p"]==pytest.approx(2/64)


def test_mismatch_fails():
    with pytest.raises(AssertionError):
        report.aggregate(rows([0]*6,[2]*6)[::-1])
    with pytest.raises(AssertionError):
        report.aggregate(rows([0]*6,[3]*6))


def test_permuted_columns_and_ties():
    perm = np.roll(np.arange(1024),12)
    norm = np.ones(1024)
    g = np.zeros(1024)
    g[[12,13]] = [-2,1]
    assert report.ranks(g,norm,perm,[12,13])["exact"] == 1
    with pytest.raises(AssertionError):
        report.ranks(g,norm,perm,[13,12])
    g[14] = 1
    with pytest.raises(AssertionError):
        report.ranks(g,norm,perm,[12,13])


def test_preserve_mask_bytes(tmp_path):
    from experiments.ours_vs_lasso import fm_xor_tail as exp
    p = exp.probabilities()
    u = exp.ref.training_draws()["u"]
    source = {a:m.numpy() for a,m in exp.masks_for(u).items()}
    report.save_masks(tmp_path,source,p)
    result = report.read_masks(tmp_path,dict(probabilities=exp.ref.digest(p)))
    for arm in report.ARMS:
        np.testing.assert_array_equal(source[arm],result[arm])
