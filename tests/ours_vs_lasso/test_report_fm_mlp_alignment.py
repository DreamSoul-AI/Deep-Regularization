"""CPU-only checks for the MLP endpoint audit."""
import numpy as np
import pytest

from experiments.ours_vs_lasso import report_fm_mlp_alignment as r


def test_reconstruct_and_check_all_instances():
    from experiments.ours_vs_lasso import fm_mlp_alignment as a
    for _,group,seed,f in r.cases():
        _,perm,h=a.generate(group,seed,f)
        assert np.array_equal(r.reconstruct(group,seed,f,h),perm)
    with pytest.raises(AssertionError):
        r.reconstruct(group,seed,f,dict(h,permutation="bad"))


def test_readout_and_pair_decomposition():
    perm=np.array([7,1,2,6,4,0,3,5])
    gate=np.array([-3.,4.,0.,-5.,2.,1.,.5,0.])
    norm=np.array([1.,1.,1.,1.,1.,1.,1.,1.])
    norm[6]=12.
    row=r.scores(gate,norm,perm,6,[6,3,1,0,4,5])
    assert row["hits"]==4 and row["exact"]==0
    assert [row[k] for k in ("ring","xor","sum_pair")]==[2,1,1]
    assert row["columns"]=="3 6 1 7 4 0"
    for locked in ([3,6],[0,1]):
        with pytest.raises(AssertionError):
            r.scores(gate,norm,perm,2,locked)
    with pytest.raises(AssertionError):
        r.scores(gate*0,norm,perm,2,[0,1])


def test_aggregate_folds_once_per_seed():
    pairs=[(7,1),(7,-1),(8,1),(8,1),(9,0),(9,1)]
    result=r.effect(pairs,"match","reset","local")
    assert result["delta_by_seed"]=="0 2 1" and result["delta_pp"]==25
    assert (result["wins"],result["ties"],result["losses"])==(2,1,0)
    assert result["p"]==.5


def test_six_pairs_holm_and_degenerate_sign_test():
    same=r.effect([(i,0) for i in range(6)],"six","p0","p2")
    wins=r.effect([(i,1) for i in range(6)],"six","p0","p2")
    assert same["p"]==1 and wins["p"]==.03125
    results=[same,wins,*[dict(p=.3) for _ in range(4)]]
    r.holm(results)
    assert wins["holm"]==.1875 and same["holm"]==1


def test_incomplete_or_misordered_table_fails():
    rows=[]
    for name,g,s,f in r.cases():
        for a in r.ARMS[g]:
            rows.append(dict(case=name,arm=a,seed=s,fold=f,group=g,exact=0,hits=0,
                             xor=0,ring=0 if r.K[g]>=4 else "",sum_pair=0 if g=="six" else ""))
    result=r.aggregate(rows)
    assert len(result["summary.csv"])==13
    assert len(result["contrasts.csv"])==6 and len(result["adjacent.csv"])==3
    assert all(p["ties"] in (3,6) and p["holm"]==1 for p in result["contrasts.csv"])
    for invalid in [rows[:-1],rows[::-1]]:
        with pytest.raises(AssertionError):
            r.aggregate(invalid)


def test_portable_report_when_present():
    if not (r.DOC/"verification.json").exists():
        pytest.skip("Run before export")
    result=r.verify()
    assert len(result["paired.csv"])==78
    assert len(result["trajectory.csv"])==234 and len(result["match_by_seed.csv"])==12
