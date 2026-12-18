import numpy as np
import pytest

from experiments.ours_vs_lasso import report_fm_mlp50 as r


def test_reconstruction():
    from experiments.ours_vs_lasso import fm_mlp50 as m
    for name,task,s,d,perm in m.cases():
        x=m.inputs.fold_inputs(task,s,0,d,permute=perm)
        cfg=dict(task=task,seed=s,d=d,k=2 if task=="xor" else 4,permute=perm,
                 inputs=m.util.digest(x),soft=m.util.digest(dict(x=m.transform(x["x"]))))
        columns,k=r.reconstruct(name.split("-")[0],s,cfg)
        assert np.array_equal(columns,x["columns"]) and k==cfg["k"]


def test_rank_mapping_and_ties():
    g=np.array([-1.,3.,2.,0.,4.,-2.],dtype="f4")
    n=np.array([5.,1.,1.,1.,1.,.5],dtype="f4")
    p=np.array([5,2,0,3,1,4])
    _,a=r.readout(g,n,p,4,[0,4,1,2])
    assert (a["hits"],a["xor"],a["ring"],a["exact"])==(3,1,2,0)
    with pytest.raises(AssertionError):
        r.readout(g*0,n,p,2,[0,1])
    with pytest.raises(AssertionError):
        r.readout(g,n,p,2,[1,2])


def test_effect_signs_and_screening():
    assert r.compare([0]*6,"a")["p"]==1.
    assert r.compare([1]*6,"a")["p"]==.03125
    rows=[]
    for g,arms in r.GROUPS.items():
        for s in r.seeds(g):
            for a in arms:
                k=4 if g=="mixed" else 2
                delta=int(a in ("cpu","soft"))
                if a=="cpu" and g=="mixed":
                    delta=-1
                rows.append(dict(group=g,arm=a,seed=s,k=k,hits=1+delta,exact=int(k==1+delta),
                                 ring=0 if k==4 else "",xor=1+delta))
    out=r.summarize(rows)
    assert [v["advance"] for v in out["screening.csv"]]==[0,1]
    assert len(out["contrasts.csv"])==7
    assert out["contrasts.csv"][1]["holm"]==7/32


def test_saved_evidence():
    if not (r.DOC/"verification.json").exists():
        pytest.skip("Before export")
    results=r.verify()
    assert len(results["parity.csv"])==6 and len(results["paired.csv"])==60
