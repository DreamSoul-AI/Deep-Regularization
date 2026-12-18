from itertools import combinations
import numpy as np
import pytest
from experiments.ours_vs_lasso import fm_pair_update as study
from experiments.ours_vs_lasso import pair_refinement as p


def test_all_pair_blocks():
    rng = np.random.default_rng(37)
    b = rng.integers(0,8,(117,15))
    r = rng.normal(size=(4,len(b)))
    a = np.eye(8)[b]
    a = a-a.mean(0)
    brute = []
    for z in r:
        brute.append(max((np.sum(((a[:,i].T*z)@a[:,j])**2),i,j)
                         for i,j in combinations(range(15),2)))
    for device in ("cpu","cuda"):
        got = p.search(b,r,device,block=4)
        np.testing.assert_array_equal(got[:,1:],np.array(brute)[:,1:])
        np.testing.assert_allclose(got[:,0],np.array(brute)[:,0],rtol=1e-5)


@pytest.mark.parametrize("m",p.VARIANTS)
def test_known_pair_permutation(m):
    rng = np.random.default_rng(214)
    x = rng.normal(size=(400,15))
    y = np.sign(x[:,7]*x[:,9])
    rank = np.linspace(1,.1,15)
    selected,detail = p.refine_topk(x,y,rank,5,m)
    assert set(selected)=={0,1,2,7,9} and detail["changed"]
    perm = rng.permutation(15)
    got,_ = p.refine_topk(x[:,perm],y,rank[perm],5,m,device="cuda")
    assert set(perm[got])==set(selected)


def test_no_effect():
    x = np.arange(30).reshape(6,5)
    got,d = p.refine_topk(x,np.ones(6),np.arange(5),3,variant="label")
    assert got==[4,3,2] and not d["changed"]
    assert p.update([9,7,4,2,1],3,[4,9],True)==[9,7,4]
    assert p.update([9,7,4,2,1],3,[4,1],True)==[4,1,9]
    with pytest.raises(ValueError):
        p.refine_topk(x,np.ones(6),np.ones(5),3)


def test_selection_and_schedule():
    result = [dict(group="dev",method=m,hits=h,gain=h-4)
              for m in ("fm",)+p.VARIANTS for h in [4]*8]
    assert study.select(result)["candidate"] is None
    for i in [8,16]:
        result[i].update(hits=6,gain=2)
    assert study.select(result)["candidate"]=="label"
    assert study.digest(study.schedule(512))==study.digest(study.parent.schedule())
