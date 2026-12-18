import pytest
import torch
from experiments.ours_vs_lasso import fm_y_mask as m


@pytest.mark.parametrize('arm,cut',[('Delayed-clean',0),('Release-2000',2000)])
def test_only_mask_changes(arm,cut):
    masks=torch.arange(3000*6,dtype=torch.float32).reshape(3000,6).remainder(2)*2
    original=masks.clone()
    x=tuple(torch.arange(i) for i in range(5))+(masks,)
    after=m.schedule(x,arm)
    assert all(a is b for a,b in zip(x[:-1],after[:-1]))
    assert torch.equal(after[-1][:cut],original[:cut])
    assert (after[-1][cut:]==1).all()
    assert torch.equal(masks,original)


def test_mask_contrasts():
    result=m.effects(dict(Standard=.8,**{'Delayed-clean':.4,'Early-clean':.2,
                                    'Early-masked':.3,'Release-2000':.7}))
    assert list(result.values())==pytest.approx([40,10,50,20,30,-10])
