import numpy as np
import pytest
import torch

from experiments.ours_vs_lasso import fm_xor_tail as s


def test_tail_only():
    p = s.probabilities()
    t = np.arange(1, 1501)
    standard = .5+.25*np.cos(np.pi*(t-1)/1499)
    np.testing.assert_allclose(p["p2"], standard, atol=2e-7)
    np.testing.assert_allclose(p["zero"], standard*np.cos(np.pi*np.maximum(t-1000,0)/1000)**2,
                               atol=2e-7)
    assert torch.equal(p["p2"][:1000], p["zero"][:1000])
    assert (p["zero"][1000:] < p["p2"][1000:]).all()
    assert p["zero"][-1] == 0 and p["p2"][-1] == .25


def test_masks_inverted_and_nested():
    u = torch.rand((3000, 64), generator=torch.Generator().manual_seed(19))
    u[1499, 0] = 0
    a, b = s.masks_for(u).values()
    assert torch.equal(s.ref.mask(u, 1500, "cosine"), a)
    assert torch.equal(a[:1000], b[:1000]) and b[-1].eq(1.).all()
    assert ((a == 0) | (b != 0)).all() and (b > 0).sum() > (a > 0).sum()
    for m,p in zip([a,b],s.probabilities().values()):
        torch.testing.assert_close(m*(1-p[:,None]), (m != 0).float())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph test")
def test_checkpoint_continuation_matches_unbroken_p2(tmp_path):
    with torch.cuda.stream(torch.cuda.Stream()):
        n, d, cut = 51, 13, 12
        raw = s.ref.schedule(n,d,35,39,24)
        data = s.old.paths(torch.randn(n,1,device="cuda"), {k:v.cuda() for k,v in raw.items()})
        space = s.flow.spatial_basis(torch.randn(n,d,device="cuda"))
        shared = s.ref.build("mlp", d).cuda()
        masks = s.ref.mask(raw["u"], 27, "cosine").cuda()
        m, o = s.old.warmup(shared, space, data, masks[:cut], "p2")
        f = tmp_path/"prefix.pt"
        torch.save(dict(model=m.state_dict(), optimizer=o.state_dict()), f)
        ref, opt = s.old.warmup(shared, space, data, masks, "p2")
        def branch(mask):
            start = torch.load(f, weights_only=True, map_location="cuda")
            return s.finish(shared, start, space, data, mask, cut)
        m, o = branch(masks)
        assert s.ref.digest(ref.state_dict()) == s.ref.digest(m.state_dict())
        for p,q in zip(ref.parameters(), m.parameters()):
            assert s.ref.digest(opt.state[p]) == s.ref.digest(o.state[q])
        alt = masks.clone()
        alt[cut:] = 1.
        changed, _ = branch(alt)
        assert s.ref.digest(changed.state_dict()) != s.ref.digest(m.state_dict())
        post = tuple(v[35:] for v in data)
        for net, optimizer in ((m,o),(ref,opt)):
            s.prev.sparse(net, optimizer, space, post, "linear", lambda *args: None)
        assert s.ref.digest(ref.state_dict()) == s.ref.digest(m.state_dict())
