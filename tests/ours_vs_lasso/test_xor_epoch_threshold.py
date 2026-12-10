import pytest
import torch

from experiments.ours_vs_lasso.current_method import DROPOUT
from experiments.ours_vs_lasso.effective_gate_legacy_recipe import LegacyRecipeMLP
from experiments.ours_vs_lasso.xor_epoch_threshold import threshold_gate


@pytest.mark.parametrize('arm', ['hard', 'soft'])
def test_threshold_is_on_effective_amplitude_and_locks_both_paths(arm):
    model = LegacyRecipeMLP(4, torch.ones(4), 1, recipe=DROPOUT)
    optimizer = torch.optim.Adam(model.parameters())
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    optimizer.step()
    with torch.no_grad():
        model.gate.copy_(torch.tensor([1., -1., -.5, 1.]))
        model.linear.weight.copy_(torch.tensor([[.0625, .125, .75, 0.]]))
        model.square_weight.copy_(torch.tensor([[0., 0., 0., .25]]))
    active = torch.ones(4, dtype=torch.bool)
    z, dual = torch.ones(4), torch.ones(4)
    threshold_gate(model, optimizer, z, dual, active, .125, arm=arm)
    assert active.tolist() == [False, False, True, True]
    expected = [-.375, .25] if arm == 'hard' else [-.25, .125]
    torch.testing.assert_close(model.effective_gate()[2:], torch.tensor(expected))
    for _ in range(4):
        optimizer.zero_grad(set_to_none=True)
        model(torch.ones(4, 4)).sum().backward()
        optimizer.step()
        threshold_gate(model, optimizer, z, dual, active, .125, arm=arm)
        for p in (model.gate, model.linear.weight, model.square_weight):
            assert not p[..., ~active].count_nonzero()
            for key in ('exp_avg', 'exp_avg_sq'):
                assert not optimizer.state[p][key][..., ~active].count_nonzero()
        assert not z[~active].count_nonzero() and not dual[~active].count_nonzero()
    if arm == 'soft':
        assert not active.any()
