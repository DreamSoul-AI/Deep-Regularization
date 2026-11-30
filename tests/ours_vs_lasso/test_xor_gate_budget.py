import torch

from experiments.ours_vs_lasso.current_method import DROPOUT
from experiments.ours_vs_lasso.effective_gate_legacy_recipe import LegacyRecipeMLP
from experiments.ours_vs_lasso.report_xor_gate_budget import flip_metrics
from experiments.ours_vs_lasso.xor_gate_budget import prune


def test_pruning_removes_both_paths_and_adam_memory_even_with_ties():
    torch.manual_seed(7)
    model = LegacyRecipeMLP(5, torch.ones(5), 3, recipe=DROPOUT)
    optimizer = torch.optim.Adam(model.parameters())
    model(torch.randn(8, 5)).sum().backward()
    optimizer.step()
    with torch.no_grad():
        model.gate.fill_(1)
        model.linear.weight.fill_(1)
        model.square_weight.fill_(2)
    z, dual = torch.ones(5), torch.ones(5)
    active = torch.ones(5, dtype=torch.bool)
    for budget in (3, 2):
        before = model.effective_gate().detach().abs().clone()
        assert torch.equal(prune(model, optimizer, z, dual, active, budget), before)
        assert torch.equal(active, torch.arange(5) < budget)
        assert z[~active].count_nonzero() == dual[~active].count_nonzero() == 0
        for p in (model.gate, model.linear.weight, model.square_weight):
            assert p[..., ~active].count_nonzero() == 0
            for key in ('exp_avg', 'exp_avg_sq'):
                assert optimizer.state[p][key][..., ~active].count_nonzero() == 0
    model.eval()
    x = torch.rand(20, 5)
    out = model(x)
    x[:, ~active] += 7
    assert torch.equal(model(x), out)


def test_flip_metrics_distinguish_correct_reversals_and_chance_accuracy():
    raw = torch.tensor([[1., 2.], [-1., 2.], [.5, -.25]])
    labels = raw.prod(1) < 0
    for predict, accuracy, switches, both in (
        (lambda x: x.prod(1) < 0, 1., 1., 1.),
        (lambda x: x.prod(1) > 0, 0., 1., 0.),
        (lambda x: x[:, 0] > 0, .5, .5, .25),
        (lambda x: torch.ones_like(x[:, 0], dtype=torch.bool), .5, 0., 0.),
    ):
        metrics = flip_metrics(predict, raw, labels, [0, 1])
        assert metrics['four_signs_correct'] == accuracy
        assert metrics['switch_rate'] == switches and metrics['both_ends_correct'] == both
