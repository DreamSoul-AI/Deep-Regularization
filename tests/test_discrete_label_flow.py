"""CPU contract checks for categorical Y, shared feature gates and ADMM."""

from copy import deepcopy
import unittest

import torch
from torch import nn

from src.deep_regularization.discrete_label_flow import (
    CategoricalLabelEndpoint, categorical_objective, generate_classes,
    model_subproblem_loss, sample_label_path, simplex_codes,
)
from studies.feature_ranking import admm_lr_flow_core as core


class DiscreteLabelFlowTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(73)
        self.x = torch.randn(12, 8)
        self.t = torch.linspace(0, 1, 12)[:, None]
        self.y = torch.arange(12) % 2
        self.base = core.ConditionalLabelEndpoint(8, hidden_width=16)

    def test_path_endpoints_and_independent_random_streams(self):
        a, state = sample_label_path(self.y, torch.zeros_like(self.t), 2,
                                    source_rng=torch.Generator().manual_seed(3),
                                    path_rng=torch.Generator().manual_seed(4))
        self.assertTrue(torch.equal(a, state))
        _, end = sample_label_path(self.y, torch.ones_like(self.t), 2,
                                   source_rng=torch.Generator().manual_seed(3),
                                   path_rng=torch.Generator().manual_seed(4))
        self.assertTrue(torch.equal(end, self.y))
        labels = torch.zeros(20000, dtype=torch.long)
        _, sample = sample_label_path(labels, torch.full((len(labels), 1), .6), 2,
                                      source_rng=torch.Generator().manual_seed(3),
                                      path_rng=torch.Generator().manual_seed(4))
        self.assertAlmostEqual(float((sample == 0).float().mean()), .8, delta=.015)
        with self.assertRaises(ValueError):
            sample_label_path(self.y, self.t + 1, 2,
                              source_rng=torch.Generator(), path_rng=torch.Generator())

    def test_head_keeps_gate_norms_and_zero_gate_removes_all_paths(self):
        state = deepcopy(self.base.state_dict())
        model = CategoricalLabelEndpoint(self.base, 2)
        torch.testing.assert_close(model.column_norm(), self.base.column_norm(), rtol=0, atol=0)
        self.assertTrue(all(torch.equal(v, self.base.state_dict()[k]) for k, v in state.items()))
        with torch.no_grad():
            model.gate[3] = 0
        altered = self.x.clone()
        altered[:, 3] = 100
        torch.testing.assert_close(model(self.x, self.y, self.t), model(altered, self.y, self.t), rtol=0, atol=0)
        torch.testing.assert_close(model.direct_logits(self.x), model.direct_logits(altered), rtol=0, atol=0)
        self.assertEqual(tuple(model.feature_scores().shape), (8,))

    def test_task_gradient_optimizer_and_existing_admm_update(self):
        model = CategoricalLabelEndpoint(self.base, 2)
        z, dual = model.gate.detach().clone(), torch.zeros_like(model.gate)
        initial = model.gate.detach().clone()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        task = categorical_objective(model, self.x, self.y, self.t,
                                     source_rng=torch.Generator().manual_seed(3),
                                     path_rng=torch.Generator().manual_seed(4))
        loss = model_subproblem_loss(task, model, z, dual, core.RHO)
        loss.backward()
        self.assertTrue(torch.isfinite(model.gate.grad).all())
        self.assertGreater(float(model.gate.grad.norm()), 0)
        optimizer.step()
        self.assertFalse(torch.equal(model.gate, initial))
        core.update_ratio_admm(model, z, dual, .021935347467660904)
        torch.testing.assert_close(dual, model.gate.detach() - z)
        self.assertTrue(torch.isfinite(z).all())

    def test_multiclass_and_generation_never_require_true_labels(self):
        classes = 7
        codes = simplex_codes(classes)
        torch.testing.assert_close(codes @ codes.T, classes * torch.eye(classes) - 1)
        vector = deepcopy(self.base)
        vector.endpoint[0] = nn.Linear(8 * 32 + 16 + classes - 1, 16)
        vector.endpoint[-1] = nn.Linear(16, classes - 1)
        model = CategoricalLabelEndpoint(vector, classes)
        labels = torch.arange(12) % classes
        self.assertEqual(tuple(model(self.x, labels, self.t).shape), (12, classes))
        first = generate_classes(model, self.x, rng=torch.Generator().manual_seed(8), steps=4)
        second = generate_classes(model, self.x, rng=torch.Generator().manual_seed(8), steps=4)
        self.assertTrue(torch.equal(first, second))
        self.assertTrue(bool(((first >= 0) & (first < classes)).all()))
        self.assertTrue(model.training)
        with self.assertRaises(ValueError):
            CategoricalLabelEndpoint(self.base, classes)

    def test_feature_dropout_changes_task_gradient_without_masking_admm_gate(self):
        model = CategoricalLabelEndpoint(self.base, 2)
        mask = torch.ones(8)
        mask[3] = 0
        task = categorical_objective(model, self.x, self.y, self.t,
                                     source_rng=torch.Generator().manual_seed(3),
                                     path_rng=torch.Generator().manual_seed(4), feature_mask=mask)
        task.backward()
        self.assertEqual(float(model.gate.grad[3]), 0.)
        z = model.gate.detach().clone()
        z[3] = 0
        model.zero_grad()
        auxiliary = model_subproblem_loss(torch.zeros(()), model, z, torch.zeros(8), core.RHO)
        auxiliary.backward()
        self.assertAlmostEqual(float(model.gate.grad[3]), core.RHO, places=6)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
