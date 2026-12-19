from dataclasses import replace
import unittest

import torch

from src.deep_regularization.feature_scores import classification_loss
from src.deep_regularization.global_gate_admm import GateADMMConfig, GateADMMModel, fit_gate_admm, global_ratio_step, local_deletion_losses
from src.deep_regularization.hierarchical_admm import HierarchyADMMConfig, fit_hierarchy_admm, hierarchy_violation, project_hierarchy


class CandidateADMMTests(unittest.TestCase):
    def test_global_ratio_matches_flat_layout_and_descends(self):
        center = torch.tensor([[1., -2., .01], [.05, .4, 1.]])
        lam = 0.5
        output = global_ratio_step(center, lam)

        def objective(z):
            return 0.5 * (z - center).square().sum() + lam * z.abs().sum() / z.norm()

        torch.testing.assert_close(output.flatten(), global_ratio_step(center.flatten(), lam))
        self.assertLess(float(objective(output)), float(objective(center)))
        self.assertEqual(float(output[0, 2]), 0.)

    def test_local_deletion_equals_a_direct_forward_evaluation(self):
        model = GateADMMModel(4, 2, 3).eval()
        x = torch.randn(3, 4)
        y = torch.tensor([0, 1, 0])
        with torch.no_grad():
            model.gate[1] *= 2
            expected_x = x.clone()
            expected_x[:, 2] = 0
            before = classification_loss(model(x, model.gate), y, reduction="none")
            after = classification_loss(model(expected_x, model.gate), y, reduction="none")
            torch.testing.assert_close(local_deletion_losses(model, x, y)[:, 2], after - before)

    def test_per_sample_checkpoint_preserves_ids_and_global_shapes(self):
        x = torch.randn(8, 5)
        y = torch.arange(8) % 2
        ids = torch.arange(0, 16, 2).numpy()
        cfg = replace(GateADMMConfig(), epochs=4, warmup_epochs=1, batch_size=4)
        _, state = fit_gate_admm(x, y, ids, mode="per_sample", config=cfg, score_deletions=True)
        torch.testing.assert_close(state["train_ids"], torch.from_numpy(ids))
        for key in ("z", "dual", "local_deletion_losses"):
            self.assertEqual(state[key].shape, x.shape)

    def test_projection_keeps_feasible_columns_and_handles_zero_skip(self):
        skip = torch.tensor([[0., 2.], [0., 1.]], dtype=torch.float64)
        first = torch.tensor([[3., 1.], [1., -2.]], dtype=torch.float64)
        beta, theta = project_hierarchy(skip, first, 2.)
        torch.testing.assert_close(beta[:, 0], torch.tensor([1.2, 0.], dtype=beta.dtype))
        torch.testing.assert_close(theta[:, 0], torch.tensor([2.4, 1.], dtype=beta.dtype))
        torch.testing.assert_close(beta[:, 1], skip[:, 1])
        torch.testing.assert_close(theta[:, 1], first[:, 1])
        torch.testing.assert_close(hierarchy_violation(beta, theta, 2.), torch.zeros((), dtype=beta.dtype))

    def test_lasso_and_ratio_use_same_dense_start_and_feasible_exports(self):
        x = torch.randn(20, 7)
        y = torch.arange(20) % 2
        config = replace(HierarchyADMMConfig(), epochs=6, warmup_epochs=2, batch_size=8, anchor_multiplier=.125)
        anchors = []
        for mode in ("l1", "pqi"):
            score, state = fit_hierarchy_admm(x, y, list(range(len(x))), mode=mode, config=config)
            anchors.append(state["anchor"]["warm_sha256"])
            actual = hierarchy_violation(state["export_skip"], state["export_first"], config.hierarchy)
            self.assertLessEqual(float(actual), 1e-6)
            self.assertEqual(int(state["export_first"][:, score == 0].count_nonzero()), 0)
            if mode == "pqi":
                self.assertIsNotNone(state["trace"][-1]["prox_kkt_residual"])
        self.assertEqual(*anchors)


if __name__ == "__main__":
    unittest.main()
