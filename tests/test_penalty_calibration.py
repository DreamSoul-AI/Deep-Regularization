from dataclasses import replace
import unittest
from unittest.mock import patch

import torch

from src.deep_regularization.feature_scores import input_column_norms, ranking_score
from src.deep_regularization.feature_selection import GatedMLP, GatedVAE, RankingConfig, cubic_scale, fit_ranking
from studies.feature_ranking.ranking_calibrated_penalty import calibrated_grid
from studies.feature_ranking.ranking_fixed_threshold import save_readout


class PenaltyCalibrationTests(unittest.TestCase):
    def test_generative_fit_uses_unlabeled_rows_and_ranks_input_gate(self):
        inputs = torch.arange(24, dtype=torch.float32).reshape(6, 4)
        config = RankingConfig(epochs=3, warmup_epochs=1, batch_size=6, dropout=0, feature_dropout=0)
        options = dict(mode="column_norm", seed=5, config=config, generative_latent_dim=2)
        dense, probe = fit_ranking(inputs, None, calibration_only=True, **options)
        final, state = fit_ranking(inputs, None, **options)
        self.assertEqual(probe["scale"].shape, (4,))
        self.assertTrue(torch.isfinite(dense["ranking"]).all())
        torch.testing.assert_close(final["ranking"], ranking_score(state["model"], "column_norm_gate"))
        with self.assertRaisesRegex(ValueError, "no labels"):
            fit_ranking(inputs, torch.zeros(6), **options)

        model = GatedVAE(4, 2, config).eval()
        model.load_state_dict(state["model"])
        with torch.no_grad():
            model.gate[1] = 0
            changed = inputs.clone()
            changed[:, 1] = 100
            torch.testing.assert_close(model(inputs), model(changed), rtol=0, atol=0)
            self.assertEqual(model.decoder(torch.zeros(3, 2)).shape, (3, 4))
            nll, kl = model.elbo_terms(inputs)
            self.assertTrue(torch.isfinite(nll + kl).all())

    def test_warmup_dropout_restores_admm_dropout_at_the_boundary(self):
        inputs = torch.arange(24, dtype=torch.float32).reshape(6, 4)
        targets = torch.tensor([0, 1, 0, 1, 0, 1])
        config = RankingConfig(epochs=4, warmup_epochs=2, batch_size=6, feature_dropout=0.6)
        forward = GatedMLP.forward
        rates = []

        def record(model, batch):
            if model.training:
                rates.append(model.feature_dropout)
            return forward(model, batch)

        options = dict(config=config, mode="column_norm", seed=5, warmup_feature_dropout=0.2)
        with patch.object(GatedMLP, "forward", record):
            _, state = fit_ranking(inputs, targets, **options)
        self.assertEqual(rates, [0.2, 0.2, 0.6, 0.6])
        dense, _ = fit_ranking(inputs, targets, calibration_only=True, **options)
        torch.testing.assert_close(state["warmup_score"], dense["ranking"], rtol=0, atol=0)

    def test_penalty_ramp_sets_both_proximal_stages_and_reaches_the_endpoint(self):
        inputs = torch.arange(24, dtype=torch.float32).reshape(6, 4)
        targets = torch.tensor([0, 1, 0, 1, 0, 1])
        config = RankingConfig(epochs=4, warmup_epochs=1, batch_size=6, dropout=0, feature_dropout=0)
        options = dict(mode="column_norm", seed=5)
        with patch("src.deep_regularization.feature_selection.cubic_scale", wraps=cubic_scale) as solver:
            _, state = fit_ranking(inputs, targets, config=config, penalty_ramp_epochs=2, **options)
        self.assertEqual([row["penalty"] for row in state["trace"][1:]],
                         [config.penalty / 2, config.penalty, config.penalty])

        _, probe = fit_ranking(inputs, targets, config=config, calibration_only=True, **options)
        penalty = config.penalty / 2
        shrink = (penalty / probe["scale"]).clamp(1e-8, 0.5) / config.rho
        shrunk = probe["v"].sign() * (probe["v"].abs() - shrink).clamp_min(0)
        coefficient = (penalty / config.rho) * shrunk.abs().sum() / (shrunk.norm() + 1e-8).pow(3)
        torch.testing.assert_close(solver.call_args_list[0].args[0], coefficient, rtol=0, atol=0)

        _, one_step = fit_ranking(inputs, targets, config=config, penalty_ramp_epochs=1, **options)
        _, constant = fit_ranking(inputs, targets, config=config, **options)
        torch.testing.assert_close(one_step["model"], constant["model"], rtol=0, atol=0)
        torch.testing.assert_close(one_step["z"], constant["z"], rtol=0, atol=0)

    def test_residual_tail_keeps_parameter_shapes_and_respects_gate(self):
        config = RankingConfig(dropout=0, feature_dropout=0, hidden_size=4)
        residual = GatedMLP(3, config=config, residual_gain=0.5).eval()
        plain = GatedMLP(3, config=config).eval()
        plain.load_state_dict(residual.state_dict())
        inputs = torch.tensor([[1.0, 2.0, 3.0], [-1.0, 1.0, 0.0]])
        with torch.no_grad():
            residual.gate[1] = 0
            hidden = residual.layers[2](residual.layers[1](inputs * residual.gate))
            branch = residual.layers[5](residual.layers[4](hidden))
            expected = residual.layers[6](hidden + 0.5 * branch)
            changed = inputs.clone()
            changed[:, 1] = 100
            torch.testing.assert_close(residual(inputs), expected)
            torch.testing.assert_close(residual(inputs), residual(changed), rtol=0, atol=0)
        self.assertEqual(sum(p.numel() for p in residual.parameters()),
                         sum(p.numel() for p in plain.parameters()))

    def test_square_decay_applies_to_only_square_weights(self):
        inputs = torch.arange(24, dtype=torch.float32).reshape(6, 4)
        targets = torch.tensor([0, 1, 0, 1, 0, 1])
        config = RankingConfig(epochs=2, warmup_epochs=1, batch_size=6, dropout=0, feature_dropout=0)
        _, state = fit_ranking(inputs, targets, config=config, mode="column_norm", seed=5,
                              basis="square", square_decay_multiplier=10.0)
        groups = state["optimizer"]["param_groups"]
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0]["weight_decay"], config.weight_decay)
        self.assertEqual(groups[1]["weight_decay"], 10 * config.weight_decay)
        self.assertEqual(len(groups[1]["params"]), 1)
        self.assertEqual(state["square_decay_multiplier"], 10)

    def test_cross_forward_and_parent_norm_match_explicit_distinct_pairs(self):
        config = RankingConfig(dropout=0, feature_dropout=0, hidden_size=2)
        model = GatedMLP(3, config=config, basis="cross").double().eval()
        inputs = torch.tensor([[1.0, -2.0, 0.5], [0.2, 1.1, 2.0]], dtype=torch.float64)
        with torch.no_grad():
            model.gate.copy_(torch.tensor([0.7, -1.5, 1.2]))
        weight = model.layers[1].weight.detach()
        effective = weight * model.gate.detach()
        hidden = inputs @ effective.T + model.layers[1].bias
        squared_norm = effective.square().sum(dim=0)
        for left, right in ((0, 1), (0, 2), (1, 2)):
            pair = effective[:, left] * effective[:, right]
            hidden = hidden + (inputs[:, left] * inputs[:, right]).unsqueeze(1) * pair
            squared_norm[left] += pair.square().sum()
            squared_norm[right] += pair.square().sum()
        torch.testing.assert_close(model(inputs), model.layers[2:](hidden))
        torch.testing.assert_close(
            model.gate.abs() * input_column_norms(model.state_dict(), "cross"), squared_norm.sqrt()
        )

        with torch.no_grad():
            model.gate[1] = 0
        changed = inputs.clone()
        changed[:, 1] += 10
        torch.testing.assert_close(model(changed), model(inputs), rtol=0, atol=0)

    def test_square_model_calibrates_and_returns_one_score_per_column(self):
        inputs = torch.arange(24, dtype=torch.float32).reshape(6, 4)
        targets = torch.tensor([0, 1, 0, 1, 0, 1])
        config = RankingConfig(epochs=2, warmup_epochs=1, batch_size=6, dropout=0, feature_dropout=0)
        options = dict(mode="column_norm", seed=5, config=config, basis="square")
        _, probe = fit_ranking(inputs, targets, calibration_only=True, **options)
        _, trained = fit_ranking(inputs, targets, **options)
        state = trained["model"]
        weight = torch.cat((state["layers.1.weight"], state["square_weight"]), dim=0)
        a = weight.norm(dim=0)
        self.assertTrue(torch.isfinite(probe["scale"]).all())
        self.assertEqual(tuple(probe["scale"].shape), (4,))
        self.assertTrue(state["square_weight"].count_nonzero())
        cutoff = (config.penalty / (a + 1e-8)).clamp(1e-8, 0.5) / trained["rho"]
        expected = (a * state["gate"].abs() - cutoff).clamp_min(0)
        ranking = save_readout(trained, "column_norm_gate", {"support": [0, 1]}, apply_soft=True)
        self.assertEqual(ranking["scores"], expected.tolist())

    def test_probe_matches_first_training_prox_and_does_not_use_penalty(self):
        x = torch.arange(24, dtype=torch.float32).reshape(6, 4)
        y = torch.tensor([0, 1, 0, 1, 0, 1])
        config = RankingConfig(epochs=2, warmup_epochs=1, batch_size=6, dropout=0, feature_dropout=0)
        options = dict(mode="column_norm", seed=5)
        dense, inputs = fit_ranking(x, y, config=config, calibration_only=True, **options)
        other_dense, other_inputs = fit_ranking(
            x, y, config=replace(config, penalty=0.1), calibration_only=True, **options
        )
        _, trained = fit_ranking(x, y, config=config, **options)

        torch.testing.assert_close(dense["ranking"], other_dense["ranking"], rtol=0, atol=0)
        torch.testing.assert_close(inputs["v"], other_inputs["v"], rtol=0, atol=0)
        torch.testing.assert_close(inputs["scale"], other_inputs["scale"], rtol=0, atol=0)
        torch.testing.assert_close(inputs["v"], trained["model"]["gate"], rtol=0, atol=0)
        self.assertEqual(inputs["rho"], config.rho)
        shrink = (config.penalty / inputs["scale"]).clamp(1e-8, 0.5) / inputs["rho"]
        value = inputs["v"].sign() * (inputs["v"].abs() - shrink).clamp_min(0)
        coefficient = (config.penalty / inputs["rho"]) * value.abs().sum() / (value.norm() + 1e-8).pow(3)
        torch.testing.assert_close(cubic_scale(coefficient) * value, trained["z"], rtol=0, atol=0)

    def test_grid_uses_cap_when_the_first_prox_cannot_zero_most_features(self):
        center = torch.arange(1, 11, dtype=torch.float64) / 100
        scale = torch.arange(1, 11, dtype=torch.float64)
        grid = calibrated_grid(dict(v=center, scale=scale, rho=1.0))
        self.assertEqual(grid["range_source"], "critical_values")
        self.assertEqual(grid["finite_positive_critical_values"], 10)
        self.assertEqual(len(grid["grid"]), 5)
        self.assertAlmostEqual(grid["grid"][0], 0.5 * grid["quantiles"][0])
        self.assertAlmostEqual(grid["grid"][-1], 2 * grid["quantiles"][1])

        capped = calibrated_grid(dict(v=center, scale=scale, rho=10.0))
        self.assertEqual(capped["range_source"], "critical_values")
        self.assertEqual(capped["above_cap"], 5)

        fallback = calibrated_grid(dict(v=center, scale=scale, rho=20.0))
        self.assertEqual(fallback["range_source"], "threshold_cap")
        self.assertEqual(fallback["above_cap"], 8)
        self.assertAlmostEqual(fallback["quantiles"][0], 0.95)
        self.assertAlmostEqual(fallback["quantiles"][1], 4.55)
