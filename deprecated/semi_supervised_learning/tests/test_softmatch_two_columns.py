"""No training, GPUs or live files needed."""
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F
from deprecated.semi_supervised_learning.softmatch_two_columns import SoftMatch, s
from deprecated.semi_supervised_learning.report_softmatch_two_columns import verify_weights


class SoftMatchWeights(unittest.TestCase):
    def test_raw_labels_and_aligned_weight(self):
        p = torch.tensor([[.6, .4], [.9, .1], [.75, .25]], dtype=torch.float64, requires_grad=True)
        state = SoftMatch()
        state.mu, state.var = .8, .04
        hard, w = state.targets(p)
        self.assertEqual(hard.tolist(), [0, 0, 0])
        self.assertFalse(w.requires_grad)
        aligned = p.detach() / (p.detach().mean(0) + 1e-6)
        self.assertEqual(int(aligned[0].argmax()), 1)
        confidence = aligned.amax(1) / aligned.sum(1)
        mu = .999 * .8 + .001 * confidence.mean()
        var = .999 * .04 + .001 * confidence.var()
        expected = torch.exp(-2 * (confidence - mu).clamp_max(0).square() / var)
        torch.testing.assert_close(w, expected)
        self.assertLess(float(w[2]), float(w[0]))
        self.assertLess(float(w[2]), 1.)
        self.assertIsNone(SoftMatch().marginal)

    def test_batch_mean_and_statistics(self):
        p = torch.tensor([[.9, .1], [.1, .9]])
        state = SoftMatch()
        hard, w = state.targets(p)
        torch.testing.assert_close(w, torch.ones_like(w))
        self.assertAlmostEqual(float(state.var), .999, places=6)
        state.targets(torch.tensor([[.6, .4], [.8, .2]]))
        torch.testing.assert_close(state.marginal, torch.tensor([.5002, .4998]))
        z = torch.zeros_like(p, requires_grad=True)
        loss = s.masked_pseudo_ce(z, hard, torch.tensor([1., .1]))
        torch.testing.assert_close(loss, F.cross_entropy(z, hard) * .55)
        with self.assertRaises(ValueError):
            state.targets(p[:1])

    def test_independent_reconstruction(self):
        state = SoftMatch()
        p = torch.tensor([[[.5, .5], [.9, .1], [.1, .9]]] * 12)
        w = torch.stack([state.targets(batch)[1] for batch in p])
        with patch.object(s, 'STEPS', len(p)), patch.object(s, 'BATCH', 3):
            self.assertLess(verify_weights(p.numpy(), w.numpy())['max_abs_error'], 1e-6)
