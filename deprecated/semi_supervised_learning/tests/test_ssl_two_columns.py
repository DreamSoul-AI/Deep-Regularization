"""CPU correctness tests. Never train or register a device."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import torch
import numpy as np
from torch.nn import functional as F

from deprecated.semi_supervised_learning import ssl_two_columns as study
from deprecated.semi_supervised_learning import report_ssl_two_columns as report


class PairedObjectives(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        model = study.classifier(31)
        with torch.no_grad():
            model[-1].bias.copy_(torch.tensor([4., -4.]))
        self.models = [deepcopy(model) for _ in range(3)]
        self.x = torch.tensor([[.1, -.6], [.4, .1], [.8, .85]])
        self.y = torch.tensor([1, 0, 0])
        self.strong = self.x + .02

    def grads(self, labels, valid):
        models = deepcopy(self.models if labels is not None else self.models[:2])
        total, trace = study.objectives(models, self.x, self.y, self.x, self.strong, valid, labels)
        total.backward()
        return [torch.cat([p.grad.flatten() for p in m.parameters()]) for m in models], trace

    def test_oracle_isolation_and_common_mask(self):
        valid = torch.tensor([True, False, True])
        g, trace = self.grads(self.y, valid)
        alt, _ = self.grads(1-self.y, valid)
        self.assertFalse(trace.requires_grad)
        torch.testing.assert_close(trace[:, 2], valid.float())
        for i in (0, 1):
            torch.testing.assert_close(g[i], alt[i])
        self.assertFalse(torch.allclose(g[2], alt[2]))
        # Direct oracle calculation on the same two accepted rows, full denominator.
        m = self.models[2]
        loss = F.cross_entropy(m(self.x), self.y)
        loss += .25 * F.cross_entropy(m(self.strong[valid]), self.y[valid], reduction='sum') / 3
        loss.backward()
        torch.testing.assert_close(g[2], torch.cat([p.grad.flatten() for p in m.parameters()]))

    def test_no_accepted_rows(self):
        g, trace = self.grads(self.y, torch.zeros(3, dtype=torch.bool))
        self.assertEqual(trace[:, 2].sum(), 0)
        for grad in g[1:]:
            torch.testing.assert_close(g[0], grad)

    def test_low_confidence_rejection(self):
        with torch.no_grad():
            self.models[1][-1].weight.zero_()
            self.models[1][-1].bias.zero_()
        _, trace = self.grads(None, torch.ones(3, dtype=torch.bool))
        self.assertEqual(trace[:, 2].sum(), 0)

    def test_hidden_labels_cannot_change_training_inputs(self):
        # Exercise the actual two-arm objective with the withheld Y replaced.
        for n in [705, 706]:
            train = np.arange(128, 128+n)
            visible, hidden = study.hide_labels(train, 177)
            self.assertEqual(len(visible), 70)
            self.assertEqual(len(np.intersect1d(visible, hidden)), 0)
            np.testing.assert_array_equal(np.sort(np.r_[visible, hidden]), train)
            x = torch.linspace(-1, 1, 2000).reshape(1000, 2)
            y = (x[:, 0] > 0).long()
            def loss():
                return study.objectives(self.models[:2], x[visible], y[visible], x[hidden],
                                        x[hidden]+.02, torch.ones(len(hidden), dtype=torch.bool))
            first = loss()
            y[hidden] = 1 - y[hidden]
            torch.testing.assert_close(first, loss())

    def test_unique_case_seeds_and_arms(self):
        self.assertEqual(len(study.ARMS), 5)
        self.assertEqual(study.COMPARISONS['C'], ('generated', 'corrected'))
        self.assertEqual(len({study.case_seed(dict(task=t, seed=s, fold=f))
                              for t in study.TASKS for s in range(3) for f in range(6)}), 36)

    def test_unlinked_output_rejected(self):
        with patch.object(study, 'SHARED', study.ROOT):
            with self.assertRaises(ValueError):
                study.output_path(study.ROOT, 'ssl-two-columns-test')

    def test_seed_specific_gain_does_not_pass(self):
        rows = [dict(task='ring', seed=i, a_accuracy=.8, a_nll=.4, b_accuracy=.8 + gain, b_nll=.39)
                for i, gain in enumerate([.06, 0, 0]) for _ in range(6)]
        self.assertFalse(report.paired_summary(rows, 'a', 'b')['advance'])
        for row in rows:
            row.update(b_accuracy=.82)
        self.assertTrue(report.paired_summary(rows, 'a', 'b')['advance'])
        with self.assertRaises(ValueError):
            report.summarize(rows[:-1])

    def test_distances_and_stable_nll(self):
        points = np.array([[.4698, 0], [0, .9302], [.3, .4]])
        np.testing.assert_allclose(report.boundary_distance('ring', points), [0, 0, .0302], atol=1e-8)
        np.testing.assert_allclose(report.boundary_distance('xor', points), [0, 0, .3])
        score = report.metrics(np.array([[999., -999.], [-999., 999.]]), np.array([0, 0]))
        self.assertEqual((score['accuracy'], score['nll']), (.5, 999.))


if __name__ == '__main__':
    unittest.main()
