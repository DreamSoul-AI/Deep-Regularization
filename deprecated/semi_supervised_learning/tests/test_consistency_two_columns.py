"""Functional checks only. These do not start CUDA or fit a classifier."""
import unittest
from unittest.mock import patch

import torch
from torch import nn

from deprecated.semi_supervised_learning import consistency_two_columns as cs
from deprecated.semi_supervised_learning import report_consistency_two_columns as report


class TwoColumnConsistency(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_vat_direction_and_stop_gradient(self):
        m = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            m.weight.copy_(torch.tensor([[1., 0.], [-1., 0.]]))
        weak = torch.tensor([[0., 1.], [.3, -.2]])
        std = torch.tensor([.4, .8])
        p = m(weak).softmax(-1)
        p.retain_grad()
        adv, fallbacks = cs.vat_view(m, weak, std, torch.ones_like(weak), p)
        self.assertEqual(int(fallbacks), 0)
        self.assertIsNone(m.weight.grad)
        self.assertFalse(adv.requires_grad)
        torch.testing.assert_close(adv[:, 1], weak[:, 1])
        torch.testing.assert_close(((adv - weak)/std).norm(dim=1), torch.full((2,), cs.EPS))
        cs.divergence(m(adv), p).backward()
        self.assertIsNone(p.grad)
        self.assertGreater(float(m.weight.grad.norm()), 0)

    def test_flat_direction(self):
        m = nn.Linear(2, 2, bias=False)
        nn.init.zeros_(m.weight)
        weak = torch.zeros(2, 2)
        view, fallback = cs.vat_view(m, weak, torch.ones(2), torch.eye(2), m(weak).softmax(-1))
        self.assertEqual(int(fallback), 2)
        torch.testing.assert_close(view, torch.eye(2)*cs.EPS)

    def test_ema_does_not_update_student(self):
        teacher = nn.Linear(2, 1, bias=False).requires_grad_(False)
        student = nn.Linear(2, 1, bias=False)
        nn.init.zeros_(teacher.weight)
        nn.init.ones_(student.weight)
        cs.update_teacher(teacher, student, 1)
        torch.testing.assert_close(teacher.weight, torch.full_like(teacher.weight, .5))
        cs.update_teacher(teacher, student, 1000)
        torch.testing.assert_close(teacher.weight, torch.full_like(teacher.weight, .505))
        torch.testing.assert_close(student.weight, torch.ones_like(student.weight))

    def test_softmatch_momentum_is_local(self):
        def check(*args):
            self.assertEqual(cs.sm.MOMENTUM, .99)
            raise RuntimeError('intentional')
        with patch.object(cs.sm, 'fit', side_effect=check), self.assertRaises(RuntimeError):
            cs.fit_soft99(None, None, None, 7)
        self.assertEqual(cs.sm.MOMENTUM, .999)

    def test_low_momentum_reconstruction(self):
        rng = torch.Generator().manual_seed(9)
        p = torch.randn(500, 8, 2, generator=rng).softmax(-1)
        with patch.object(cs.sm, 'MOMENTUM', .99):
            state = cs.sm.SoftMatch()
            ref = torch.stack([state.targets(batch)[1] for batch in p])
        recovered = torch.as_tensor(report.low_weights(p.numpy()), dtype=ref.dtype)
        torch.testing.assert_close(ref, recovered, rtol=0., atol=1.e-4)

    def test_paired_boundary_counts(self):
        right = torch.tensor([True, True, False, False]).numpy()
        old = torch.tensor([True, False, True, False]).numpy()
        boundary = torch.tensor([True, True, False, False]).numpy()
        self.assertEqual(report.changes(right, old, boundary), (1,0))
        self.assertEqual(report.changes(right, old, ~boundary), (0,1))
