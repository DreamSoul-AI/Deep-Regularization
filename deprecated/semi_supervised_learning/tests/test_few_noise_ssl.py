"""Isolated forward and gradient tests. No training or external files."""
from unittest.mock import patch
import unittest

import torch
import numpy as np

from deprecated.semi_supervised_learning import few_noise_ssl as f
from deprecated.semi_supervised_learning import softmatch_two_columns as sm
from deprecated.semi_supervised_learning.prepare_few_noise_ssl import partition


class PairedFew(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(30)

    def test_subsets(self):
        idx = np.arange(705)
        previous = set()
        for k in (5,10,70):
            li,ui = partition(idx,51,k)
            self.assertTrue(previous <= set(li))
            self.assertFalse(set(li) & set(ui))
            self.assertEqual(len(li),k)
            self.assertEqual(set(li) | set(ui),set(idx))
            previous = set(li)
        np.testing.assert_equal(li,f.s.hide_labels(idx,51)[0])

    def test_width_and_seed(self):
        a,b,c = [f.initial(54,d) for d in (2,7,12)]
        torch.testing.assert_close(a[0]*2**.5,c[0][:,:2]*12**.5)
        torch.testing.assert_close(b[0]*7**.5,c[0][:,:7]*12**.5)
        torch.testing.assert_close(a[-2],c[-2])
        with patch.object(f.s,'STEPS',4):
            x,y,r = f.draws(77,5,700,2,'cpu')
            j,k,v = f.draws(77,5,700,12,'cpu')
            torch.testing.assert_close(x,j)
            torch.testing.assert_close(y,k)
            torch.testing.assert_close(r,v[:,:,:2])

    def test_forward_and_no_gradient_leaks(self):
        x = torch.randn(2,32,2)
        m = f.ParallelMLP([f.initial(seed,2) for seed in (11,15)],6)
        z = m(x)
        for i,seed in enumerate((11,15)):
            expected = f.s.classifier(seed+3)(x[i])
            torch.testing.assert_close(z[:,i],expected.expand(6,-1,-1))
        z[2,1].sum().backward()
        for v in m.p:
            self.assertEqual(int(torch.count_nonzero(v.grad[:,0])),0)
            self.assertEqual(int(torch.count_nonzero(v.grad[[0,1,3,4,5]])),0)
            self.assertGreater(float(v.grad[2,1].norm()),0.)

    def test_weights_equal_original(self):
        for m in (.999,.99):
            state = (torch.zeros(3,2),torch.full((3,1),.5),torch.ones(3,1))
            refs = [sm.SoftMatch() for _ in range(3)]
            with patch.object(sm,'MOMENTUM',m):
                for i in range(8):
                    p = torch.randn(3,17,2).softmax(-1)
                    w,state = f.soft_weights(p,m,state,torch.tensor([i==0]))
                    for j,ref in enumerate(refs):
                        torch.testing.assert_close(w[j],ref.targets(p[j])[1])
                        torch.testing.assert_close(state[0][j],ref.marginal)

    def test_separate_losses(self):
        params = [f.initial(i,2) for i in (11,15)]
        m,t = f.ParallelMLP(params,6),f.ParallelMLP(params,1)
        x,y = torch.randn(2,16,2),torch.randint(2,(2,16))
        st = [(torch.zeros(2,2),torch.full((2,1),.5),torch.ones(2,1)) for _ in range(2)]
        rand = torch.randn_like(x)
        obj,log,_ = f.losses(m,t,x,y,x,rand,torch.ones(2,1,2),st,torch.tensor([True]))
        obj.backward()
        self.assertIsNone(t.p[0].grad)
        self.assertEqual(tuple(log.shape),(2,15))
        ref = f.s.classifier(14)
        torch.nn.functional.cross_entropy(ref(x[0]),y[0]).backward()
        for v,src in zip(m.p,ref.parameters()):
            torch.testing.assert_close(v.grad[0,0],src.grad)
