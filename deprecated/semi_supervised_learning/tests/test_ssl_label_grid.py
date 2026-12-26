"""Fast checks without training or GPU access."""
import unittest
from unittest.mock import patch

import torch
from deprecated.semi_supervised_learning import ssl_label_grid as grid


class FinalPairing(unittest.TestCase):
    def test_nesting(self):
        torch.set_num_threads(1)
        self.assertEqual(len(set(grid.NEW)),39)
        with patch.object(grid.s,'STEPS',2):
            a,b,c = grid.random_inputs(42,2,703,128,'cpu')
            p = grid.initial(42,128)
            for d in grid.WIDTHS:
                x,y,z = grid.random_inputs(42,2,703,d,'cpu')
                torch.testing.assert_close(x,a)
                torch.testing.assert_close(y,b)
                torch.testing.assert_close(z,c[:,:,:d])
                q=grid.initial(42,d)
                torch.testing.assert_close(p[0][:,:d]*128**.5,q[0]*d**.5)
                torch.testing.assert_close(p[2],q[2])

    def test_three_losses_match_previous_method(self):
        torch.set_num_threads(1)
        torch.manual_seed(91)
        params=[grid.initial(i,7) for i in (3,55)]
        prev=grid.few.ParallelMLP(params,6)
        teacher=grid.few.ParallelMLP(params,1)
        model=grid.few.ParallelMLP(params,3)
        data=(torch.randn(2,9,7),torch.randint(2,(2,9)),torch.randn(2,9,7))
        noise,std=torch.randn(2,9,7),torch.rand(2,1,7)
        st=(torch.zeros(2,2),torch.full((2,1),.5),torch.ones(2,1))
        first=torch.tensor([True])
        old,log0,_=grid.few.losses(prev,teacher,*data,noise,std,[st,st],first)
        loss,log1,_=grid.objective(model,*data,std,noise,st,first)
        torch.testing.assert_close(log0[:,[0,1,2,6,7,11,12]],log1)
        old.backward()
        loss.backward()
        for a,b in zip(model.p,prev.p):
            torch.testing.assert_close(a.grad,b.grad[:3])
