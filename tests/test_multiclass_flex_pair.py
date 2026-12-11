import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/ours_vs_lasso'))
from multiclass_flex_pair import GroupEMA, MulticlassFlex, PiecewiseLinearEncoding


class MulticlassFlexTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        self.x=torch.randn(24,5)
        y=np.arange(24)%3
        self.model=MulticlassFlex(PiecewiseLinearEncoding.fit(self.x.numpy(),y),3)

    def test_zero_feature_has_no_input_path_in_any_class(self):
        model=self.model.eval()
        with torch.no_grad():
            model.beta.normal_()
            model.beta[1].zero_()
            model.constrained_weight[:,1].zero_()
            changed=self.x.clone()
            changed[:,1]=1000.
            torch.testing.assert_close(model(self.x),model(changed),rtol=0,atol=0)

    def test_group_norm_is_class_permutation_and_common_shift_invariant(self):
        with torch.no_grad():
            beta=self.model.beta
            beta.normal_()
            scores=self.model.scores()
            beta.copy_(beta[:,[2,0,1]]+torch.randn(len(beta),1))
            torch.testing.assert_close(self.model.scores(),scores)

    def test_regularized_update_centers_skip_and_enforces_group_cap(self):
        model=self.model
        prox=GroupEMA(model)
        opt=torch.optim.AdamW(model.parameters(),lr=.001)
        logits=model(self.x)
        torch.nn.functional.cross_entropy(logits,torch.arange(len(logits))%3).backward()
        opt.step()
        prox.step(model,opt,torch.tensor(1e-7))
        torch.testing.assert_close(model.beta.mean(1),torch.zeros(len(model.beta)),rtol=0,atol=1e-10)
        cap=model.config.hierarchy*model.scores()
        self.assertTrue((model.constrained_weight.abs().amax(0)<=cap+1e-8).all())


if __name__=='__main__':
    unittest.main()
