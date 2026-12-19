import unittest
import torch
import numpy as np

from src.deep_regularization.lassoflexnet import (FlexConfig,LassoFlexNet,LinearFeatureEncoding,PiecewiseLinearEncoding,
                             printed_algorithm2,sequential_prox)
from studies.feature_ranking.ranking_lassoflexnet import fit_flex


class FlexTests(unittest.TestCase):
    def test_auto_selects_one_finite_score_per_feature_for_other_tasks(self):
        rng = np.random.default_rng(19)
        x = rng.normal(size=(60, 4))
        fit, valid = np.arange(48), np.arange(48, 60)
        labels = {"regression": x[:, 0] + x[:, 1]**2, "multiclass": np.arange(len(x)) % 3}
        for task, y in labels.items():
            with self.subTest(task=task):
                scores, run = fit_flex(
                    x, y, task=task, config=FlexConfig(bins=4, mixer_blocks=1),
                    lambda_start="auto", path_size=3, batch_size=16, pretrain_epochs=2,
                    path_epochs=2, validation_split=(fit, valid),
                )
                self.assertEqual(scores.shape, (4,))
                self.assertTrue(np.isfinite(scores).all())
                self.assertIn(run["selected_lambda"], run["auto_calibration"]["penalties"])
                self.assertLessEqual(run["selected_hierarchy_violation"], 1e-6)

    def test_multiclass_shrinkage_shares_support_and_preserves_hierarchy(self):
        beta, weights = sequential_prox(torch.tensor([[3.,4.],[0.,1.]]),
                                        torch.full((2,2),10.),torch.tensor([2.,2.]),
                                        torch.zeros(2,2),1.)
        torch.testing.assert_close(beta,torch.tensor([[1.8,2.4],[0.,0.]]))
        torch.testing.assert_close(weights,torch.tensor([[3.,0.],[3.,0.]]))

    def test_auto_path_uses_dense_endpoint_and_validation_split(self):
        x = np.random.default_rng(5).normal(size=(24, 4))
        y = (x[:, 0] > 0).astype(int)
        fit, valid = np.arange(18), np.arange(18, 24)
        scores, run = fit_flex(
            x, y, config=FlexConfig(bins=4, mixer_blocks=1), encoding='linear',
            lambda_start='auto', path_size=3, batch_size=8, pretrain_epochs=2, path_epochs=2,
            validation_split=(fit, valid),
        )
        path = run['auto_calibration']['penalties']
        self.assertEqual(len(path), 3)
        self.assertTrue(0 < path[0] < path[1] < path[2])
        self.assertEqual(run['history'][0]['penalty'], 0)
        selected = min(run['history'][1:], key=lambda stage: stage['validation_bce'])
        self.assertEqual(run['selected_lambda'], selected['penalty'])
        self.assertEqual(run['fit_indices'], fit.tolist())
        self.assertEqual(run['validation_indices'], valid.tolist())
        self.assertEqual(scores.shape, (4,))

    def test_linear_encoder_control_preserves_model_width(self):
        x = np.arange(32, dtype=float).reshape(8, 4)
        labels = np.arange(len(x)) % 2
        config = FlexConfig(bins=4)
        encoder = LinearFeatureEncoding(4, config.bins)
        inputs = torch.tensor(x, dtype=torch.float32)
        encoded = encoder(inputs)
        torch.testing.assert_close(encoded.square().sum(-1), inputs.square())
        linear = LassoFlexNet(encoder, config).eval()
        ple = LassoFlexNet(PiecewiseLinearEncoding.fit(x, labels, bins=config.bins), config).eval()
        self.assertEqual({name: p.shape for name, p in linear.named_parameters()},
                         {name: p.shape for name, p in ple.named_parameters()})
        self.assertEqual(tuple(linear(inputs).shape), (len(x),))

    def test_printed_algorithm_counterexample_is_preserved(self):
        beta,weight=printed_algorithm2(torch.ones(1),torch.tensor([[3.]]),
                                      torch.zeros(1),torch.tensor([[3.]]),torch.ones(1),1.)
        self.assertEqual(beta.item(),0.)
        self.assertEqual(weight.item(),1.)
        repaired_beta,repaired_weight=sequential_prox(torch.zeros(1),torch.tensor([[3.]]),1.,1.,1.)
        self.assertEqual(repaired_beta.item(),0.)
        self.assertEqual(repaired_weight.item(),0.)

    def test_bounded_weight_subproblem_matches_grid_search(self):
        beta,weight=sequential_prox(torch.tensor([.5],dtype=torch.float64),
                                  torch.tensor([[2.],[-.1]],dtype=torch.float64),.3,.4,2.)
        self.assertAlmostEqual(beta.item(),.2)
        cap=2*beta.abs().item()
        for old,new in zip([2.,-.1],weight.flatten().tolist()):
            grid=np.linspace(-cap,cap,20001)
            objective=.5*np.square(grid-old)+.4*np.abs(grid)
            selected=.5*(new-old)**2+.4*abs(new)
            self.assertLessEqual(selected,float(objective.min())+1e-10)

    def test_zeroed_feature_cannot_bypass_first_mixer(self):
        rng=np.random.default_rng(4)
        x=rng.normal(size=(30,4));y=(x[:,0]>0).astype(int)
        encoder=PiecewiseLinearEncoding.fit(x,y,bins=4)
        config=FlexConfig(bins=4,pfe_width=4,pfe_layers=1,embedding=4,
                          mixer_hidden=8,mixer_blocks=2,dropout=0.)
        model=LassoFlexNet(encoder,config).eval()
        with torch.no_grad():
            model.beta.fill_(1.)
            model.beta[1]=0.
            model.constrained_weight[:,1]=0.
            original=torch.tensor(x[:8],dtype=torch.float32)
            changed=original.clone();changed[:,1]=1000.
            torch.testing.assert_close(model(original),model(changed),rtol=0,atol=0)
            self.assertFalse(model.standardize.affine)
            self.assertIsInstance(model.blocks[0].token_norm,torch.nn.Identity)
            self.assertIsInstance(model.blocks[0].channel_norm,torch.nn.LayerNorm)

    def test_piecewise_encoding_is_finite_and_clipped(self):
        x=np.array([[0.,3.],[1.,3.],[2.,3.],[4.,3.]])
        encoder=PiecewiseLinearEncoding.fit(x,np.array([0,0,1,1]),bins=4)
        encoded=encoder(torch.tensor([[-100.,3.],[100.,3.]],dtype=torch.float32))
        self.assertTrue(torch.isfinite(encoded).all())
        self.assertTrue(((encoded>=0)&(encoded<=1)).all())


if __name__=='__main__':
    unittest.main()
