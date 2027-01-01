import unittest
from unittest.mock import patch
import torch
from studies.feature_ranking import run_rtdl_matched as run
from studies.feature_ranking import report_rtdl_matched as report


class MatchedInputs(unittest.TestCase):
    def test_raw_endpoint_keeps_only_original_raw_slots(self):
        torch.manual_seed(0)
        source=run.shared.make_gaussian_model(3,5,hidden_width=16)
        raw=run.RawEndpoint(source)
        self.assertEqual(raw.endpoint[0].in_features,3*4+16+4)
        self.assertEqual(raw.column_norm().shape,(3,))
        original=source.endpoint[0].weight[:,:3*32].reshape(16,3,8,4)[:,:,-1,:].flatten(1)
        self.assertTrue(torch.equal(raw.endpoint[0].weight[:,:12],original))
        self.assertTrue(torch.equal(raw.endpoint[0].weight[:,12:],source.endpoint[0].weight[:,96:]))
        for a,b in zip(raw.endpoint[1:].parameters(),source.endpoint[1:].parameters()):
            self.assertTrue(torch.equal(a,b))

    def test_raw_classifier_preserves_pretrained_raw_backbone(self):
        torch.manual_seed(0)
        raw=run.RawEndpoint(run.shared.make_gaussian_model(3,5,hidden_width=16))
        with patch.object(torch.nn.Module,'cuda',lambda self:self):
            classifier=run.categorical_model(raw,True)
        self.assertTrue(torch.equal(classifier.backbone.endpoint[0].weight,raw.endpoint[0].weight))
        self.assertTrue(torch.equal(classifier.gate,raw.gate))
        self.assertEqual(classifier.backbone.endpoint[-1].out_features,5)
        self.assertEqual(raw.endpoint[-1].out_features,4)

    def test_raw_cached_and_direct_basis_match(self):
        x=torch.randn(4,3)
        t=torch.rand(4,1)
        direct=run.raw_basis(x,t)
        with run.spatial_mode(True):
            cached=(run.shared.spatial(x)[...,None]*run.shared.core.temporal_basis(t)[:,None,None,:]).flatten(-2)
            self.assertTrue(torch.equal(direct,cached))
        self.assertEqual(run.shared.spatial(x).shape,(4,3,8))

    def test_all_methods_and_budgets_are_explicit(self):
        self.assertEqual(len(run.METHODS),16)
        self.assertEqual(len(set(run.METHODS)),16)
        self.assertEqual(len(run.SETS)*len(run.METHODS)*3,336)

    def test_calibration_reads_grad_enabled_gate_under_no_grad(self):
        model=run.shared.make_gaussian_model(3,5,hidden_width=16)
        self.assertTrue(model.gate.requires_grad)
        with torch.no_grad():
            grid=run.base.flow_penalties(model)
        self.assertEqual(len(grid),3)
        self.assertTrue(all(float(v)>0 for v in grid))

    def test_score_audit_uses_absolute_gate_and_stable_ties(self):
        record=dict(gate=[-1.,1.],A=[2.,2.],scores=[2.,2.],columns=[0])
        report.validate_score(record,1)
        record['columns']=[1]
        with self.assertRaisesRegex(ValueError,'Wrong selected columns'):
            report.validate_score(record,1)

    def test_score_audit_rejects_a_different_ranking_rule(self):
        record=dict(gate=[1.,2.],A=[2.,1.],scores=[1.,2.],columns=[1])
        with self.assertRaisesRegex(ValueError,'Score differs'):
            report.validate_score(record,1)


if __name__=='__main__':
    unittest.main()
