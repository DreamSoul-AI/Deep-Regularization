"""CPU semantic tests; ranking efficacy must be measured on the real GPU stage."""
import unittest
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import torch
from torch import nn
from deprecated.semi_supervised_learning.ssl_labels import flow_class_probabilities,confidence_targets,masked_pseudo_ce,strong_view
from src.deep_regularization.discrete_label_flow import generate_classes


class StatePosterior(nn.Module):
    classes=2
    def forward(self,x,state,t):
        early=x.new_tensor([[.8,.2],[.1,.9]])[state]
        late=x.new_tensor([[.6,.4],[.2,.8]])[state]
        return torch.where(t<.5,early,late).log()


class SSLVolumeContracts(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)

    def test_flow_marginal_matches_exhaustive_two_step_distribution(self):
        model=StatePosterior();model.train();x=torch.zeros(7,3)
        p=flow_class_probabilities(model,x,steps=2,batch_size=3)
        torch.testing.assert_close(p,torch.tensor([[.39,.61]]).repeat(7,1))
        self.assertTrue(model.training);self.assertFalse(p.requires_grad)

    def test_flow_marginal_matches_original_sampler_frequencies(self):
        model=StatePosterior();x=torch.zeros(20000,1)
        values=generate_classes(model,x,rng=torch.Generator().manual_seed(35),steps=2)
        self.assertLess(abs(float(values.float().mean())-.61),.015)

    def test_no_confidence_on_true_label_observation(self):
        with self.assertRaises(TypeError):flow_class_probabilities(StatePosterior(),torch.zeros(3,1),y=torch.zeros(3))

    def test_masked_mean_and_teacher_stop_gradient(self):
        logits=torch.zeros(2,2,requires_grad=True)
        teacher=torch.tensor([[.99,.01],[.51,.49]],requires_grad=True)
        labels,mask=confidence_targets(teacher)
        loss=masked_pseudo_ce(logits,labels,mask)
        torch.testing.assert_close(loss,torch.tensor(2.).log()/2)
        loss.backward();self.assertIsNone(teacher.grad)
        self.assertEqual(float(logits.grad[1].abs().sum()),0.)

    def test_all_rejected_zero_loss_and_gradient(self):
        logits=torch.randn(4,2,requires_grad=True)
        labels,mask=confidence_targets(torch.full((4,2),.5))
        loss=masked_pseudo_ce(logits,labels,mask);loss.backward()
        self.assertEqual(float(loss.detach()),0.);self.assertEqual(float(logits.grad.abs().sum()),0.)

    def test_threshold_inclusive_and_invalid_probability_rejected(self):
        _,mask=confidence_targets(torch.tensor([[.95,.05]]));self.assertEqual(mask.tolist(),[1.])
        with self.assertRaises(ValueError):confidence_targets(torch.tensor([[float('nan'),0.]]))

    def test_view_does_not_mutate_x_or_random_stream(self):
        x=torch.zeros(2,3);n=torch.ones_like(x);std=torch.ones(3)
        rng=torch.random.get_rng_state();out=strong_view(x,std,n)
        torch.testing.assert_close(out,torch.full_like(x,.02));self.assertEqual(float(x.sum()),0.)
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))

    def test_nested_volume_shares_identical_prefix_and_separates_labels(self):
        from deprecated.semi_supervised_learning.ranking_ssl_volume_gpu import nested_aux
        pool=dict(x=torch.arange(48.).reshape(16,3),condition_y=torch.zeros(16,dtype=torch.long),
                  flow_labels=torch.ones(16,dtype=torch.long),flow_mask=torch.arange(16)%2,
                  feature_std=torch.ones(3))
        a=nested_aux(pool,1,'flow_raw4');b=nested_aux(pool,1,'flow_raw16');s=nested_aux(pool,1,'flow_ssl4')
        self.assertEqual(a[0].data_ptr(),b[0].data_ptr());torch.testing.assert_close(a[0],b[0][:4])
        self.assertEqual(a[1].sum(),0);self.assertEqual(s[1].sum(),4)
        torch.testing.assert_close(s[2],pool['flow_mask'][:4])
        with self.assertRaises(ValueError):nested_aux(pool,2,'flow_raw16')

    def test_global_admm_cadence_does_not_add_segment_end_updates(self):
        from deprecated.semi_supervised_learning.ranking_ssl_volume_gpu import prox_due
        counts=[sum(prox_due(k) for k in range(offset+1,offset+2001)) for offset in (0,2000,4000)]
        self.assertEqual(counts,[62,63,63]);self.assertFalse(prox_due(2000))
        self.assertTrue(prox_due(6000));self.assertEqual(sum(counts),188)

    def test_report_selects_inner_loss_despite_better_truth_candidate_and_marks_missing(self):
        from deprecated.semi_supervised_learning import report_ssl_volume_gpu as report
        # A real serialization fixture, with two task-specific label files. No training/checkpoint substitute is claimed.
        import numpy as np
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);output=root/'report';cells=[]
            def put(path,data):path.write_text(json.dumps(data),encoding='utf-8')
            for task in ('ring','xor'):
                source=root/f'{task}.npz'
                np.savez(source,x=np.zeros((4,2048)),y=np.full(4,int(task=='xor')),
                    permutation=np.arange(2048),support=np.array([0,1]),train=np.array([0,1]),val=np.array([2]),test=np.array([3]))
                for seed in range(3):
                    for fold in range(6):cells.append(dict(name=f'{task}-seed{seed}-fold{fold}',task=task,seed=seed,fold=fold,
                        path=str(source),sha256=report.digest(source)))
            put(root/'cells.json',cells);put(root/'protocol.json',dict(dimension=2048,conditions=list(report.NAMES),extra_observed_x=0))
            folder=root/cells[0]['name'];folder.mkdir()
            for ci in range(3):
                score=np.full(2048,.01);score[:3]=[4.,1. if ci==1 else 3.,2.]
                order=np.argsort(-score,kind='stable');rank=np.empty(2048,dtype=int);rank[order]=np.arange(1,2049)
                row=dict(scores=score.tolist(),gate=np.ones(2048).tolist(),A=score.tolist(),truth_ranks=rank[:2].tolist(),
                    top2=order[:2].tolist(),top2_hits=int((rank[:2]<=2).sum()),weakest_truth_minus_strongest_noise=float(score[:2].min()-score[2:].max()))
                rounds=[dict(step=s,**deepcopy(row)) for s in (0,2000,4000,6000)];rounds[-1]['validation_loss']=[2.,1.,3.][ci]
                record=dict(condition='flow_real',c_index=ci,c=.001*(ci+1),z_updates=188,rounds=rounds,
                    validation_loss=rounds[-1]['validation_loss'],checkpoint=f'c{ci}.pt',checkpoint_sha256=str(ci),
                    seconds=1.,peak_allocated_bytes=100,pool_size=0,usage=dict(total_draws=0,accepted_draws=0,
                        visited_unique=0,accepted_unique=0,accepted_classes=[0,0]))
                put(folder/f'flow_real-c{ci}.json',record)
            put(folder/'flow_real.json',dict(c_index=1,selected_c=.002))
            put(folder/'flow_real-x-only.json',dict(selected_checkpoint_sha256='1',inner=dict(accuracy=.5),outer=dict(accuracy=.5)))
            with patch.object(report,'plot'):
                result=report.build(root,output,audit=False)
            self.assertEqual(result['status'],'partial');self.assertEqual(result['candidates'],3)
            self.assertEqual(result['selected_conditions'],1);self.assertEqual(len(result['missing']),287)
            group=result['results'][0];self.assertEqual(group['both_top2'],0);self.assertEqual(group['covered_not_selected'],1)
            with self.assertRaisesRegex(RuntimeError,'acceptance is incomplete'):report.require_complete(result)
            report.require_complete(dict(status='complete',candidates=864,selected_conditions=288,fully_paired_cases=36))

    def test_foreign_gpu_registration_rejects_without_cuda_or_physical_probe(self):
        from deprecated.semi_supervised_learning import ranking_ssl_volume_gpu as run
        with tempfile.TemporaryDirectory() as directory:
            args=SimpleNamespace(output=Path(directory),wait_for_resource=False)
            with patch.object(run.old,'ledger',return_value={'active':[{'batch':'other-owner-task'}]}), \
                 patch.object(run.subprocess,'run') as physical,patch.object(torch.cuda,'is_available') as cuda:
                with self.assertRaisesRegex(RuntimeError,'no CUDA initialized'):run.acquire(args,{'sources':{}})
            physical.assert_not_called();cuda.assert_not_called()
            self.assertEqual(json.loads((args.output/'waiting.json').read_text())['active'],['other-owner-task'])

    def test_duplicate_own_registration_rejected_before_any_cuda_probe(self):
        from deprecated.semi_supervised_learning import ranking_ssl_volume_gpu as run
        with tempfile.TemporaryDirectory() as directory:
            args=SimpleNamespace(output=Path(directory),wait_for_resource=False)
            with patch.object(run.old,'ledger',return_value={'active':[{'batch':run.BATCH}]}), \
                 patch.object(run.subprocess,'run') as physical:
                with self.assertRaisesRegex(RuntimeError,'do not duplicate'):run.acquire(args,{'sources':{}})
            physical.assert_not_called()

    def test_auto_grid_is_a_readout_without_trainable_norm_graph(self):
        from deprecated.semi_supervised_learning.ranking_ssl_volume_gpu import core,penalty_grid
        model=core.ConditionalLabelEndpoint(2)
        self.assertTrue(model.column_norm().requires_grad)
        grid=penalty_grid(model)
        self.assertEqual(len(grid),3);self.assertTrue(0<grid[0]<grid[1]<grid[2])
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_reused_noise_buffer_preserves_seed_and_values(self):
        from deprecated.semi_supervised_learning.ranking_ssl_volume_gpu import fill_view_noise
        storage=torch.empty(8,4,3);pointer=storage.data_ptr()
        for offset in (0,2000,4000):
            expected=torch.randn(storage.shape,generator=torch.Generator().manual_seed(8800+offset))
            actual=fill_view_noise(storage,offset)
            self.assertEqual(actual.data_ptr(),pointer);torch.testing.assert_close(actual,expected,rtol=0,atol=0)


if __name__=='__main__':unittest.main()
