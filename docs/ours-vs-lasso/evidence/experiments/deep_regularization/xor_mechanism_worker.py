"""Experiment-local factorization bridge and bounded joint RatioNorm descent.

No edits to the canonical package or previous workers. The RatioNorm update
is a finite descent procedure, NOT an exact/global joint proximal operator.
"""
from contextlib import contextmanager
import math
import numpy as np
import torch

from experiments.deep_regularization import xor_structural_worker as old

OriginalOurs, OriginalLasso = old.Ours, old.Lasso
original_calibration, original_audit = old.calibration, old.audit_run


def ratio_value(beta):
    radii = torch.linalg.vector_norm(beta, dim=0)
    radius = torch.linalg.vector_norm(radii)
    return radii.sum() / radius if radius > 0 else beta.new_tensor(1.)


def joint_objective(beta, weights, center_beta, center_weights, alpha):
    return (.5 * ((beta-center_beta)**2).sum()
            + .5 * ((weights-center_weights)**2).sum() + alpha*ratio_value(beta))


@torch.no_grad()
def joint_ratio_descent(center_beta, center_weights, alpha, *, M=10.,
                        max_iterations=3, max_backtracks=10, stats=None):
    """Majorization-tested iterations using official group-L1/hierarchy prox.

    At anchor b with r=||b||F,s=sum_j||b_j||2, majorize alpha*R by
      alpha/r*S(b') - alpha*s/r^3 <b,b'-b>
                       + L/2 (||b'-b||^2+||W'-W||^2).
    The inequality is CHECKED at each candidate, as is actual prox-objective
    descent. Rejected proposals never reach the network. The all-zero feasible
    candidate uses the canonical Rbar(0)=1. No global optimality claim.
    """
    if alpha < 0 or not math.isfinite(alpha):
        raise ValueError('Invalid RatioNorm coefficient')
    if not torch.isfinite(center_beta).all() or not torch.isfinite(center_weights).all():
        raise ValueError('Nonfinite center')
    if torch.count_nonzero(center_beta)==0 and torch.count_nonzero(center_weights)==0:
        # Rbar >= 1 makes the zero/zero center an analytic global minimizer.
        return center_beta.clone(),center_weights.clone(),dict(initial_objective=float(alpha),
            final_objective=float(alpha),accepted_iterations=0,backtracks=0,rejected_iterations=0,
            zero_selected=False,accepted_objectives=[],majorization_slacks=[],max_violation=0.,alpha=float(alpha))
    beta, weights = old.stable_boundary_prox(center_beta, center_weights,
        lambda_=0., lambda_bar=0., M=M, stats=stats)
    initial = joint_objective(beta, weights, center_beta, center_weights, alpha)
    cert = dict(initial_objective=float(initial), accepted_iterations=0,
                backtracks=0, rejected_iterations=0, zero_selected=False,
                accepted_objectives=[], majorization_slacks=[])
    if alpha:
        for _ in range(max_iterations):
            radius = torch.linalg.vector_norm(beta)
            if radius == 0:
                break
            s = torch.linalg.vector_norm(beta, dim=0).sum()
            curvature = max(float(2*alpha*s/radius**3), 1e-8)
            before = joint_objective(beta, weights, center_beta, center_weights, alpha)
            accepted = False
            for attempt in range(max_backtracks):
                c = alpha*s/radius**3
                bcenter = (center_beta+(curvature+c)*beta)/(1+curvature)
                wcenter = (center_weights+curvature*weights)/(1+curvature)
                b, w = old.stable_boundary_prox(bcenter, wcenter,
                    lambda_=float(alpha/radius/(1+curvature)), lambda_bar=0., M=M, stats=stats)
                distance = ((b-beta)**2).sum()+((w-weights)**2).sum()
                upper = alpha/radius*torch.linalg.vector_norm(b,dim=0).sum()
                upper = upper-c*(beta*(b-beta)).sum()+curvature/2*distance
                penalty = alpha*ratio_value(b)
                after = joint_objective(b,w,center_beta,center_weights,alpha)
                # Only floating-point roundoff is allowed, not a scientific tolerance.
                tol = 32*torch.finfo(beta.dtype).eps*max(1.,abs(float(before)),abs(float(upper)))
                if torch.isfinite(after) and float(penalty-upper)<=tol and float(after-before)<=tol:
                    beta,weights=b,w
                    cert['accepted_iterations']+=1
                    cert['accepted_objectives'].append(float(after))
                    cert['majorization_slacks'].append(float(upper-penalty))
                    accepted=True
                    break
                cert['backtracks']+=1
                curvature*=2
            if not accepted:
                cert['rejected_iterations']+=1
                break
        zero_b,zero_w=torch.zeros_like(beta),torch.zeros_like(weights)
        zero=joint_objective(zero_b,zero_w,center_beta,center_weights,alpha)
        if zero < joint_objective(beta,weights,center_beta,center_weights,alpha):
            beta,weights=zero_b,zero_w
            cert['zero_selected']=True
    final=joint_objective(beta,weights,center_beta,center_weights,alpha)
    violation=float((weights.abs().amax(0)-M*torch.linalg.vector_norm(beta,dim=0)).clamp_min(0).max())
    if not torch.isfinite(final) or violation>2e-5:
        raise FloatingPointError('Invalid bounded joint RatioNorm update')
    cert.update(final_objective=float(final),max_violation=violation,alpha=float(alpha))
    return beta,weights,cert


class Ours(OriginalOurs):
    def coordinate(self):
        values=super().coordinate()
        return values.abs() if self.job.get('absolute_coordinate',False) else values


class Lasso(OriginalLasso):
    @torch.no_grad()
    def prox(self,coefficient,stats):
        if self.job.get('joint_algorithm')!='ratio_descent':
            return super().prox(coefficient,stats)
        shape=self.blocks().shape
        flat=self.blocks().permute(0,2,1).reshape(-1,self.job['p'])
        beta,weights,cert=joint_ratio_descent(self.base.skip.weight,flat,coefficient,
            max_iterations=self.job['inner_iterations'],max_backtracks=self.job['max_backtracks'],stats=stats)
        self.base.skip.weight.copy_(beta)
        self.set_blocks(weights.reshape(shape[0],shape[2],shape[1]).permute(0,2,1))
        cert['step']=len(stats.setdefault('ratio_steps',[]))+1
        stats['ratio_steps'].append(cert)
        return dict(max_violation=cert['max_violation'],coefficient=coefficient)


def calibration(model,job):
    if job.get('joint_algorithm')!='ratio_descent' and not job.get('gradient_calibration'):
        return original_calibration(model,job)
    beta=model.base.skip.weight.detach()
    g=torch.linalg.vector_norm(beta,dim=0)
    radius=torch.linalg.vector_norm(g)
    # Gradient of S(beta)/||beta||F, including all output logits.
    gradient=beta*(1/(radius*g.clamp_min(torch.finfo(g.dtype).tiny))-g.sum()/radius**3)
    norm=float(torch.linalg.vector_norm(gradient))
    if norm<=1e-10:
        raise ValueError('Initial RatioNorm gradient cannot be calibrated')
    factor=math.sqrt(int((g>0).sum()))/norm*job.get('penalty_multiplier',1.)
    return dict(initial_coordinate_norm=float(radius),coefficient_factor=factor,
                initial_ratio_gradient_norm=norm,
                policy='match initial penalty gradient Frobenius norm, times frozen multiplier; no outcome calibration')


def audit_run(folder,job,replay=False):
    result=original_audit(folder,job,replay=replay and job.get('joint_algorithm')!='ratio_descent')
    if job.get('joint_algorithm')!='ratio_descent':
        return result
    import json
    from pathlib import Path
    folder=Path(folder)
    stats=json.loads((folder/'guard.json').read_text(encoding='utf-8'))
    steps=stats['ratio_steps']
    if len(steps)!=job['updates']:
        raise ValueError('Incomplete joint descent certificates')
    for i,c in enumerate(steps):
        tol=64*np.finfo(np.float32).eps*max(1,abs(c['initial_objective']))
        if (c['step']!=i+1 or c['final_objective']>c['initial_objective']+tol
            or c['max_violation']>2e-5 or c['accepted_iterations']>job['inner_iterations']
            or len(c['accepted_objectives'])!=c['accepted_iterations']
            or len(c['majorization_slacks'])!=c['accepted_iterations']):
            raise ValueError('Invalid joint descent certificate')
    samples=torch.load(folder/'samples.pt',weights_only=False,map_location='cpu')
    if replay:
        for sample in samples:
            w=sample['before_blocks'];shape=w.shape
            b,a,_=joint_ratio_descent(sample['before_selector'],w.permute(0,2,1).reshape(-1,job['p']),sample['alpha'],
                max_iterations=job['inner_iterations'],max_backtracks=job['max_backtracks'])
            a=a.reshape(shape[0],shape[2],shape[1]).permute(0,2,1)
            torch.testing.assert_close(b,sample['after_selector'],rtol=2e-5,atol=2e-6)
            torch.testing.assert_close(a,sample['after_blocks'],rtol=2e-5,atol=2e-6)
    result.update(joint_descent_certificates=len(steps),joint_sample_replays=len(samples))
    return result


@contextmanager
def installed():
    saved=old.Ours,old.Lasso,old.calibration,old.audit_run
    old.Ours,old.Lasso,old.calibration,old.audit_run=Ours,Lasso,calibration,audit_run
    try:
        yield
    finally:
        old.Ours,old.Lasso,old.calibration,old.audit_run=saved


def run_job(path,output,job,deadline):
    with installed():
        return old.run_job(path,output,job,deadline)
