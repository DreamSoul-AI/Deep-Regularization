"""Experiment-local independent-selector hierarchy; never changes package defaults.

min BCE(f_A(x),y) + C RatioNorm(z), theta=z,
    max_{h,c}|A[h,j,c]| <= M |theta[j]|.
Adam updates the smooth augmented objective, then an exact Euclidean projection
enforces the hierarchy. The epoch-end signed RatioNorm z/dual updates are
unchanged. Projected Adam is a finite heuristic, not an exact neural solve.
"""
from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F

from deep_regularization.models.gated_mlp import GatedMLP
from deep_regularization.training.admm import ADMMRatioNorm


class IndependentSelectorMLP(GatedMLP):
    """Same local-square predictor; independent theta replaces factorized s."""

    def __init__(self, original):
        nn.Module.__init__(self)
        for key in ('input_size', 'latent_size', 'input_mode', 'block_channels', '_config_spec'):
            setattr(self, key, deepcopy(getattr(original, key)))
        self.first_raw_weight = nn.Parameter(original.first_raw_weight.detach().clone()
                                             * original.gate.detach()[None, :, None])
        self.first_bias = nn.Parameter(original.first_bias.detach().clone())
        self.layers = deepcopy(original.layers)
        self.gate = nn.Parameter(original.effective_gates().detach().clone())

    @property
    def spec(self):
        value = super().spec
        value['experimental_identity'] = 'independent_selector_local_square_v1'
        value['selector_definition'] = 'theta is independent; predictor uses A, not theta*A'
        return value

    def effective_gates(self):
        # Compatibility accessor; explicit experiment identity prevents a g claim.
        return self.gate

    def first_hidden(self, x):
        return torch.relu(F.linear(x[:, :, 0], self.first_raw_weight[:, :, 0], self.first_bias)
                          + F.linear(x[:, :, 1], self.first_raw_weight[:, :, 1]))


def project_hierarchy(theta, weights, M):
    """Exact signed-scalar/block Euclidean projection, solved radially in float64.

For a=|theta| and descending b=sort(|A|), the radius minimizes
 .5(t-a)^2 + .5 sum(max(b-M*t,0)^2), t>=0.
In active interval q, t=(a+M*sum(b[:q]))/(1+q*M*M).
At theta=0 the two signs tie; deterministically choose positive. No epsilon
division by theta and no arbitrary pruning threshold are needed.
"""
    if M <= 0 or not math.isfinite(M):
        raise ValueError('M must be finite and positive')
    if theta.ndim != 1 or weights.ndim != 3 or weights.shape[1] != len(theta):
        raise ValueError('Expected scalar selector and [hidden,feature,channel] weights')
    if not torch.isfinite(theta).all() or not torch.isfinite(weights).all():
        raise FloatingPointError('Nonfinite hierarchy input')
    a = theta.double().abs()
    block = weights.detach().permute(0, 2, 1).reshape(-1, len(theta)).double()
    b = block.abs().sort(dim=0, descending=True).values
    zero = torch.zeros_like(a)[None]
    q = torch.arange(len(b)+1, device=theta.device, dtype=torch.float64)[:, None]
    # Fixed-order scan: CUDA cumsum is disallowed by strict determinism in the
    # pinned Torch runtime. Pairwise additions avoid changing that policy.
    prefix = b
    offset = 1
    while offset < len(b):
        prefix = torch.cat((prefix[:offset], prefix[offset:]+prefix[:-offset]))
        offset *= 2
    radii = (a[None]+M*torch.cat((zero, prefix)))/(1+q*M*M)
    lower = torch.cat((b, zero))
    index = (lower > M*radii).sum(dim=0, keepdim=True)
    radius = radii.gather(0, index).squeeze(0)
    signed = torch.where(theta >= 0, radius, -radius).to(theta.dtype)
    clipped = block.sign()*torch.minimum(block.abs(), M*radius[None])
    projected = clipped.reshape(weights.shape[0], weights.shape[2], len(theta)).permute(0, 2, 1).to(weights.dtype)
    # Stationarity for the convex radial problem is an independent certificate.
    derivative = radius-a-M*torch.clamp(b-M*radius[None], min=0).sum(dim=0)
    relative_kkt = derivative.abs()/(1+a+M*b.sum(dim=0))
    violation = torch.clamp(projected.abs().amax(dim=(0, 2))-M*signed.abs(), min=0)
    diag = dict(max_radial_kkt=float(relative_kkt.max()), max_violation=float(violation.max()),
                changed_columns=int((b[0] > M*a).sum()), zero_input_selectors=int((theta == 0).sum()))
    if diag['max_radial_kkt'] > 1e-12 or diag['max_violation'] > 2e-6:
        raise FloatingPointError(f'Hierarchy certificate failed: {diag}')
    return signed, projected, diag


class HierarchyADMM(ADMMRatioNorm):
    algorithm_id = 'independent_selector_projected_adam_admm_v1'
    target_identity = 'independent_signed_selector_v1'

    def __init__(self, model, algorithm_config, training_config, M):
        super().__init__(model, algorithm_config, training_config)
        self.M = M
        self.projection_calls = 0
        self.samples = []
        self.epoch_diagnostics = []
        # A post-step hook leaves the package's neural loop and Adam state intact.
        self.optimizer.register_step_post_hook(self._project_after_step)

    @torch.no_grad()
    def _project_after_step(self, optimizer, args, kwargs):
        if self.M is None:
            return
        self.projection_calls += 1
        step = self.projection_calls
        sample_steps = {1, 10, 100, 1000, self.training_config['epochs']*10//2,
                        self.training_config['epochs']*10}
        sample = None
        if step in sample_steps:
            sample = dict(step=step, before_theta=self.model.gate.detach().cpu().clone(),
                          before_weights=self.model.first_raw_weight.detach().cpu().clone())
        theta, weights, diag = project_hierarchy(self.model.gate, self.model.first_raw_weight, self.M)
        self.model.gate.copy_(theta)
        self.model.first_raw_weight.copy_(weights)
        self.epoch_diagnostics.append(diag)
        if sample is not None:
            sample.update(after_theta=theta.cpu().clone(), after_weights=weights.cpu().clone(), diagnostics=diag)
            self.samples.append(sample)

    def _after_neural_block(self):
        row = super()._after_neural_block()
        ds = self.epoch_diagnostics
        row['hierarchy'] = dict(M=self.M, calls=len(ds), cumulative_calls=self.projection_calls,
            changed_columns=sum(d['changed_columns'] for d in ds),
            zero_input_selectors=sum(d['zero_input_selectors'] for d in ds),
            max_violation=max((d['max_violation'] for d in ds), default=0.),
            max_radial_kkt=max((d['max_radial_kkt'] for d in ds), default=0.))
        self.epoch_diagnostics = []
        return row
