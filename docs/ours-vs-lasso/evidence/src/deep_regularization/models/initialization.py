"""Restore the existing raw Linear draw before canonical column normalization.

Source-verified legacy ingredient: default Kaiming-uniform weights with raw
factors one. This migrates the initialization rule, not the 8384-term legacy
dimensions or its independently gated polynomial representation. Local square
columns remain zero. No labels, data statistics, or scale hyperparameter.
"""
from __future__ import annotations

import math
import torch

POLICY = "restore_same_seed_raw_linear_draw_before_column_normalization_v1"


def restored_weight(weight, seed):
    if weight.device.type != "cpu" or weight.ndim not in (2,3):
        raise ValueError("CPU initial raw matrix or two-channel parent block required")
    if weight.ndim == 3 and (weight.shape[2] != 2 or torch.count_nonzero(weight[:,:,1])):
        raise ValueError("Only unchanged zero-square starts supported")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    linear = torch.empty(weight.shape[:2],dtype=weight.dtype)
    torch.nn.init.kaiming_uniform_(linear,a=math.sqrt(5),generator=generator)
    normalized = linear/torch.linalg.vector_norm(linear,dim=0)[None,:]
    current = weight if weight.ndim == 2 else weight[:,:,0]
    torch.testing.assert_close(current,normalized,rtol=3e-7,atol=3e-7)
    if weight.ndim == 2:
        return linear
    block = torch.zeros_like(weight)
    block[:,:,0] = linear
    return block


def apply_default_weight(model,seed,state_hash,enabled=True):
    before = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    rng = torch.get_rng_state().clone()
    if not torch.equal(model.gate.detach(),torch.ones_like(model.gate)):
        raise ValueError("Do not combine default-weight initialization with gate rescaling")
    old_g = model.get_effective_gate().detach().cpu().clone()
    if enabled:
        with torch.no_grad():
            model.first_raw_weight.copy_(restored_weight(model.first_raw_weight.detach(),seed))
    after = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    new_g = model.get_effective_gate().detach().cpu().clone()
    checks = {
        "global_cpu_rng_unchanged":torch.equal(rng,torch.get_rng_state()),
        "all_other_state_exact":all(torch.equal(before[k],after[k]) for k in before if k != "first_raw_weight"),
        "raw_factors_one":torch.equal(model.gate,torch.ones_like(model.gate)),
        "effective_gate_is_actual_scale":torch.equal(new_g,model.first_raw_weight_norm.detach().cpu()),
        "finite_nonzero_scales":bool(torch.isfinite(new_g).all() and (new_g>0).all()),
    }
    if not all(checks.values()):
        raise RuntimeError(f"Default-weight restore failed: {checks}")
    info = {"policy":POLICY,"enabled":enabled,"seed":int(seed),"checks":checks,
            "pre_state_sha256":state_hash(before),"post_state_sha256":state_hash(after),
            "pre_effective_gate":old_g.tolist(),"post_effective_gate":new_g.tolist(),
            "boundary":"Initial function/amplitudes change; first-layer directions retained; not exact full-poly2 legacy initialization"}
    return info,{"pre_model":before,"post_model":after,"info":info}
