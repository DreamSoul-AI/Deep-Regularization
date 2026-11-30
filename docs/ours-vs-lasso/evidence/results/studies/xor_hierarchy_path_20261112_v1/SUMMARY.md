# XOR512: hierarchy plus increasing RatioNorm penalty

Status: **complete**; 8/8 new fits and 4 reused controls.

Recall@2 only. The same two previously observed datasets; no new independent confirmation. Each arm has24,000 updates,2400epochs,batch72,rho1,lr.001. M10 remains primary; no M selection.
Penalty is C(t)*RatioNorm(z), with the original signed prox, not standalone L1. RatioNorm itself is ||z||1/||z||2 (R(0)=1). All weights, Adam moments and z/u continue.
Ramp: C=0 for360epochs (consensus and hierarchy remain);1800 log-spaced values .0001 to1;240epochs at1. Fixed-endpoint control: C=1 throughout. No truth-driven stopping or path readout.

| Arm | Instance1 Recall@2 [bounds] | Instance2 | Mean |
|---|---:|---:|---:|
| current_C001 | 0% [0%,0%] | 0% [0%,0%] | 0% |
| hierarchy_C001 | 0% [0%,0%] | 0% [0%,0%] | 0% |
| current_fixed1 | 0% [0%,0%] | 0% [0%,0%] | 0% |
| hierarchy_fixed1 | 0% [0%,0%] | 0% [0%,0%] | 0% |
| current_ramp | 0% [0%,0%] | 0% [0%,0%] | 0% |
| hierarchy_ramp | 0% [0%,0%] | 0% [0%,0%] | 0% |

| Contrast | Instance | Delta (pp) | Tie bounds (pp) |
|---|---:|---:|---:|
| hierarchy_schedule | 1 | +0 | [+0,+0] |
| hierarchy_schedule | 2 | +0 | [+0,+0] |
| current_schedule | 1 | +0 | [+0,+0] |
| current_schedule | 2 | +0 | [+0,+0] |
| whole_transfer_ramp | 1 | +0 | [+0,+0] |
| whole_transfer_ramp | 2 | +0 | [+0,+0] |
| whole_transfer_fixed1 | 1 | +0 | [+0,+0] |
| whole_transfer_fixed1 | 2 | +0 | [+0,+0] |
| hierarchy_recipe | 1 | +0 | [+0,+0] |
| hierarchy_recipe | 2 | +0 | [+0,+0] |
| current_recipe | 1 | +0 | [+0,+0] |
| current_recipe | 2 | +0 | [+0,+0] |
| hierarchy_strength | 1 | +0 | [+0,+0] |
| hierarchy_strength | 2 | +0 | [+0,+0] |
| current_strength | 1 | +0 | [+0,+0] |
| current_strength | 2 | +0 | [+0,+0] |
| whole_transfer_by_schedule | 1 | +0 | [+0,+0] |
| whole_transfer_by_schedule | 2 | +0 | [+0,+0] |

The primary within-hierarchy contrast is ramp minus fixed1. Whole-transfer comparisons also change parameterization/readout: current final|g| versus hierarchy final|theta|. Their difference-in-differences is not a pure hierarchy interaction.
All-zero scores select no features; exact positive ties retain bounds. Incomplete/tied evidence cannot establish a definitive ranking. Two observed instances and one schedule cannot establish a general law, best schedule or defaults. Equal updates do not equal FLOPs/time. Original studies and plots remain unchanged.

| Job | Projection calls | Changed-column events |
|---|---:|---:|
| xor512_i1_current | 0 | 0 |
| xor512_i2_current | 0 | 0 |
| xor512_i1_hierarchy_M10 | 24000 | 11347705 |
| xor512_i2_hierarchy_M10 | 24000 | 11218599 |
| xor512_i1_hierarchy_ramp | 24000 | 5901033 |
| xor512_i2_hierarchy_ramp | 24000 | 5737103 |
| xor512_i1_hierarchy_fixed1 | 24000 | 11267106 |
| xor512_i2_hierarchy_fixed1 | 24000 | 10796954 |
| xor512_i1_current_ramp | 0 | 0 |
| xor512_i2_current_ramp | 0 | 0 |
| xor512_i1_current_fixed1 | 0 | 0 |
| xor512_i2_current_fixed1 | 0 | 0 |

Projection activity is an intervention check, not a success metric.

![Recall@2](figures/recall.png)

![Predetermined schedules](figures/schedules.png)
