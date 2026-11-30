# XOR512: hierarchy continuation and combined comparison

Status: **complete**; 8/8 accepted jobs.

Six unchanged parent fits are reused; only the two previously unstarted M=1 fits are newly trained. The two datasets were fresh in the parent and are reused here, not new independent confirmation. The stopped parent remains unchanged. Recall@2 only. Two datasets, 720 fit rows, batch72, 2,400 epochs, 24,000 Adam updates and 1,728,000 examples per arm. Affine/local-square inputs; C=.01,rho=1,lr=.001. Continuous weights, Adam moments and z/u.

| Arm | Instance 1 Recall@2 [tie bounds] | Instance 2 | Mean |
|---|---:|---:|---:|
| current | 0% [0%,0%] | 0% [0%,0%] | 0% |
| uncoupled | 0% [0%,0%] | 0% [0%,0%] | 0% |
| hierarchy_M10 | 0% [0%,0%] | 0% [0%,0%] | 0% |
| hierarchy_M1 | 0% [0%,0%] | 0% [0%,0%] | 0% |

| Paired contrast | Instance | Delta (pp) | Tie interval (pp) |
|---|---:|---:|---:|
| coupling_M10 | 1 | +0 | [+0,+0] |
| coupling_M10 | 2 | +0 | [+0,+0] |
| coupling_M1 | 1 | +0 | [+0,+0] |
| coupling_M1 | 2 | +0 | [+0,+0] |
| transfer_M10 | 1 | +0 | [+0,+0] |
| transfer_M10 | 2 | +0 | [+0,+0] |
| transfer_M1 | 1 | +0 | [+0,+0] |
| transfer_M1 | 2 | +0 | [+0,+0] |
| parameterization | 1 | +0 | [+0,+0] |
| parameterization | 2 | +0 | [+0,+0] |
| strength | 1 | +0 | [+0,+0] |
| strength | 2 | +0 | [+0,+0] |

M=10 is the primary transfer; M=1 is a predeclared strength check, not outcome-selected tuning.
The current arm uses final |g| with g=s||W_j||F. Experimental arms use independent theta and direct neural weight blocks A; final |theta| is the predeclared readout. Initial predictor functions match within float32 rounding, not identical optimization geometry. No additive skip is introduced.
Only hierarchy versus uncoupled holds the new parameterization/readout fixed. Uncoupled theta has no supervised-gradient connection to A: it is a deliberate negative control, not a competitive selector. Compare each coupled arm to the current baseline as a whole-transfer test. A coupling benefit over this disconnected control does not by itself establish improvement over our current method.
Hierarchy: max|A_j|<=M|theta_j|, over both raw/square channels. Euclidean projection after every Adam step, with unchanged moments, followed by unchanged signed RatioNorm z/dual updates once per epoch. This is an experimental projected-Adam heuristic, not the original LassoNet optimizer or a global convergence/recovery guarantee.
Package nonzero-only Top-K is shared across all arms: fewer than K positive scores selects fewer features; all-zero scores give Recall@2=0. Exact positive-score boundary ties retain their bounds; ID tie-breaking is not learned recovery. No path-based readout or post-outcome epoch/readout selection. Only two independent instances; no universal best M/default promotion. Equal updates/examples do not equal FLOPs or wall time.

| Job | Projection calls | Changed-column events |
|---|---:|---:|
| xor512_i1_current | 0 | 0 |
| xor512_i2_current | 0 | 0 |
| xor512_i1_uncoupled | 0 | 0 |
| xor512_i2_uncoupled | 0 | 0 |
| xor512_i1_hierarchy_M10 | 24000 | 11347705 |
| xor512_i2_hierarchy_M10 | 24000 | 11218599 |
| xor512_i1_hierarchy_M1 | 24000 | 11206574 |
| xor512_i2_hierarchy_M1 | 24000 | 11088575 |

Projection events are intervention checks, not success metrics.

![Recall@2](figures/recall.png)
