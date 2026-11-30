# XOR512: components at equal update budgets

Status: **complete**; 16/16 accepted jobs.

Two fresh datasets, 720 fit rows, batch72, exactly24,000 updates and1,728,000 examples per completed arm. No validation/support-driven stopping. Current: C=.01,rho1,lr.001.

| Arm | Instance1 Recall@2 [tie bounds] | Instance2 | Mean |
|---|---:|---:|---:|
| lasso_reference | 100% [100%,100%] | 100% [100%,100%] | 100% |
| lasso_affine | 100% [100%,100%] | 100% [100%,100%] | 100% |
| lasso_no_skip | 100% [100%,100%] | 100% [100%,100%] | 100% |
| lasso_no_hierarchy | 100% [0%,100%] | 100% [0%,100%] | 100% |
| lasso_reset_optimizer | 100% [100%,100%] | 100% [100%,100%] | 100% |
| lasso_cold_restart | 0% [0%,0%] | 0% [0%,0%] | 0% |
| current_affine | 0% [0%,0%] | 0% [0%,0%] | 0% |
| current_zscore | 0% [0%,0%] | 0% [0%,0%] | 0% |

| Paired intervention minus control | Instance | Delta (pp) | Tie interval (pp) |
|---|---:|---:|---:|
| remove_zscore | 1 | +0 | [+0,+0] |
| remove_zscore | 2 | +0 | [+0,+0] |
| remove_skip | 1 | +0 | [+0,+0] |
| remove_skip | 2 | +0 | [+0,+0] |
| remove_hierarchy | 1 | +0 | [-100,+0] |
| remove_hierarchy | 2 | +0 | [-100,+0] |
| reset_momentum | 1 | +0 | [+0,+0] |
| reset_momentum | 2 | +0 | [+0,+0] |
| remove_weight_continuation | 1 | -100 | [-100,-100] |
| remove_weight_continuation | 2 | -100 | [-100,-100] |
| transfer_zscore | 1 | +0 | [+0,+0] |
| transfer_zscore | 2 | +0 | [+0,+0] |
| whole_pipeline_gap | 1 | +100 | [+100,+100] |
| whole_pipeline_gap | 2 | +100 | [+100,+100] |

All LassoNet arms use official0.0.20 model/prox plus the unchanged zero-norm guard in a NEW fixed-budget loop:30 dense Adam epochs and395 points with6 SGD epochs each. Lambda=3.2768*1.02^point. No early stopping/backtracking; continue scheduled updates after zero support. This is not the original full-path reference. Equal updates/examples do not equal FLOPs/wall time; architectures and primary readouts differ across method families.
No-skip retains selection/hierarchy. No-hierarchy keeps group-L1 on skip coefficients but leaves nonlinear input weights unconstrained. Reset-optimizer resets SGD at each path point. Cold-restart additionally restores the same dense weights: compare it to reset-optimizer to isolate weight continuation.
Primary LassoNet readout: first-removal point; unremoved features tie above removed features (censored). Current: final absolute effective gate. Secondary LassoNet readout below is last nonempty path-point skip norm, selected without truth. Do not pick the better readout after outcomes. Incomplete/tied contrasts cannot establish superiority. Component necessity is interpretable only if the controlled reference recovers on that instance. Two fresh instances do not establish a general law or defaults.

| LassoNet job | Primary Recall@2 | Last-nonempty Recall@2 [bounds] | Censored | Adapter activations |
|---|---:|---:|---:|---:|
| xor512_i1_lasso_reference | 100% | 100% [100%,100%] | 0 | 0 |
| xor512_i2_lasso_reference | 100% | 100% [100%,100%] | 0 | 0 |
| xor512_i1_lasso_affine | 100% | 100% [100%,100%] | 0 | 0 |
| xor512_i2_lasso_affine | 100% | 100% [100%,100%] | 0 | 0 |
| xor512_i1_lasso_no_skip | 100% | 100% [100%,100%] | 0 | 22077 |
| xor512_i2_lasso_no_skip | 100% | 100% [100%,100%] | 0 | 21942 |
| xor512_i1_lasso_no_hierarchy | 100% | 100% [0%,100%] | 0 | 0 |
| xor512_i2_lasso_no_hierarchy | 100% | 100% [0%,100%] | 0 | 0 |
| xor512_i1_lasso_reset_optimizer | 100% | 100% [100%,100%] | 0 | 0 |
| xor512_i2_lasso_reset_optimizer | 100% | 100% [100%,100%] | 0 | 0 |
| xor512_i1_lasso_cold_restart | 0% | 0% [0%,0%] | 0 | 0 |
| xor512_i2_lasso_cold_restart | 0% | 50% [0%,50%] | 0 | 0 |

![Recall@2](figures/recall.png)
