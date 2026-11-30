# XOR512: new bidirectional component comparisons

Status: **complete**. 16/16 new fits; zero reused outcomes.

One shared pair of previously observed input datasets, new paired initialization/sampler seeds, 24,000 updates and 1,728,000 training examples per fit. All baselines trained anew. Primary outcome: Recall@2, with unchanged native readout inside each method family.

## Changing LassoNet toward ours

| Arm | Instance 1 [tie bounds] | Instance 2 [tie bounds] | Mean |
|---|---:|---:|---:|
| L_native | 100% [100%,100%] | 0% [0%,0%] | 50% |
| L_affine | 100% [100%,100%] | 0% [0%,0%] | 50% |
| L_adam | 100% [100%,100%] | 100% [100%,100%] | 100% |
| L_delayed | 100% [100%,100%] | 0% [0%,0%] | 50% |

Each changed arm is compared with the newly trained native baseline on the same instance. A tie interval or a failed native reference can prevent a necessity conclusion.

## Changing ours toward LassoNet

| Arm | Instance 1 [tie bounds] | Instance 2 [tie bounds] | Mean |
|---|---:|---:|---:|
| O_native | 0% [0%,0%] | 0% [0%,0%] | 0% |
| O_zscore | 0% [0%,0%] | 0% [0%,0%] | 0% |
| O_switch | 0% [0%,0%] | 0% [0%,0%] | 0% |
| O_frequent | 0% [0%,0%] | 0% [0%,0%] | 0% |

Each changed arm is compared with the newly trained native baseline on the same instance. A tie interval or a failed native reference can prevent a necessity conclusion.

## Paired component effects

| Contrast | Instance | Delta (pp) | Tie interval (pp) |
|---|---:|---:|---:|
| scaling_O_to_L | 1 | +0 | [+0,+0] |
| scaling_O_to_L | 2 | +0 | [+0,+0] |
| scaling_L_to_O | 1 | +0 | [+0,+0] |
| scaling_L_to_O | 2 | +0 | [+0,+0] |
| optimizer_O_to_L | 1 | +0 | [+0,+0] |
| optimizer_O_to_L | 2 | +100 | [+100,+100] |
| optimizer_L_to_O | 1 | +0 | [+0,+0] |
| optimizer_L_to_O | 2 | +0 | [+0,+0] |
| cadence_O_to_L | 1 | +0 | [+0,+0] |
| cadence_O_to_L | 2 | +0 | [+0,+0] |
| cadence_L_to_O | 1 | +0 | [+0,+0] |
| cadence_L_to_O | 2 | +0 | [+0,+0] |

Scaling: train-only z-score versus 2x-1. Optimizer: continuous Adam versus Adam300 then SGD momentum .9. Cadence: every-update versus every-ten-update regularizer operation. In L_delayed the prox coefficient sums over ten steps; hierarchy can be violated between joint projections. This is a cadence intervention, not a scalar ADMM transplant.

LassoNet uses official 0.0.20 model/prox with the documented zero-norm guard in a fixed-budget loop; 300 dense updates plus 395 lambda points of 60 updates, with no early stopping. Its native group-L1 remains inside LassoNet. Our arms retain RatioNorm without a standalone L1, C=.01, rho1, lr.001, square inputs and final nonzero |g| readout.

LassoNet primary readout is first-removal point; unremoved features tie above removed ones. Its secondary last-nonempty norm readout is reported separately, never selected after outcomes. Trajectory norm rankings are diagnostics and are not the primary LassoNet removal readout. Equal updates/examples are not equal FLOPs or wall time. Two observed datasets do not establish a general law or new defaults.

| LassoNet arm | Instance | Secondary Recall@2 [bounds] | Censored features | Guard activations |
|---|---:|---:|---:|---:|
| L_native | 1 | 100% [100%,100%] | 0 | 0 |
| L_native | 2 | 100% [100%,100%] | 0 | 0 |
| L_affine | 1 | 100% [100%,100%] | 0 | 0 |
| L_affine | 2 | 50% [0%,50%] | 0 | 0 |
| L_adam | 1 | 100% [100%,100%] | 0 | 0 |
| L_adam | 2 | 100% [100%,100%] | 0 | 0 |
| L_delayed | 1 | 100% [100%,100%] | 0 | 0 |
| L_delayed | 2 | 50% [0%,50%] | 0 | 0 |

![Primary Recall@2](figures/recall.png)
![True-feature ranks](figures/true_feature_ranks.png)
![Instantaneous norm Recall@2](figures/norm_recall.png)
