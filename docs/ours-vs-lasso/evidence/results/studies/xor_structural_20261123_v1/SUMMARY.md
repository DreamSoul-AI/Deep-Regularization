# XOR512 reciprocal structural and progressive comparison

Status: **stopped_failure**. 14/50 newly trained fits; no reused outcomes.

Same two observed inputs; 24,000 updates and batch72 each. Primary endpoint: true-feature Recall@2 only.
Native LassoNet primary is first removal; our primary is final nonzero norm. Final/last-nonempty norms are predeclared secondary views, never replacements.

## LassoNet toward our implementation

| Arm | Stage | Instance 1 [tie bounds] | Instance 2 [tie bounds] | Mean |
|---|---:|---:|---:|---:|
| L_native | 1 | 100% [100%,100%] | 100% [100%,100%] | 100% |
| L_square | 1 | 0% [0%,0%] | 0% [0%,0%] | 0% |
| L_no_skip | 1 | 100% [100%,100%] | 100% [100%,100%] | 100% |
| L_no_hierarchy | 1 | 100% [0%,100%] | 100% [0%,100%] | 100% |
| L_fixed | 1 | pending | pending | pending |
| L_split_l1 | 1 | pending | pending | pending |
| L_split_ratio | 1 | pending | pending | pending |
| L_one_logit | 1 | pending | pending | pending |
| L_square_no_skip | 2 | pending | pending | pending |
| L_square_no_skip_no_hierarchy | 2 | pending | pending | pending |
| L_square_no_skip_no_hierarchy_fixed | 2 | pending | pending | pending |

Each single change is conditional on its recipient implementation. Bridge contrasts separate coupling or delivery from their necessary coordinate changes. The L1 arm in ours is a diagnostic only; the main method/progressive chain retain RatioNorm.

## Our method toward LassoNet

| Arm | Stage | Instance 1 [tie bounds] | Instance 2 [tie bounds] | Mean |
|---|---:|---:|---:|---:|
| O_native | 1 | 0% [0%,0%] | 0% [0%,0%] | 0% |
| O_raw | 1 | 0% [0%,0%] | 0% [0%,0%] | 0% |
| O_skip | 1 | 0% [0%,0%] | 0% [0%,0%] | 0% |
| O_independent | 1 | pending | pending | pending |
| O_hierarchy | 1 | pending | pending | pending |
| O_path | 1 | pending | pending | pending |
| O_matrix | 1 | pending | pending | pending |
| O_direct | 1 | pending | pending | pending |
| O_l1_control | 1 | pending | pending | pending |
| O_two_logits | 1 | pending | pending | pending |
| O_raw_skip | 2 | pending | pending | pending |
| O_raw_skip_independent | 2 | pending | pending | pending |
| O_raw_skip_hierarchy | 2 | pending | pending | pending |
| O_raw_skip_hierarchy_path | 2 | pending | pending | pending |

Each single change is conditional on its recipient implementation. Bridge contrasts separate coupling or delivery from their necessary coordinate changes. The L1 arm in ours is a diagnostic only; the main method/progressive chain retain RatioNorm.

## Paired primary effects

| Arm − control | Contrast | Instance | Difference (pp) | Tie bounds (pp) |
|---|---|---:|---:|---:|
| L_square − L_native | vs_native | 1 | -100 | [-100,-100] |
| L_square − L_native | vs_native | 2 | -100 | [-100,-100] |
| O_raw − O_native | vs_native | 1 | +0 | [+0,+0] |
| O_raw − O_native | vs_native | 2 | +0 | [+0,+0] |
| L_no_skip − L_native | vs_native | 1 | +0 | [+0,+0] |
| L_no_skip − L_native | vs_native | 2 | +0 | [+0,+0] |
| O_skip − O_native | vs_native | 1 | +0 | [+0,+0] |
| O_skip − O_native | vs_native | 2 | +0 | [+0,+0] |
| L_no_hierarchy − L_native | vs_native | 1 | +0 | [-100,+0] |
| L_no_hierarchy − L_native | vs_native | 2 | +0 | [-100,+0] |

## Identified two-factor interactions

Difference of differences: (both changes − first only) − (second only − native).

| Interaction | Instance | Effect (pp) | Tie bounds (pp) |
|---|---:|---:|---:|

## Secondary readouts and intervention checks

| Arm | Instance | Final norm Recall@2 [bounds] | Last nonempty [bounds] | Censored | Guard |
|---|---:|---:|---:|---:|---:|
| L_native | 1 | 0% [0%,0%] | 100% [100%,100%] | 0 | 0 |
| L_native | 2 | 0% [0%,0%] | 100% [100%,100%] | 0 | 0 |
| O_native | 1 | 0% [0%,0%] | 0% [0%,0%] | 512 | 0 |
| O_native | 2 | 0% [0%,0%] | 0% [0%,0%] | 512 | 0 |
| L_square | 1 | 0% [0%,0%] | 0% [0%,0%] | 0 | 0 |
| L_square | 2 | 0% [0%,0%] | 0% [0%,0%] | 0 | 0 |
| O_raw | 1 | 0% [0%,0%] | 0% [0%,0%] | 512 | 0 |
| O_raw | 2 | 0% [0%,0%] | 0% [0%,0%] | 512 | 0 |
| L_no_skip | 1 | 0% [0%,0%] | 100% [100%,100%] | 0 | 21867 |
| L_no_skip | 2 | 0% [0%,0%] | 100% [100%,100%] | 0 | 22033 |
| O_skip | 1 | 0% [0%,0%] | 0% [0%,0%] | 512 | 0 |
| O_skip | 2 | 0% [0%,0%] | 0% [0%,0%] | 512 | 0 |
| L_no_hierarchy | 1 | 0% [0%,0%] | 0% [0%,0%] | 0 | 0 |
| L_no_hierarchy | 2 | 0% [0%,0%] | 0% [0%,0%] | 0 | 0 |

Fixed cumulative chains test specified interactions, not every subset/order. Each prefix starts anew. Removing both LassoNet skip and hierarchy disconnects its selector; zero/tied rankings are not learned recovery.
Penalty calibration matches initial values only, not gradients/effective strength. Output changes also change selector geometry. Matrix/direct bridges change parameters/readout. Projected split optimization is not an exact neural solve or original LassoNet.
Official 0.0.20 model/prox plus the documented zero-norm guard is used in a fixed-update loop, not the original early-stopped driver. Equal updates/examples do not imply equal FLOPs/time. Two observed datasets and one training seed each do not establish generality or defaults.
Component necessity requires a successful recipient reference; zero versus zero is inconclusive. Progressive effects are conditional on their preceding prefix, not unique causes or general performance laws.
