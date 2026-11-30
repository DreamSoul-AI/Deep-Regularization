# XOR512: remove the square channels

Status: **complete**. 2/2 new raw fits; two reused square controls.

Primary outcome: final nonzero-only Recall@2 after 24,000 updates. Same two observed datasets, fit rows, initial linear weights, sampler seeds, 32–32 ReLU, C=.01, rho=1 and lr=.001. No support-based tuning or epoch selection.

| Arm | Instance 1 (tie bounds) | Instance 2 (tie bounds) | Mean |
|---|---:|---:|---:|
| square | 0% [0%, 0%] | 0% [0%, 0%] | 0% |
| raw | 0% [0%, 0%] | 0% [0%, 0%] | 0% |

Instance 1: raw minus square = +0 pp; tie interval [+0, +0] pp.

Instance 2: raw minus square = +0 pp; tie interval [+0, +0] pp.

Removing square channels changes representation, first-layer parameter count and gate geometry together. Equal updates/examples are not equal FLOPs. Initial shared parameters match exactly; predictions and gates match within declared float32 tolerances. Reused controls are not new independent evidence. Two previously observed instances cannot establish a general rule.

Rank and score trajectories below are diagnostics, never alternative success criteria or checkpoints chosen using true support. Rank 1 is best; rank intervals retain exact-score ties. No monotonic deterioration is assumed.

| Arm | Instance | True feature | Final rank interval | Score / 2nd-largest score |
|---|---:|---:|---:|---:|
| square | 1 | 0 | 64–64 | 0.0181586 |
| square | 1 | 1 | 171–171 | 0.00616212 |
| square | 2 | 0 | 131–131 | 0.00528347 |
| square | 2 | 1 | 315–315 | 2.51312e-05 |
| raw | 1 | 0 | 24–24 | 0.111515 |
| raw | 1 | 1 | 25–25 | 0.106182 |
| raw | 2 | 0 | 378–378 | 0.00428867 |
| raw | 2 | 1 | 237–237 | 0.00646515 |

![Final recovery](figures/recall.png)
![True-feature ranks](figures/true_feature_ranks.png)
![True-feature scores relative to second-largest](figures/score_ratios.png)
