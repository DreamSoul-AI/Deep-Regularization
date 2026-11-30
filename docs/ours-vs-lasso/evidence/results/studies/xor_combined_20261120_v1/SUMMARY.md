# XOR512: optimizer and feedback combined

Status: **complete**. 2/2 new fits; six preserved controls.

Primary outcome: final nonzero-only |g| Recall@2 after24,000 neural updates. Same two observed XOR512 datasets,720 fit rows,batch72,affine/local-square32–32 ReLU,C=.01,rho=1,lr=.001,initial weights and actual minibatches. Signed RatioNorm remains unchanged; no standalone L1,skip,hierarchy,penalty ramp or support-selected checkpoint.

The combined arm uses Adam for300 updates then SGD momentum.9, with the RatioNorm prox and dual after every minibatch from the first update. Weights/z/u remain continuous; fresh SGD momentum starts only at the declared transition. Its first300 updates must match the saved feedback-only control exactly. Both new fits start from the original initial state, not a trained parent checkpoint.

| Arm | Instance1 Recall@2 [tie bounds] | Instance2 | Mean |
|---|---:|---:|---:|
| baseline | 0% [0%,0%] | 0% [0%,0%] | 0% |
| optimizer | 0% [0%,0%] | 0% [0%,0%] | 0% |
| feedback | 0% [0%,0%] | 0% [0%,0%] | 0% |
| combined | 0% [0%,0%] | 0% [0%,0%] | 0% |

| Paired contrast | Instance | Change (pp) | Tie interval (pp) |
|---|---:|---:|---:|
| optimizer_minus_baseline | 1 | +0 | [+0,+0] |
| feedback_minus_baseline | 1 | +0 | [+0,+0] |
| combined_minus_baseline | 1 | +0 | [+0,+0] |
| combined_minus_optimizer | 1 | +0 | [+0,+0] |
| combined_minus_feedback | 1 | +0 | [+0,+0] |
| optimizer_minus_baseline | 2 | +0 | [+0,+0] |
| feedback_minus_baseline | 2 | +0 | [+0,+0] |
| combined_minus_baseline | 2 | +0 | [+0,+0] |
| combined_minus_optimizer | 2 | +0 | [+0,+0] |
| combined_minus_feedback | 2 | +0 | [+0,+0] |

Interaction = combined − optimizer − feedback + baseline.
Instance1: +0pp [+0,+0].
Instance2: +0pp [+0,+0].

Unambiguous100% on both observed datasets: not established.

Every feedback state, online canonical certificate and dual recurrence is retained/checked. Independent solver replay uses129 predetermined evenly spaced updates per fit, including endpoints; this is sampled independent replay, not a second complete solve of all24,000 proximal calls. The numerical worker/package are byte-identical to the previous round.

The saved controlled LassoNet reference scored100% on both datasets at24,000 updates. It remains a whole-pipeline reference with a different architecture, objective and first-removal readout. Equal updates/examples do not equal FLOPs or wall time. More frequent ADMM feedback is not LassoNet’s joint proximal operation.

Six reused fits and these two new fits share only two independent, previously observed datasets. This completes the tested2×2 factorial; it does not prove a universal interaction law or identify a unique cause of the LassoNet gap. All-zero scores select no features; positive-score tie bounds remain explicit. No default promotion, further fit or retry follows automatically.

| Arm | Instance | Saved epochs with Recall@2>0 | Final true-feature ranks |
|---|---:|---:|---|
| baseline | 1 | 0 | 64–64, 171–171 |
| baseline | 2 | 0 | 131–131, 315–315 |
| optimizer | 1 | 0 | 63–63, 149–149 |
| optimizer | 2 | 0 | 212–212, 439–439 |
| feedback | 1 | 0 | 140–140, 466–466 |
| feedback | 2 | 0 | 250–250, 454–454 |
| combined | 1 | 0 | 155–155, 124–124 |
| combined | 2 | 0 | 242–242, 285–285 |

Rank trajectories are diagnostics, not substitute success criteria or a basis for choosing checkpoints.

![Recall@2](figures/recall.png)
![True-feature ranks](figures/true_feature_ranks.png)
![Cutoff-relative scores](figures/score_ratios.png)
