# XOR512: minimal update changes, round 1

Status: **complete**. 4/4 new fits; two preserved controls.

Primary outcome: final nonzero-only |g| Recall@2 after 24,000 neural updates. Same two previously observed datasets, 720 fit rows, affine/local-square 32–32 ReLU, identical initial weights and minibatches, C=.01, rho=1, lr=.001. No L1, added skip, hierarchy, penalty ramp or checkpoint selection.

Baseline: Adam and epoch-end RatioNorm prox/dual. Optimizer: Adam for 300 updates, then SGD momentum .9, preserving weights/z/u and starting fresh SGD state. Feedback: continuous Adam with the same RatioNorm prox/dual after every minibatch. Each modified arm changes one update policy; the combination is not tested in this budget.

| Arm | Instance 1 (tie bounds) | Instance 2 (tie bounds) | Mean |
|---|---:|---:|---:|
| baseline | 0% [0%, 0%] | 0% [0%, 0%] | 0% |
| optimizer | 0% [0%, 0%] | 0% [0%, 0%] | 0% |
| feedback | 0% [0%, 0%] | 0% [0%, 0%] | 0% |

optimizer, instance 1: change versus baseline +0 pp; tie interval [+0, +0] pp.

optimizer, instance 2: change versus baseline +0 pp; tie interval [+0, +0] pp.

feedback, instance 1: change versus baseline +0 pp; tie interval [+0, +0] pp.

feedback, instance 2: change versus baseline +0 pp; tie interval [+0, +0] pp.

Observed-data candidates reaching unambiguous 100% on both instances: none accepted yet.

The preserved controlled LassoNet reference scored 100% on both datasets at the same number of neural updates. Its objective, architecture, readout and optimizer/penalty procedure still differ. This study tests individual transfers, not the unique cause of that whole-pipeline gap.

All feedback centers/g/z/u and online solver certificates are saved. Every dual recurrence is checked. Independent canonical solver replay uses 129 evenly spaced, predeclared updates per fit, including endpoints; it is not a second complete replay of every prox call. All epoch readouts, initial pairing, actual batch orders and optimizer transition are audited.

More frequent feedback adds computation and changes ADMM dynamics; it is not LassoNet’s joint prox. Fixed lr=.001 does not claim optimal SGD tuning. Equal updates/examples are not equal wall time or FLOPs. The two observed instances support exploratory attribution only; success needs fresh confirmation. If neither change succeeds, optimizer/feedback interactions and other designs remain unresolved. No default changes or automatic extra runs.

![Final and trajectory recovery](figures/recall.png)
![True-feature ranks](figures/true_feature_ranks.png)
![Cutoff-relative scores](figures/score_ratios.png)
