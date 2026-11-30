# XOR512: what the two training procedures actually do

November 18, 2026. **Saved-evidence analysis only; no new training.** Recall@2 is the sole success criterion. Original studies, reports, figures and final readouts remain unchanged.

The matched comparison ends at **100% / 100% for LassoNet and 0% / 0% for our method**. The new trajectory reconstruction shows something more specific: LassoNet establishes the correct norm ranking early, while almost every feature is still active, and retains it through the nonempty path. Our matched baseline never puts either true feature in its Top-2 at any saved epoch, including when ranking its auxiliary variable. This is a failure to establish the required ranking in these runs, rather than merely losing a previously successful final checkpoint.

We have identified useful component effects, but **not a single proven cause of the entire gap**. Weight continuation helps LassoNet in its tested procedure; ours already has it. Hierarchy plus an increasing RatioNorm penalty did not transfer that success. The remaining differences include optimizer, regularization geometry, how the penalty acts on the predictor, and representation/parameterization.

## 1. Models and updates, side by side

![Actual neural connections](figures/actual_network.png)

[Editable SVG](figures/actual_network.svg) · [Vector PDF](figures/actual_network.pdf). The highlighted feature is a generic input j, not a true-feature label. Representative neurons stand for the full layer widths. Our normalization/rescaling cancels algebraically, so the forward diagram shows the equivalent shared-gate connections. The [original text-and-update overview](figures/model_and_training.png) remains available unchanged.

The LassoNet architecture combines a nonlinear network with a linear skip and constrains first-layer weights by the corresponding skip coefficient. Its published formulation motivates joint sparsity and hierarchy; the actual comparison here uses the frozen multiclass/group implementation from official version 0.0.20. [LassoNet paper](https://jmlr.csail.mit.edu/papers/v22/20-848.html).

| Aspect | Controlled LassoNet reference | Our matched baseline |
|---|---|---|
| Inputs | Train-only z-score, 512 raw coordinates | Affine coordinates, each expanded to `[x_j, x_j²]` |
| Predictor | 32–32 ReLU network, two output logits, additive skip | 32–32 ReLU network, one logit, signed scaled input blocks |
| Selector | Two-logit skip group `beta[:,j]` | Effective gate `g_j = s_j ||W_j||F` |
| Supervised loss | Cross-entropy | Binary cross-entropy |
| Regularizer | `lambda * sum_j ||beta[:,j]||2`, group-L1 | `C * ||z||1 / ||z||2`, with the frozen convention `R(0)=1` |
| Neural connection to regularization | Joint prox changes skip coefficients and first-layer weights after every minibatch | Neural updates receive `rho/2 * ||g-z+u||²`; the RatioNorm prox changes `z` after ten minibatches |
| Optimizer | 300 Adam updates, then 23,700 SGD updates, momentum .9 | 24,000 Adam updates |
| Penalty updates | 24,000 joint prox calls; hierarchy also applies during the lambda=0 dense phase | 2,400 RatioNorm/dual updates; `C=.01`, `rho=1` |
| Path/state | 395 increasing-lambda points, 60 updates each; weights continue | Fixed C; weights, Adam moments, z and u continue |
| Declared ranking | First-removal point; remaining features tied above removed ones | Final nonzero absolute effective gates |

Both receive 24,000 neural updates, batch size 72, 720 fit rows and identical actual minibatch orders within each instance. Equal updates/examples do not imply equal FLOPs or wall time. Initialization is paired within model families; different architectures are not identical initial models. LassoNet uses a modified fixed-budget loop with no early stopping/backtracking, not the earlier original full-path run.

Our November hierarchy variant adds an independent selector `theta`, direct input blocks `A`, and projection `max|A_j| <= M|theta_j|` after Adam. It retains the separate RatioNorm z/dual update. Consequently, that projection is **not the same operation** as LassoNet's joint penalty-and-hierarchy prox. It also changes parameterization and the final readout to `|theta|`. No standalone L1 was added to our variants.

## 2. When the true-feature ranking forms

![Recall progress](figures/recall_progress.png)

The solid blue curve is a retrospective diagnostic: Top-2 among nonzero skip norms at each recorded point. The shaded interval is the exact tie range of the first-removal ranking available at that point. It is wide early because many features have not yet been removed. The diamond is the unchanged declared final result. Empty skip support is omitted from the norm curve; first-removal scores remain defined after all inputs are removed.

| Saved evidence | Instance 1 | Instance 2 |
|---|---:|---:|
| LassoNet true-feature ranks after 300 dense updates | 212, 166 | 406, 308 |
| First saved point with 100% norm Recall@2 | 3,180 updates | 2,940 updates |
| Nonzero skip groups at that point | **511 / 512** | **507 / 512** |
| Later nonempty saved points losing 100% norm Recall@2 | 0 | 0 |
| First-removal prefix becomes unambiguously 100% | 14,040 updates | 13,440 updates |
| Last nonempty path point | 20,100 updates; 100% | 20,400 updates; 100% |
| Our final true-feature ranks | 64, 171 | 131, 315 |
| Our best individual true-feature ranks over saved epochs | 42, 66 | 65, 156 |
| Our epochs recovering either feature, using `|g|` | 0 / 2,400 | 0 / 2,400 |
| Our epochs recovering either feature, using `|z|` | 0 / 2,400 | 0 / 2,400 |

These are observation times, not newly selected stopping times. LassoNet sparse-path records are saved every 60 updates; our records are saved every ten. No claim is made about unrecorded intermediate steps. Best individual ranks need not occur simultaneously.

**What this rules out in the matched baseline:** changing only the final epoch to another saved epoch, or substituting `|z|` for `|g|`, cannot reveal a hidden successful Top-2 result. The z-score variant also has zero recovered true features at every saved epoch in both score sequences. This does not exclude other, untested importance measures or establish that the network learned no predictive information.

**What it says about LassoNet:** correct ranking appears before substantial input elimination, not only when two inputs remain. Heavy pruning is therefore not required for its first observed Top-2 success. Nevertheless, the successful phase jointly changes elapsed training, optimizer and penalty; the trajectory alone cannot assign causality among them. The norm curve and predeclared last-nonempty readout also show that its success is not solely a favorable first-removal tie-break.

![True-feature ranks](figures/true_feature_ranks.png)

The green band is Top-2. Ranks explain recovery; they are not a replacement objective.

### Score distance adds information that ranks alone miss

![Distance to the Top-2 cutoff](figures/score_distance_trajectories.png)

For each saved step, divide each true-feature score by that model's second-highest score. A ratio of 1 reaches the Top-2 cutoff; 0.01 means the score is 100 times smaller. Exact ties still require rank bounds. The y-axis is logarithmic. Ratios are undefined when the whole LassoNet skip support is zero; its declared first-removal readout remains unchanged and successful.

| Our matched baseline | First saved rank → final rank | First score / cutoff → final score / cutoff |
|---|---:|---:|
| Instance 1, true feature 0 | 272 → 64 | 84.9% → 1.816% |
| Instance 1, true feature 1 | 130 → 171 | 89.4% → 0.616% |
| Instance 2, true feature 0 | 393 → 131 | 77.8% → 0.528% |
| Instance 2, true feature 1 | 318 → 315 | 81.6% → 0.00251% |

The first saved current-method state is after 10 neural updates; the final state is after 24,000. These percentages describe relative score magnitudes, **not Recall@2**. All four final true scores are far below the threshold, not just narrowly outside the selected pair. Instance-1 feature 0 illustrates an important distinction: its ordinal rank improves, yet its deficit to the Top-2 cutoff grows substantially.

![Absolute current-method scores](figures/absolute_gate_scores.png)

| Within-run score change, first saved epoch → final | Instance 1 | Instance 2 |
|---|---:|---:|
| True feature 0, absolute gate score | .14436 → .05119 | .13322 → .02735 |
| True feature 1, absolute gate score | .15208 → .01737 | .13975 → .0001301 |
| Top-2 cutoff | .17012 → 2.81895 | .17125 → 5.17678 |
| Cutoff growth factor | 16.57× | 30.23× |

Both final selected features are irrelevant. The widening gap combines larger competing scores with lower final true-feature scores. The full curves also show repeated shrinkage and rebounds, rather than a smooth approach to correct ranking. This is more specific than “ours does not learn”: **the scores concentrate on the wrong inputs and the true inputs remain below the selection threshold in these runs**. It does not establish which loss term or optimizer causes that allocation, nor whether the network has learned predictive information in another coordinate. Per-loss gradients at intermediate states were not saved, so causal attribution of these changes still requires a controlled intervention or additional instrumentation in a separately authorized run.

The four job histories/paths and their input identities were rechecked against the frozen hashes; the new rank reconstruction agrees with the prior verified ranks at every saved step. [Detailed values](ranking_detail.json) retain feature IDs, rank bounds, absolute true scores, the cutoff and the strongest irrelevant score. No checkpoints were selected, no model was fitted, and no frozen results were altered.

## 3. Which component effects are actually controlled?

![Component effects](figures/component_evidence.png)

| Intervention and comparison | Recall@2, instances 1 / 2 | Supported conclusion |
|---|---|---|
| Successful controlled LassoNet reference | 100% / 100% | Positive control for this particular recipe |
| Replace z-score with affine scaling | 100% / 100% | Z-score is not individually necessary in this setup |
| Disable additive skip prediction; retain hierarchy and selection | 100% / 100% | Additive skip prediction is not individually necessary under this adapter-equipped recipe |
| Reset optimizer at each path point | 100% / 100% | Carrying SGD momentum across points is not individually necessary |
| Also restore the same dense weights at every point | 0% / 0% | **Weight continuation helps:** −100 percentage points in both relative to optimizer reset alone |
| Remove hierarchy, keep skip group-L1 | 512-way tie; 0–100% bounds on both | The declared ranking becomes uninformative; nominal 100% from feature IDs is not learned recovery |
| Transfer z-score to ours | 0% / 0%, same as affine | Scaling alone does not close the gap |

The cold-weight arm restores the **same dense checkpoint**, not a new random initialization. Its comparison with optimizer reset isolates that weight-continuation policy within the tested path. It does not establish weight continuation as sufficient for our algorithm.

No-hierarchy removes all skip groups at the first saved sparse point, while leaving nonlinear input weights unconstrained. This explains why the removal readout collapses. It does not show that the uncoupled nonlinear network contains no feature information. The no-skip numerical guard activated 22,077 / 21,942 times; all other arms recorded zero activations. The no-skip conclusion is conditional on that documented adapter. No final features are censored, but the no-hierarchy exact tie remains unresolved.

The [frozen component report](../../studies/xor_components_20261109_v1/SUMMARY.md) retains both primary and secondary readouts, including the cold-restart instance-2 secondary 50% with a 0–50% tie interval. We do not replace the primary readout after seeing outcomes. These are two independent instances, not evidence of a universal component law.

## 4. What the RatioNorm hierarchy/path follow-up adds

This is a **different pair of datasets**, reused within the November hierarchy studies. It is not paired across datasets with the component comparison above. All six declared arms, including four reused C=.01 controls, finish at 0% / 0%. The new reconstruction below uses the eight new fits only.

![RatioNorm follow-up trajectories](figures/ratio_path_progress.png)

| Follow-up arm | Saved epochs with any recovery, i1 / i2 | Highest saved Recall@2, i1 / i2 | Final Recall@2 |
|---|---:|---:|---:|
| Current, fixed C=1 | 17 / 7 | 50% / 50% | 0% / 0% |
| M10 hierarchy, fixed C=1 | 37 / 8 | 50% / 50% | 0% / 0% |
| Current, ramp to C=1 | 0 / 0 | 0% / 0% | 0% / 0% |
| M10 hierarchy, ramp to C=1 | 0 / 0 | 0% / 0% | 0% / 0% |

Both true features individually enter the current fixed-C=1 Top-2 at some time, but **never together at a saved epoch**. M10 fixed-C=1 briefly recovers only feature 0. Neither family ever reaches 100% in these saved trajectories; auxiliary rankings also never reach 100%. Thus it would be wrong to generalize the baseline's “never formed any ranking” description to every stronger-C run. Partial formation and later loss also occur, without changing any declared final outcome. Truth-based selection of those brief peaks is not permitted.

![Support diagnostic](figures/support_diagnostic.png)

In the matched baseline, g remains fully nonzero while z occasionally loses entries; z sparsity is not a hard mask on the predictor. This is an implementation distinction, **not proof that dense gates cause failure**. LassoNet itself succeeds while almost dense. The active projections in the separate hierarchy studies likewise did not establish improved recovery.

## 5. A discriminating next test, without adding L1

The useful question is now **which update rule prevents the true-feature ranking from forming**, rather than which M or C ramp looks strongest. The next experiment should change optimizer policy and the frequency with which RatioNorm feeds back into the predictor, with the regularizer and readout held fixed.

Proposed small factorial, **not launched or authorized by this report**:

| Arm | Neural optimizer policy | RatioNorm prox and dual updates |
|---|---|---|
| A: saved matched current baseline | Adam throughout | Once per ten minibatches |
| B: optimizer change only | First 300 updates Adam, then SGD, momentum .9 | Once per ten minibatches |
| C: feedback frequency change only | Adam throughout | After each minibatch |
| D: both changes | First 300 updates Adam, then SGD, momentum .9 | After each minibatch |

Keep the same two observed component-study datasets, affine/local-square model, initial functions/weights, actual minibatches, 24,000 neural updates, `C=.01`, `rho=1`, `lr=.001`, continuous weights/z/u, and final nonzero `|g|` readout. Reuse A only after exact identity checks. B/C/D require **six new fits**, while the saved LassoNet reference remains a successful contextual control on these datasets. This is an exploratory continuation, not fresh-data confirmation; a later fresh-instance test would be needed for generalization.

The four declared effects are B−A and D−C for optimizer policy, C−A and D−B for feedback frequency, with the interaction `(D−C)−(B−A)`. Final Recall@2 alone judges improvement; save the same trajectories to explain when any ranking appears. Do not tune the switch time, learning rate, C or checkpoint after seeing true support. More frequent z/dual updates deliberately change the ADMM dynamics and add prox work; they are not equivalent to LassoNet's joint prox. A runtime estimate and fixed whole-process deadline must be set before execution.

If B improves both instances, the optimizer policy is a useful conditional transfer. If C improves both, faster penalty feedback is useful. If only D improves, the combination matters. If all remain zero, this is inconclusive about those components at other settings, and does not identify the regularizer as the unique cause. It instead prioritizes a separately derived test of **joint predictor/selector regularization versus split auxiliary regularization**, holding RatioNorm fixed. A composed projection and RatioNorm prox must not be called an exact joint prox without a derivation and software verification.

Representation remains a candidate, but simply removing squares is not an untouched idea: the [October no-square diagnostic](../../ablation/no_square_512_20261007_v1/INTERPRETATION.md) reported zero XOR512 final recovery for both raw and square versions under two different historical fixed recipes. That record is context, not a matched control for today's settings; its source hashes were not re-audited in this analysis. The current local-square map retains the raw channels, so it does not erase the XOR sign information. A future representation comparison must account for changed parameter count and gate geometry.

No new scientific jobs were started. This proposal neither promotes a default nor permits automatic continuation of a closed study.

## 6. Evidence and reproduction

- [Component source snapshot](../../studies/xor_components_20261109_v1/source_snapshot/experiments/deep_regularization/xor_components_worker.py), [current ADMM update](../../studies/xor_components_20261109_v1/source_snapshot/src/deep_regularization/training/admm.py), [current model](../../studies/xor_components_20261109_v1/source_snapshot/src/deep_regularization/models/gated_mlp.py), and [LassoNet model](../../studies/xor_components_20261109_v1/source_snapshot/vendor/lassonet/model.py) establish the actual operations.
- [Frozen hierarchy/path report](../../studies/xor_hierarchy_path_20261112_v1/SUMMARY.md): all original final outcomes and projection checks are preserved.
- [Provenance](provenance.json): rechecked both expected freeze hashes, 91 + 90 frozen files, 191 + 100 output hashes, and the complete 192-file preserved hierarchy-parent inventory. Rechecked 24 accepted new-job identities, final Recall@2 values/tie bounds and paired actual minibatch orders. No numerical training replays or model fitting were run.
- [Findings](findings.json) and [reconstructed trajectories](trajectories.json) contain per-instance evidence. Tie handling explicitly distinguishes zero-only current scores from the frozen LassoNet all-feature ranking policy. The four reused controls remain covered by the frozen report/evidence; their trajectories were not added as new fits.
- [Analysis source](../../../experiments/deep_regularization/xor_mechanism_analysis.py), [original figure source](../../../experiments/deep_regularization/plot_xor_mechanisms.py), and [connection/score-detail source](../../../experiments/deep_regularization/visualize_xor_networks.py) regenerate only this dated analysis directory. All nine figures have PNG and vector PDF versions; the actual network also has an editable SVG. Original plots remain unchanged.

Both cohorts contain only two independent datasets. Epochs, path points and repeated interventions are not additional independent instances. No classification metric, sparsity count or rank diagnostic is used to break Recall@2 ties or declare research success.
