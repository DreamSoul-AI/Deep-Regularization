# Next TODO Plan: Normalization, Multi-Phase, Warmup, and C Calibration

Date: 2026-05-10

Status: executable batches completed on 2026-05-10. Results are recorded in
`results/main/20260505_comprehensive.xlsx` runs 60-122.

## User-Confirmed Scope

1. Normalization experiments start from the full-poly2 WN-as-A family
   corresponding to xlsx runs 9/10/11, but each normalization should be tested
   both as `A` and not-as-`A` where meaningful.
2. Multi-phase diagnostics start from xlsx run 8.
3. Warmup ablation starts from xlsx run 8.
4. `C` should be related to Lasso's regularization parameter, and Lasso
   lambda-selection/adaptation ideas should be borrowed only when there is a
   concrete paper source and a clear mapping to our setting.
5. Normalization and Lasso sources must be searched and opened before they are
   used in this plan. The plan records URLs directly instead of keeping a
   separate source-access log.

## Execution Record: 2026-05-10

Code/results added for the first executable batch:

- Normalization first batch script:
  `experiments/ablation/run_20260510_norm_first_batch.py`.
- Run-8 diagnostics script:
  `experiments/ablation/run_20260510_run8_diagnostics.py`.
- Xlsx append utility:
  `experiments/utils/append_20260510_plan_to_xlsx.py`.
- Normalization result files:
  `results/ablation/norm_first_batch_20260510_full_part1_rebuilt_20260510_124837.json`
  and `results/ablation/norm_first_batch_20260510_full_part2_20260510_125208.json`.
- Run-8 diagnostics result file:
  `results/ablation/run8_diagnostics_20260510_full_20260510_142920.json`.
- Xlsx update: `Sheet1` now has `norm_method`, `norm_object`, `norm_axis`,
  `norm_stat`, and `norm_as_A`; runs 60-83 are normalization rows and runs
  84-95 are run-8 diagnostic rows.

First-batch read:

- Normalization: BatchNorm is the strongest Ring-support control in this batch
  (`z` Ring best-k `0.583+/-0.344`), but its Ring AUC remains low
  (`0.544+/-0.038`). InstanceNorm gives high AUC and much smaller z-support,
  but support recovery outside XOR is poor.
- Multi-phase/run8: Ring supports a path-effect interpretation. Final
  phase-stop is `0.750+/-0.250`, warmup0 is `0.833+/-0.236`, and strict lottery
  reset is `0.833+/-0.236`, while the best isolated single-C Ring result is only
  `0.417` at `C=2.0`.
- Warmup ablation: removing warmup does not hurt run-8 in this exact diagnostic
  batch; it slightly improves Ring mean support relative to phase-stop, so the
  next question is whether warmup matters mainly through other schedules or WN
  branches.

Follow-up execution:

- WN-as-A backfill: `results/main/20260505_comprehensive.xlsx` now labels
  explicit WN-as-A rows with `norm_method=weight_norm` and `norm_as_A=yes`.
  This was applied to runs 2-4, 9-11, and 21-59. Ambiguous adaptive WN rows
  without an explicit "WN as ADMM A" note were left unmarked.
- Reasonable as-A variants run:
  `weight_standardization_asA` and `input_batch_norm_frozen_asA`.
  Result file:
  `results/ablation/norm_asA_20260510_full_20260510_163404.json`.
  Xlsx rows: runs 96-101.
- WS-as-A result: very sparse and strong on XOR, but weak on Ring
  (`z` Ring best-k `0.250+/-0.250`, z support `3.0+/-1.3`).
- Frozen input-feature BN-as-A result: best Ring support among this normalization
  family so far through `A*g/z` (`0.750+/-0.250`), but z support is dense
  (`1532.8+/-61.3`) and Ring AUC remains low (`0.548+/-0.041`), so it needs C
  calibration before being treated as a clean fix.
- Missing input-feature BN non-as-A control was added afterward:
  `results/ablation/norm_inputBN_noA_20260510_full_20260510_193354.json`,
  xlsx runs 102-104. It uses the same train-fold frozen expanded-input
  standardization but keeps ADMM as `z=g`. Ring `z` support recovery is
  `0.417+/-0.186`, below input-feature BN-as-A's `0.750+/-0.250`, so the `A`
  scale in the ADMM constraint is doing additional work beyond prediction-side
  standardization.

## Confirmed Follow-Up Scope: BN Mechanism and C Controllers

Status: May 12 correction applied. Support-feedback controller runs/code are
quarantined and are not part of the active plan. The active adaptive-C line is
Lasso-inspired scale calibration of `C`, not C-grid selection and not
support-target feedback.

User-confirmed target for C-controller tuning: `input_batch_norm_frozen_asA`,
because it is the best current BatchNorm-family run for Ring support
(`A*g/z` Ring best-k `0.750+/-0.250`) but leaves `z` very dense
(`1532.8+/-61.3`) and Ring AUC low (`0.548+/-0.041`).

Three follow-up directions:

1. Analyze why BatchNorm-family runs help or fail by crossing two axes:
   normalization axis and standardization statistic.
2. On xlsx run 8, test scale-calibrated dynamic C methods derived from the
   Lasso lambda-scale discussion while keeping the multi-phase structure and
   phase C anchors fixed.
3. Only after run-8 behavior is understood, decide whether the best scale
   calibration should be migrated to `input_batch_norm_frozen_asA`.

Current multi-phase conclusion should be stated carefully: the May 10 run-8
diagnostics support a path-effect interpretation, not merely "large final C is
good." Isolated single-C runs do not explain the final multi-phase Ring result,
so the next question is whether an adaptive controller can produce a useful
phase path without manually choosing `[0.1, 0.2, 0.5, 1.0, 2.0]`.

Follow-up execution:

- Priority 1/2 normalization follow-up was run with:
  `results/ablation/norm_followup_axis_bn_20260510_full_20260510_211036.json`.
  Xlsx rows: runs 105-122. Xlsx backup before append:
  `results/main/20260505_comprehensive.pre_norm_followup_axis_bn_append_20260510.xlsx`.
- Input-feature decomposition:
  center-only no-A gives Ring `z` best-k `0.417+/-0.344`,
  Ring+XOR `0.625+/-0.125`, and Ring+XOR+Sum `0.694+/-0.062`.
  Scale-only no-A gives Ring `0.000+/-0.000`. Scale-only as-A gives Ring
  `0.083+/-0.186`. Therefore, `A_j=1/sigma_j` alone does not explain the
  earlier frozen input-feature BN-as-A Ring result; the useful effect appears
  to require the center+scale transformation together with the as-A sparse
  variable.
- Hidden BN-like methods:
  Batch Renorm gives Ring `z` best-k `0.750+/-0.250`, matching the best
  input-feature BN-as-A Ring support, but Ring+XOR remains `0.500+/-0.000`.
  PowerNorm-style running second-moment normalization gives Ring
  `0.167+/-0.236`, and FRN-style hidden response normalization gives Ring
  `0.000+/-0.000`. This points toward hidden mean/variance batch correction
  rather than second-moment-only scaling as the useful hidden-side mechanism.
- Input-feature Batch Renorm follow-up:
  `input_batch_renorm_noA` was run afterward with affine parameters disabled
  before the gate, so gate semantics remain identifiable. Result file:
  `results/ablation/norm_inputBatchRenorm_20260513_full_20260513_183405.json`.
  Xlsx rows: runs 126-128. It matches the best BN-family Ring support
  (`0.750+/-0.250`) without using `A`, improves XOR cleanly (`1.000+/-0.000`),
  but remains dense (`Ring z_support 1485.7+/-51.7`) and mixed tasks remain
  limited (`Ring+XOR 0.500+/-0.000`, Ring+XOR+Sum `0.583+/-0.083`).
- All new variants remain dense: representative Ring z supports are about
  `1493.7` for center-only, `1536.5` for scale-only as-A, `1329.7` for
  hidden Batch Renorm, `1485.7` for input-feature Batch Renorm, `2193.2` for
  PowerNorm, and `1605.5` for FRN. C calibration is still needed before any of
  these can be considered clean.

## 1. Normalization Experiment Matrix

Run family: full poly2, fixed C/rho, no adaptive C/rho, no pruning/reweighting,
same datasets/folds/seeds as run 8 and runs 9/10/11.

Core xlsx columns to add in `Sheet1` training/config region:

- `norm_method`: `none`, `weight_norm`, `layer_norm`, `rms_norm`, `batch_norm`,
  `cosine_norm`, `group_norm`, `instance_norm`, `weight_standardization`, etc.
- `norm_object`: `first_weight_column`, `gated_input`, `activation`,
  `batch_feature_stat`, etc.
- `norm_axis`: `per_feature`, `per_sample`, `per_hidden`, `over_batch`,
  `over_weight_column`.
- `norm_stat`: `l2`, `rms`, `mean_var`, `cosine_unit`.
- `norm_as_A`: `yes` or `no`.

Systematic axes:

| Axis family | Statistic | Main methods |
|---|---|---|
| first-layer input-feature weight column | L2 norm / unit vector | WeightNorm, cosine weight normalization |
| per-sample gated input or hidden activation | mean and variance | LayerNorm |
| per-sample gated input or hidden activation | RMS / second moment | RMSNorm |
| per-feature over mini-batch | batch mean and variance | BatchNorm |
| per-sample grouped hidden activation | group mean and variance | GroupNorm |
| per-instance feature/activation axis | instance mean and variance | InstanceNorm |
| first-layer input-feature weight column | weight mean and variance | Weight Standardization |
| vector-pair similarity | unit-vector cosine or centered cosine | CosineNorm |

BN mechanism follow-up axes:

| Question | Controlled variants | Interpretation target |
|---|---|---|
| Is the useful signal from input-feature axis or hidden-activation axis? | `input_feature_*` vs `hidden_activation_*`, same statistic where possible | Separates feature-scale correction from hidden optimization smoothing |
| Is the useful signal from centering, scaling, or both? | center-only, scale-only, center+scale, RMS/second-moment-only | Tests whether mean removal or variance equalization drives support changes |
| Is the useful signal from mini-batch stochasticity or frozen train-fold stats? | mini-batch BN, Batch Renorm, frozen input-feature BN | Separates batch-dependent regularization from deterministic feature standardization |
| Is the useful signal from diagonal scaling or decorrelation? | BN/scale-only vs whitening/decorrelated BN | Tests whether correlated expanded features need covariance correction |
| Does `A_j` in ADMM matter beyond prediction-side normalization? | as-A vs non-as-A for fixed per-feature scales | Tests whether the sparse variable should be raw-scale effective gate `A*g` or plain gate `g` |

Executable first-pass grid:

| Method | Paper URL | Original normalization | Our tested variants | Immediate role |
|---|---|---|---|---|
| WeightNorm | https://arxiv.org/abs/1602.07868 | Reparameterize a weight vector as a magnitude times a unit direction, `w = g_w * v / ||v||_2`. | Existing as-A: first-layer input columns normalized, `A_j = ||v_j||_2`, forward/constraint use `A_j * g_j`. Missing non-as-A: keep normalized columns but use `z = g`, and record whether prediction also excludes `A_j`. | Re-check the current WN interpretation and add the missing non-as-A control. |
| LayerNorm | https://arxiv.org/abs/1607.06450 | For one sample, normalize summed inputs/activations by that sample's layer mean and variance. | Non-as-A first: apply LN to gated input or hidden activation while ADMM uses `z = g`. as-A is blocked unless we define a fixed nonnegative per-feature `A_j`; per-sample LN statistics are not directly compatible with `z = A*g`. | Test mean-centering plus variance scaling without changing the sparse variable definition. |
| RMSNorm | https://arxiv.org/abs/1910.07467 | Normalize by root mean square, removing mean-centering from LN. | Non-as-A first: apply RMSNorm to gated input or hidden activation while ADMM uses `z = g`. as-A is blocked unless a fixed per-feature `A_j` is defined. | Separate second-moment scaling from mean-centering. |
| BatchNorm | https://arxiv.org/abs/1502.03167 | Normalize each feature/channel using mini-batch mean and variance, with running statistics for inference. | Non-as-A: BN in model, ADMM `z = g`. as-A diagnostic: after warmup, use frozen/running feature scale `A_j = 1 / sqrt(running_var_j + eps)` only if stable across folds. | Test batch-stat feature scaling; mark fragile because batch statistics can interact with folds and small batches. |
| CosineNorm | https://arxiv.org/abs/1702.05870 | Replace dot products by cosine or centered-cosine similarity between input and weight vectors. | Non-as-A first: cosine-normalized first interaction, ADMM `z = g`. as-A is not first-pass unless we define an explicit ADMM-only scale; cosine prediction intentionally removes magnitude. | Test angle-only scoring / magnitude removal. |
| GroupNorm | https://arxiv.org/abs/1803.08494 | Divide channels into groups and normalize mean/variance within each group, independent of batch size. | Non-as-A first: apply GN to hidden activations with fixed group counts, ADMM `z = g`. as-A is blocked unless a fixed per-feature `A_j` is defined; group statistics are activation-level, not input-feature-level. | Add a grouped-axis mean/variance normalization comparison between LN and BN. |
| InstanceNorm | https://arxiv.org/abs/1607.08022 | Normalize each instance independently rather than using batch statistics. | Non-as-A first: apply IN over an explicitly reshaped gated-input or hidden-activation axis, ADMM `z = g`. as-A is blocked unless the reshaped axis yields a stable per-feature scale. | Test per-instance mean/variance normalization; document the reshape/axis choice in xlsx. |
| Weight Standardization | https://arxiv.org/abs/1903.10520 | Standardize weights by subtracting mean and dividing by standard deviation. | Non-as-A: use standardized first-layer input columns and ADMM `z = g`. as-A diagnostic: use column standard deviation `A_j = std(W[:, j])` only when prediction/constraint semantics are written explicitly. | Compare WN's L2 direction normalization with mean/variance normalization on the weight axis. |

Source-checked BN-mechanism candidates for a later batch:

| Method | Paper URL | What it tests | First use |
|---|---|---|---|
| Batch Renormalization | https://arxiv.org/abs/1702.03275 | Keeps BN-like statistics but reduces train/inference and mini-batch dependence. | Hidden activation non-as-A control if hidden BN is sensitive to small or non-i.i.d. batches. |
| Decorrelated Batch Normalization | https://arxiv.org/abs/1804.08450 | Adds whitening/decorrelation beyond per-feature centering and scaling. | Diagnostic only; expanded poly2 features may be correlated, but whitening may break feature-level gate interpretability. |
| Filter Response Normalization | https://arxiv.org/abs/1911.09737 | Uses per-sample/channel second-moment normalization without batch dependence. | RMS-style activation control between BN and GN/IN. |
| EvoNorm | https://arxiv.org/abs/2004.02967 | Joint normalization-activation layer with batch-dependent and sample-dependent variants. | Later-stage candidate only; changes activation behavior as well as normalization. |
| PowerNorm | https://arxiv.org/abs/2003.07845 | Batch-like second-moment normalization with running quadratic mean and no mean-centering. | Scale-only / second-moment BN diagnostic. |
| Switchable Normalization | https://arxiv.org/abs/1806.10779 | Learns a mixture over BN/LN/IN statistics. | Meta-normalization diagnostic if manual axis choice remains ambiguous. |
| Weight and Gradient Centralization | https://arxiv.org/abs/2010.00866 | Centers weights/gradients during training rather than normalizing activations at inference. | Weight-axis center-only control, not an as-A candidate by default. |

Executable BN-mechanism grid:

| ID | Base | Change only | ADMM constraint | Purpose |
|---|---|---|---|---|
| BN-MECH-1 | run 8 full poly2 | input-feature center-only using train-fold mean | `z=g` | Is centering alone useful? |
| BN-MECH-2 | run 8 full poly2 | input-feature scale-only using train-fold std | `z=g` | Is scaling alone useful on prediction side? |
| BN-MECH-3 | run 8 full poly2 | input-feature scale-only using train-fold std | `z=A*g`, `A_j=1/sigma_j` | Is the as-A effect mostly variance scaling rather than centering? |
| BN-MECH-4 | run 8 full poly2 | input-feature center+scale frozen BN | `z=g` | Existing control, xlsx runs 102-104. |
| BN-MECH-5 | run 8 full poly2 | input-feature center+scale frozen BN | `z=A*g`, `A_j=1/sigma_j` | Existing best BN-family run, xlsx runs 99-101. |
| BN-MECH-6 | run 8 full poly2 | hidden activation BN | `z=g` | Existing hidden-BN control, xlsx rows in runs 60-83. |
| BN-MECH-7 | run 8 full poly2 | hidden activation Batch Renorm | `z=g` | Tests whether BN benefit survives reduced mini-batch dependence. |
| BN-MECH-8 | run 8 full poly2 | hidden activation second-moment/PowerNorm-style scale-only | `z=g` | Tests scale-only batch statistic without mean-centering. |
| BN-MECH-9 | run 8 full poly2 | input-feature whitening/decorrelation diagnostic | `z=g` first | Tests whether correlated expanded features explain dense support; do not use as-A until semantics are clear. |
| BN-MECH-10 | run 8 full poly2 | input-feature Batch Renorm without affine before gate | `z=g` | Tests whether mini-batch/running-stat correction on the expanded input axis can reproduce frozen input-BN support without using `A`. |

Implementation rule:

- For as-A variants, define a nonnegative per-expanded-feature scale `A_j` and
  keep the ADMM constraint `z = A * g`.
- For non-as-A variants, keep the model/readout normalization but use `z = g`
  for ADMM.
- If a method cannot produce a stable per-feature scalar `A_j`, it should only
  enter non-as-A or be excluded until a defensible score is defined.
- Do not add a new normalization method to the executable grid without first
  opening its paper/source URL and writing the URL in the row.

## 2. Multi-Phase Run 8 Diagnostics

Base: xlsx run 8.

Required runs:

1. Phase-stop evaluation:
   - Run the run-8 multi-phase schedule.
   - At the end of every phase, evaluate full metrics with the current model and
     current support/readout.
   - Record phase-level result file and final result file.

2. Single-phase C isolation:
   - Run separate single-phase jobs for each C in `[0.1, 0.2, 0.5, 1.0, 2.0]`.
   - Keep all other run-8 settings fixed.
   - Purpose: distinguish "multi-phase path effect" from "final C effect".

3. Strict lottery ticket:
   - Save initial parameters `theta_0`.
   - Train run-8 style model and obtain mask/support.
   - Reset surviving subnetwork weights to the same initial values from
     `theta_0`, not to an early checkpoint.
   - Retrain with the mask fixed and evaluate.

Pseudo:

```text
theta_0 = init(seed=42)
theta_trained, mask = train_and_prune(theta_0, run8_protocol)
theta_reset = apply_mask(theta_0, mask)
theta_lottery = train(theta_reset, mask_fixed=True, run8_training_budget)
evaluate(theta_lottery)
```

## 3. Warmup Ablation

Base: xlsx run 8.

Run only:

- `warmup_epochs=20` baseline already exists.
- `warmup_epochs=0`.

Keep fixed: datasets, folds, seeds, C schedule, rho, no WN, full poly2,
selection/readout, no pruning/reweighting/adaptive settings.

## 4. C and Lasso Lambda: Source-Checked Borrowing Plan

### Source URLs

| ID | Source | URL | Keep? | Reason |
|---|---|---|---|---|
| LASSO-1996 | Tibshirani, 1996, "Regression Shrinkage and Selection via the Lasso" | `https://sites.stat.washington.edu/courses/stat527/s13/readings/j_royal_stat_soc_b1996.pdf` | yes | Defines Lasso objective and lambda as sparsity strength |
| LARS-2004 | Efron, Hastie, Johnstone & Tibshirani, 2004, "Least Angle Regression" | `https://arxiv.org/abs/math/0406456` | yes | Computes the Lasso solution path |
| GLMNET-2010 | Friedman, Hastie & Tibshirani, 2010, "Regularization Paths for GLMs via Coordinate Descent" | `https://www.jstatsoft.org/article/view/v033i01` | yes | Coordinate-descent regularization path and warm starts |
| CV-GLMNET | `cv.glmnet` documentation, not a paper | `https://glmnet.stanford.edu/reference/cv.glmnet.html` | yes | Concrete `lambda.min` and `lambda.1se` implementation rule |
| ADALASSO-2006 | Zou, 2006, "The Adaptive Lasso and Its Oracle Properties" | `https://pages.stat.wisc.edu/~shao/stat992/zou2006.pdf` | yes | Feature-wise penalty weights |
| STABILITY-2010 | Meinshausen & Buhlmann, 2010, "Stability Selection" | `https://academic.oup.com/jrsssb/article/72/4/417/7076513` | yes | Subsampling selection frequency for regularization choice |
| SQRTLASSO-2011 | Belloni, Chernozhukov & Wang, 2011, "Square-root Lasso" | `https://arxiv.org/abs/1009.5689` | yes, cautious | Scale-free penalty calibration idea |
| SCALEDLASSO-2012 | Sun & Zhang, 2012, "Scaled Sparse Linear Regression" | `https://arxiv.org/abs/1104.4595` | yes, cautious | Joint scale and coefficient estimation |
| DF-LASSO-2007 | Zou, Hastie & Tibshirani, 2007, "On the Degrees of Freedom of the Lasso" | `https://arxiv.org/abs/0712.0881` | yes | Supports information criteria using active-set size |
| EBIC-2008 | Chen & Chen, 2008, "Extended Bayesian Information Criteria..." | `https://academic.oup.com/biomet/article-pdf/95/3/759/578041/asn034.pdf` | yes | High-dimensional model-selection criterion for C |
| L0-2018 | Louizos, Welling & Kingma, 2018, "Learning Sparse Neural Networks through L0 Regularization" | `https://arxiv.org/abs/1712.01312` | yes | Differentiable expected-L0 gate proxy for soft support |
| CONTROLLED-SPARSITY-2022 | Gallego-Posada, Ramirez, Erraqabi, Bengio & Lacoste-Julien, 2022, "Controlled Sparsity via Constrained Optimization..." | `https://www.proceedings.com/content/068/068431-0092open.pdf` | yes | Direct support for sparsity-target feedback through Lagrange multiplier updates |
| BUDGET-AWARE-2018 | Lemaire, Achkar & Jodoin, 2018, "Structured Pruning of Neural Networks with Budget-Aware Regularization" | `https://arxiv.org/abs/1811.09332` | yes, cautious | Budget-aware pruning objective; supports budget-target framing but not our exact C update |
| ADAPTIVE-SPARSITY-LOSS-2020 | Retsinas, Elafrou, Goumas & Maragos, 2020, "Weight Pruning via Adaptive Sparsity Loss" | `https://arxiv.org/abs/2006.02768` | yes, cautious | User-defined budget and adaptive sparsity loss during training; supports controller motivation |

### Our Baseline C Objective

For the run-8 / WN-full ADMM family, write the sparse part abstractly as:

```text
min_{theta,g,z}  L(theta,g) + C * R(z)
                 + (rho/2) || A*g - z + u ||_2^2

R(z) = ||z||_1 / ||z||_2
```

For non-as-A variants, set `A = I`, so the constraint is `z = g`.

If `||z||_2` is held locally fixed, then:

```text
C * ||z||_1 / ||z||_2  behaves like  lambda_eff * ||z||_1
lambda_eff ~= C / ||z||_2
```

The exact RatioNorm gradient is not pure L1:

```text
grad_j R(z) = sign(z_j)/||z||_2 - (||z||_1 z_j)/(||z||_2^3)
```

Therefore, `C` is Lasso-like but not identical to Lasso `lambda`.

### Kept Idea A: Regularization Path / Warm-Started C Path

Source: LARS-2004, GLMNET-2010.

Original Lasso:

```text
beta_hat(lambda) =
  argmin_beta (1/(2n)) ||y - X beta||_2^2 + lambda ||beta||_1

Compute a path lambda_1 > lambda_2 > ... > lambda_m.
Warm-start beta_hat(lambda_{k+1}) from beta_hat(lambda_k).
```

Borrowed C version:

```text
C_grid = [C_1, ..., C_m]       # monotone grid, larger C = stronger sparsity
state = None
for C in C_grid:
    state = train_or_admm_update(C, init=state if warm_start else theta_0)
    record(val_loss, AUC, original_support, z_support, readout_bestk)
```

Immediate use:

- Use this for controlled C-path diagnostics.
- Keep independent reruns when the question is "does C alone change result?"
- Use warm-start only when the question is path computation or dynamic C.

### Kept Idea B: Cross-Validation and One-SE Rule

Source: `cv.glmnet` documentation, GLMNET-2010.

Original:

```text
for lambda in Lambda:
    for fold k:
        fit on train folds
        err[k, lambda] = validation error

cvm(lambda) = mean_k err[k, lambda]
se(lambda)  = stderr_k err[k, lambda]

lambda_min = argmin_lambda cvm(lambda)
lambda_1se = largest lambda such that
             cvm(lambda) <= cvm(lambda_min) + se(lambda_min)
```

Borrowed C version:

```text
for C in C_grid:
    for fold k:
        fit run protocol on train split
        err[k, C] = validation loss or 1 - validation AUC
        support[k, C] = original-space support size

C_min = argmin_C mean_k err[k, C]
C_1se = largest C such that
        mean_err(C) <= mean_err(C_min) + se_err(C_min)
```

Since larger `C` means stronger sparsity, `C_1se` is the sparser near-optimal
choice.

Immediate use:

- Use for C selection only after we decide the metric:
  validation loss, AUC, support quality, or a composite.
- For synthetic GT diagnostics, do not let GT best-k choose C unless the row is
  explicitly labeled oracle/diagnostic.

### Kept Idea C: Stability Selection

Source: STABILITY-2010.

Original:

```text
For each lambda:
    for subsample b = 1..B:
        fit selection method on subsample I_b
        S_b(lambda) = selected variables

Pi_j(lambda) = (1/B) sum_b 1[j in S_b(lambda)]
Stable set = {j: max_lambda Pi_j(lambda) >= pi_thr}
```

The paper gives finite-sample false-discovery control under assumptions, using
selection probabilities and an expected selected-size term.

Borrowed C version:

```text
for C in C_grid:
    for subsample b = 1..B:
        fit run protocol with C on subsample b
        S_b(C) = original-space selected features

Pi_j(C) = mean_b 1[j in S_b(C)]
stable_support(C, pi_thr) = {j: Pi_j(C) >= pi_thr}
instability(C) = mean_j Pi_j(C) * (1 - Pi_j(C))

choose C with:
    low instability,
    support size near target,
    validation performance not degraded.
```

Immediate use:

- Strong candidate for feature-selection experiments, because support stability
  is closer to our goal than validation AUC alone.
- Expensive; should be run after normalization variants are narrowed.

### Kept Idea D: Adaptive Lasso / Feature-Wise C

Source: ADALASSO-2006.

Original:

```text
beta_hat_adaptive =
  argmin_beta L(beta) + lambda * sum_j w_j |beta_j|

w_j = 1 / (|beta_init_j| + eps)^gamma
```

Borrowed C version:

```text
score_j = previous_phase_score_j or pilot_score_j
w_j = 1 / (|score_j| + eps)^gamma

R_adaptive(z; w) = (sum_j w_j |z_j|) / ||z||_2
objective += C * R_adaptive(z; w)
```

Local Lasso-like threshold:

```text
lambda_eff,j ~= C * w_j / ||z||_2
```

Immediate use:

- This is no longer scalar `C`; it is feature-wise penalty weighting.
- Use only after scalar C and normalization variants are understood.

### Kept Idea E: Square-Root / Scaled Lasso for Scale-Calibrated C

Sources: SQRTLASSO-2011, SCALEDLASSO-2012.

Original square-root Lasso:

```text
beta_hat =
  argmin_beta ||y - X beta||_2 / sqrt(n) + lambda ||beta||_1
```

Original scaled Lasso:

```text
min_{beta, sigma > 0}
    ||y - X beta||_2^2 / (2n sigma) + sigma/2 + lambda ||beta||_1
```

Borrowed C version:

Option 1: scale-normalized loss

```text
objective = sqrt(supervised_loss + eps) + C * R(z)
```

Option 2: dynamic C calibrated by a loss/gradient scale proxy

```text
scale_t = median_j |dL/dg_j|  or  sqrt(supervised_loss_t + eps)
C_t = kappa * scale_t * ||z_t||_2
```

The `||z_t||_2` factor is from `lambda_eff ~= C / ||z||_2`.

Immediate use:

- Cautious candidate. The original papers are regression/noise-scale results;
  our classification loss is not the same.
- Use as theory note first, not first-line experiment.

### Kept Idea F: Information Criterion / EBIC C Selection

Sources: DF-LASSO-2007, EBIC-2008.

Original lasso df result:

```text
df(lambda) ~= number of nonzero lasso coefficients
```

Original EBIC:

```text
EBIC_gamma(S) =
  -2 log L(beta_S)
  + |S| log n
  + 2 gamma log binom(p, |S|)
```

Borrowed C version:

```text
S(C) = original-space selected support at C
df(C) = |S(C)|
p_eff = number of original candidate features

EBIC_C(C) =
  2 * validation_NLL(C)
  + df(C) * log(n)
  + 2 * gamma * log binom(p_eff, df(C))

choose C = argmin_C EBIC_C(C)
```

Immediate use:

- Good for choosing between C values when validation AUC is flat and support
  size differs.
- Use original-space support, not expanded 8384-dimensional support, unless the
  row is explicitly "expanded-support criterion".

## 5. Scale-Calibrated Dynamic C Experiments

Base: xlsx run 8, full poly2, no WN, no adaptive C/rho, no
pruning/reweighting. Datasets, folds, seeds, rho, warmup, readout, phase count,
and phase C anchors `[0.1, 0.2, 0.5, 1.0, 2.0]` are fixed.

Implementation:

- Added `dynamic_C_mode` to `_train_input_group`, default `none`, so old runs
  are unchanged.
- The epoch-level update uses the phase C as anchor, EMA smoothing
  (`dynamic_C_ema=0.8`), update interval 5, and clamp
  `[0.1 * C_phase, 10 * C_phase]`.
- Tested modes:
  - `z_norm`: `C_t = C_phase * ||z_t||_2 / ||z_ref||_2`.
  - `loss_scale`: above times `sqrt(loss_t) / sqrt(loss_ref)`.
  - `grad_scale`: above times `median_j |dL/dg_j|_t / median_j |dL/dg_j|_ref`.

Result files:

- `results/ablation/dynamicC_run8_scale_calibrated_20260512_z_norm_20260512_173647.json`
- `results/ablation/dynamicC_run8_scale_calibrated_20260512_loss_scale_20260512_175552.json`
- `results/ablation/dynamicC_run8_scale_calibrated_20260512_grad_scale_20260512_181454.json`

Xlsx recording:

- Added to `results/main/20260505_comprehensive.xlsx` as Sheet1 runs 123-125.
- Method explanation and source/code mapping added to the second sheet
  `20260507_summary`.

Summary:

| Mode | Overall parent-weight-sum | Overall AUC | Mean z support | Reading |
|---|---:|---:|---:|---|
| `z_norm` | 0.792 | 0.897 | 41.7 | Best of the dynamic-C variants; preserves XOR and Ring but still misses half of mixed-task support. |
| `loss_scale` | 0.719 | 0.856 | 6.2 | Too aggressive; often drives z support to 1 and destabilizes Ring. |
| `grad_scale` | 0.604 | 0.807 | 18.6 | Negative diagnostic; median gate-gradient scale is not reliable under this protocol. |

Dataset-level `z_norm` summary:

| Dataset | parent-weight-sum | AUC | Mean z support |
|---|---:|---:|---:|
| xor | 1.000 | 1.000 | 6.3 |
| ring | 1.000 | 0.992 | 69.5 |
| ring+xor | 0.500 | 0.780 | 32.8 |
| ring+xor+sum | 0.667 | 0.818 | 58.0 |

Interpretation:

- `z_norm` is the only scale-calibrated dynamic C worth carrying forward.
- `loss_scale` and `grad_scale` should be treated as negative/diagnostic unless
  the update is made much gentler.
- The mixed-task failure means this does not replace the fixed run-8 schedule as
  a final recipe yet; it mainly shows that preserving `C / ||z||_2` scale can be
  viable on single-signal tasks.
- Next decision: either migrate only `z_norm` to input-feature BN-as-A, or first
  test gentler `z_norm` variants on mixed tasks.

### BN / Batch Renorm Migration Results

Date: 2026-05-14.

Scope: P1/P2 only. Batch Renorm as-A was not run.

Result file:
`results/ablation/dynamicC_BN_BRenorm_P1P2_z_norm_20260514_full_20260514_111439.json`.

Xlsx rows: 129-140. Sheet2 rows 129-139 summarize the result.

| Variant | Base rows | New rows | Best Ring readout | Ring best-k | Ring z_support | Interpretation |
|---|---:|---:|---|---:|---:|---|
| fixed input z-score BN-as-A + `z_norm` | 99-101 | 129-131 | `A*g` / `z` | `0.833+/-0.236` | `4515.7+/-396.0` | Best support in this batch, but much denser than the original fixed BN-as-A result. Diagnostic only. |
| input-feature Batch Renorm no-A + `z_norm` | 126-128 | 132-134 | all readouts | `0.583+/-0.449` | `4461.2+/-397.9` | Negative for the Batch Renorm direction: Ring drops from `0.750` to `0.583` and support becomes much denser. |
| fixed input z-score BN no-A + `z_norm` | 102-104 | 135-137 | all readouts | `0.500+/-0.289` | `4485.0+/-365.1` | Confirms dynamic C alone does not reproduce the as-A benefit. |
| hidden Batch Renorm no-A + `z_norm` | 114-116 | 138-140 | all readouts | `0.750+/-0.382` | `3285.0+/-222.5` | Ring support matches hidden Batch Renorm no-A, but support is denser and XOR AUC is worse. |

Conclusion:

- `z_norm` adaptive C is not a sparsity fix for BN-family normalization; it
  tends to increase z support substantially.
- The only useful signal is fixed input z-score BN-as-A improving Ring support
  to `0.833+/-0.236`, but the support is too dense to treat this as a clean
  method.
- Do not promote input-feature Batch Renorm + `z_norm`.

### L1/L2 Dynamic-C Follow-Up

Date: 2026-05-14.

Source URL:
`https://www.jmlr.org/papers/volume5/hoyer04a/hoyer04a.pdf`

Implementation:

```text
s_t = ||z_t||_1 / (||z_t||_2 + eps)
s_ref = s_t at the first dynamic-C update in each phase
target_C = clip(C_phase * s_t / s_ref,
                dynamic_C_min_factor * C_phase,
                dynamic_C_max_factor * C_phase)
C_dynamic = ema * C_dynamic + (1 - ema) * target_C
```

Scope:

- Run8 base + `dynamic_C=l1_l2`.
- Fixed input z-score BN-as-A + `dynamic_C=l1_l2`.
- Same C phase anchors `[0.1, 0.2, 0.5, 1.0, 2.0]`, update interval 5,
  EMA 0.8, clamp `[0.1x, 10x]`.

Result files:

- `results/ablation/dynamicC_run8_l1_l2_20260514_full_20260514_161837.json`
- `results/ablation/dynamicC_inputBN_asA_l1_l2_20260514_full_20260514_163735.json`

Xlsx recording:

- Sheet1 run 141: run8 base + `l1_l2`.
- Sheet1 runs 142-144: fixed input z-score BN-as-A + `l1_l2`.
- Sheet2 rows 141-152 summarize the method and result.

Summary:

| Base | Ring best-k | Ring z_support | Reading |
|---|---:|---:|---|
| Run8 base + `l1_l2` | `0.917+/-0.186` | `236.7+/-96.1` | Good recovery, but worse than Run8 + `z_norm` on both Ring and sparsity. |
| Fixed input z-score BN-as-A + `l1_l2` | `0.750+/-0.250` | `2293.5+/-124.8` | Cuts BN + `z_norm` support roughly in half, but loses the `0.833` Ring gain and remains denser than no-dynamic BN-as-A. |

Interpretation:

- Current-ref `l1_l2` is a diagnostic, not a better recipe.
- The first-update reference can already be dense, especially under BN where
  `||z||_1/||z||_2` stays near `sqrt(p)`. This makes the controller too weak
  as a sparsity feedback signal.
- If L1/L2 feedback is revisited, use an explicit target effective support or
  a known-good sparse reference instead of the first dense update.

### BN Mechanism Ablation: Centering vs A Scale

Date: 2026-05-14.

Result file:
`results/ablation/norm_bn_mechanism_missing_asA_20260514_full_20260514_180639.json`

Xlsx recording:

- Sheet1 runs 145-147: `center-only as-A`, prediction input `x - mu`,
  ADMM/readout variable `z=A*g` with `A=1/sigma`.
- Sheet1 runs 148-150: `raw-prediction as-A`, prediction input raw `x`,
  ADMM/readout variable `z=A*g` with `A=1/sigma`.
- Sheet2 rows 154-165 summarize the method and result.

Summary:

| Variant | Prediction input | ADMM/readout variable | Ring best-k | Ring+XOR best-k | Ring+XOR+Sum best-k | Reading |
|---|---|---|---:|---:|---:|---|
| center-only as-A | `x - mu` | `z=A*g`, `A=1/sigma` | `1.000+/-0.000` via `A*g/z` | `0.708+/-0.093` via `A*g/z` | `0.528+/-0.062` via `A*g/z` | Strong positive; centering plus scale-aware sparse/readout variable is sufficient for Ring and improves Ring+XOR. |
| raw-prediction as-A | raw `x` | `z=A*g`, `A=1/sigma` | `0.250+/-0.250` via `A*g/z` | `0.500+/-0.000` | `0.611+/-0.079` | Negative for Ring; A in ADMM/readout alone is not enough. |
| input BN-as-A baseline | `(x - mu)/sigma` | `z=A*g`, `A=1/sigma` | `0.750+/-0.250` via `A*g/z` | `0.625+/-0.125` via `A*g/z` | `0.639+/-0.062` | Full prediction scaling is not required for Ring; it may help the sum-containing mixed task. |

Interpretation:

- Prediction-side centering is necessary for the BN-family Ring improvement.
- The useful sparse/readout variable is scale-aware `A*g`; pure centering no-A
  was weaker on Ring, while raw prediction + `A*g` fails.
- The best normalization candidate is now more specific than "input BN":
  `center-only as-A` is a primary mechanism candidate, and full z-score BN-as-A
  is a related variant that may help sum-containing mixed tasks.
- If continuing, test `center-only as-A + z_norm` before adding more unrelated
  normalization methods.
