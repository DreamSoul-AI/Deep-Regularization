# Frozen prediction test: larger C, rho and learning rate

Status: **complete**. Accepted fits: **64/64**; complete instance pairs: **32/32**.

The sole research criterion is Top-K feature recovery, reported as Recall@2. Predictions target the equal mean of two declared instances. MAE uses complete pairs only and equal task weighting for the task macro. Partial results are provisional, with no pass/fail decision.

## Predictions and assessment fixed before outcomes

Compact nominees were chosen by development cross-validation and remain fixed:

| Task | Frozen compact model | Development CV MAE | Integer exponents (C, rho, lr) | Bandwidth | Ridge |
|---|---|---:|---|---:|---:|
| Ring | learned_index | 0.181 | [1, 1, 0] | 2.000 | 0.100 |
| Xor | learned_index | 0.251 | [1, 1, 0] | 2.000 | 0.010 |

These are development selection scores, not independent test evidence. The fitted kernel operates on the declared projection of `(log10 C, log10 rho, log10 learning rate)`; projection matrices and smoothing parameters remain in `models.json` and `summary.json`.

**Ring frozen hypothesis:** the learned index is `log10(C*rho)/sqrt(2)`; the learning-rate exponent is zero. The approximation therefore predicts identical recovery for the three learning-rate paths at the same C and rho. Different observed path outcomes would contradict this invariance; the selected product is not yet an established parameter law.

**Xor frozen hypothesis:** the learned index is `log10(C*rho)/sqrt(2)`; the learning-rate exponent is zero. The approximation therefore predicts identical recovery for the three learning-rate paths at the same C and rho. Different observed path outcomes would contradict this invariance; the selected product is not yet an established parameter law.

Practical target: compact MAE ≤ 0.15 **and** an improvement over the constant baseline of at least 0.05. A compact-minus-full3D MAE gap ≤ 0.025 is only a descriptive competitiveness check. These thresholds concern conditional pair-mean prediction, not a universal parameter law.

| Task | Pairs | Compact MAE | Worst error | Constant MAE | Full3D MAE | Gain vs constant | Gap vs full3D | Practical target |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| ring | 16/16 | 0.195 | 0.438 | 0.569 | 0.325 | 0.374 | -0.130 | not met |
| xor | 16/16 | 0.112 | 0.382 | 0.532 | 0.214 | 0.420 | -0.102 | met |
| task_macro | 32/32 | 0.154 | 0.438 | 0.551 | 0.269 | 0.397 | -0.116 | not met |

Tie-ambiguous pairs are counted in `summary.json`; their point estimates remain descriptive and do not yield a definitive threshold verdict. Worst error is the largest configuration-level absolute error, including across both tasks in the macro row.

## All predeclared models

No model is promoted or renamed after seeing these outcomes.

| Task | Model | Complete pairs | MAE | Worst absolute error |
|---|---|---:|---:|---:|
| ring | constant | 16 | 0.569 | 0.788 |
| ring | alpha | 16 | 0.556 | 0.846 |
| ring | alpha_beta | 16 | 0.514 | 0.904 |
| ring | learned_index | 16 | 0.195 | 0.438 |
| ring | full3d | 16 | 0.325 | 0.721 |
| xor | constant | 16 | 0.532 | 0.610 |
| xor | alpha | 16 | 0.537 | 0.679 |
| xor | alpha_beta | 16 | 0.397 | 0.711 |
| xor | learned_index | 16 | 0.112 | 0.382 |
| xor | full3d | 16 | 0.214 | 0.647 |
| task_macro | constant | 32 | 0.551 | 0.788 |
| task_macro | alpha | 32 | 0.547 | 0.846 |
| task_macro | alpha_beta | 32 | 0.456 | 0.904 |
| task_macro | learned_index | 32 | 0.154 | 0.438 |
| task_macro | full3d | 32 | 0.269 | 0.721 |

## Frozen predictions and observed outcomes

Numbers are Recall@2 fractions (1.0 means both true features recovered). I1 and I2 remain visible because their mean can hide disagreement. An em dash means the outcome or complete-pair error is undefined. The two individual deviations are in `summary.json`; they do not enter primary MAE.

| Task | Configuration | C | rho | Learning rate | Compact prediction | Constant | Full3D | I1 | I2 | Mean | Compact absolute error |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ring | control_C | 1 | 1 | 0.001 | 0.438 | 0.788 | 0.408 | 0.000 | 0.000 | 0.000 | 0.438 |
| ring | control_rho_mid | 0.01 | 31.623 | 0.001 | 0.525 | 0.788 | 0.393 | 0.000 | 0.500 | 0.250 | 0.275 |
| ring | control_rho_high | 0.01 | 100 | 0.001 | 0.438 | 0.788 | 0.400 | 0.000 | 0.500 | 0.250 | 0.188 |
| ring | control_lr | 0.01 | 1 | 0.031623 | 0.812 | 0.788 | 1.000 | 0.500 | 1.000 | 0.750 | 0.062 |
| ring | A_mid_joint | 0.31623 | 31.623 | 0.001 | 0.323 | 0.788 | 0.377 | 0.000 | 0.500 | 0.250 | 0.073 |
| ring | A_mid_inverse_lr | 0.31623 | 31.623 | 3.1623e-05 | 0.323 | 0.788 | 0.491 | 0.000 | 0.500 | 0.250 | 0.073 |
| ring | A_mid_all_up | 0.31623 | 31.623 | 0.031623 | 0.323 | 0.788 | 0.422 | 0.000 | 0.500 | 0.250 | 0.073 |
| ring | B_mid_joint | 0.31623 | 3.1623 | 0.001 | 0.438 | 0.788 | 0.243 | 0.000 | 0.500 | 0.250 | 0.188 |
| ring | B_mid_inverse_lr | 0.31623 | 3.1623 | 3.1623e-05 | 0.438 | 0.788 | 0.295 | 0.000 | 1.000 | 0.500 | 0.062 |
| ring | B_mid_all_up | 0.31623 | 3.1623 | 0.031623 | 0.438 | 0.788 | 0.831 | 0.000 | 1.000 | 0.500 | 0.062 |
| ring | A_high_joint | 1 | 100 | 0.001 | 0.304 | 0.788 | 0.547 | 0.000 | 0.000 | 0.000 | 0.304 |
| ring | A_high_inverse_lr | 1 | 100 | 1e-05 | 0.304 | 0.788 | 0.689 | 0.000 | 0.000 | 0.000 | 0.304 |
| ring | A_high_all_up | 1 | 100 | 0.1 | 0.304 | 0.788 | 0.631 | 0.000 | 0.000 | 0.000 | 0.304 |
| ring | B_high_joint | 1 | 10 | 0.001 | 0.323 | 0.788 | 0.296 | 0.000 | 0.000 | 0.000 | 0.323 |
| ring | B_high_inverse_lr | 1 | 10 | 1e-05 | 0.323 | 0.788 | 0.531 | 0.000 | 0.500 | 0.250 | 0.073 |
| ring | B_high_all_up | 1 | 10 | 0.1 | 0.323 | 0.788 | 0.721 | 0.000 | 0.000 | 0.000 | 0.323 |
| xor | control_C | 1 | 1 | 0.001 | 0.126 | 0.610 | 0.475 | 0.000 | 0.000 | 0.000 | 0.126 |
| xor | control_rho_mid | 0.01 | 31.623 | 0.001 | 0.284 | 0.610 | 0.000 | 0.000 | 0.000 | 0.000 | 0.284 |
| xor | control_rho_high | 0.01 | 100 | 0.001 | 0.126 | 0.610 | 0.000 | 0.000 | 0.000 | 0.000 | 0.126 |
| xor | control_lr | 0.01 | 1 | 0.031623 | 0.632 | 0.610 | 0.897 | 0.000 | 0.500 | 0.250 | 0.382 |
| xor | A_mid_joint | 0.31623 | 31.623 | 0.001 | 0.000 | 0.610 | 0.059 | 0.000 | 0.000 | 0.000 | 0.000 |
| xor | A_mid_inverse_lr | 0.31623 | 31.623 | 3.1623e-05 | 0.000 | 0.610 | 0.080 | 0.000 | 0.000 | 0.000 | 0.000 |
| xor | A_mid_all_up | 0.31623 | 31.623 | 0.031623 | 0.000 | 0.610 | 0.270 | 0.000 | 0.000 | 0.000 | 0.000 |
| xor | B_mid_joint | 0.31623 | 3.1623 | 0.001 | 0.126 | 0.610 | 0.235 | 0.000 | 0.500 | 0.250 | 0.124 |
| xor | B_mid_inverse_lr | 0.31623 | 3.1623 | 3.1623e-05 | 0.126 | 0.610 | 0.000 | 0.000 | 0.000 | 0.000 | 0.126 |
| xor | B_mid_all_up | 0.31623 | 3.1623 | 0.031623 | 0.126 | 0.610 | 0.455 | 0.000 | 1.000 | 0.500 | 0.374 |
| xor | A_high_joint | 1 | 100 | 0.001 | 0.000 | 0.610 | 0.337 | 0.000 | 0.000 | 0.000 | 0.000 |
| xor | A_high_inverse_lr | 1 | 100 | 1e-05 | 0.000 | 0.610 | 0.365 | 0.000 | 0.000 | 0.000 | 0.000 |
| xor | A_high_all_up | 1 | 100 | 0.1 | 0.000 | 0.610 | 0.504 | 0.000 | 0.000 | 0.000 | 0.000 |
| xor | B_high_joint | 1 | 10 | 0.001 | 0.000 | 0.610 | 0.155 | 0.000 | 0.500 | 0.250 | 0.250 |
| xor | B_high_inverse_lr | 1 | 10 | 1e-05 | 0.000 | 0.610 | 0.086 | 0.000 | 0.000 | 0.000 | 0.000 |
| xor | B_high_all_up | 1 | 10 | 0.1 | 0.000 | 0.610 | 0.443 | 0.000 | 0.000 | 0.000 | 0.000 |

## Learning-rate path contrasts at the same C and rho

Each contrast changes learning rate while holding C, rho, data and initialization fixed. Differences are Recall@2 fractions; individual paired changes remain visible.

| Task | Anchor | Scale | Contrast | Compact predicted change | Observed mean change | I1 change | I2 change |
|---|---|---:|---|---:|---:|---:|---:|
| ring | A | 31.623 | inverse_lr minus joint | 0.000 | 0.000 | 0.000 | 0.000 |
| ring | A | 31.623 | all_up minus joint | 0.000 | 0.000 | 0.000 | 0.000 |
| ring | B | 31.623 | inverse_lr minus joint | 0.000 | 0.250 | 0.000 | 0.500 |
| ring | B | 31.623 | all_up minus joint | 0.000 | 0.250 | 0.000 | 0.500 |
| ring | A | 100 | inverse_lr minus joint | 0.000 | 0.000 | 0.000 | 0.000 |
| ring | A | 100 | all_up minus joint | 0.000 | 0.000 | 0.000 | 0.000 |
| ring | B | 100 | inverse_lr minus joint | 0.000 | 0.250 | 0.000 | 0.500 |
| ring | B | 100 | all_up minus joint | 0.000 | 0.000 | 0.000 | 0.000 |
| xor | A | 31.623 | inverse_lr minus joint | 0.000 | 0.000 | 0.000 | 0.000 |
| xor | A | 31.623 | all_up minus joint | 0.000 | 0.000 | 0.000 | 0.000 |
| xor | B | 31.623 | inverse_lr minus joint | 0.000 | -0.250 | 0.000 | -0.500 |
| xor | B | 31.623 | all_up minus joint | 0.000 | 0.250 | 0.000 | 0.500 |
| xor | A | 100 | inverse_lr minus joint | 0.000 | 0.000 | 0.000 | 0.000 |
| xor | A | 100 | all_up minus joint | 0.000 | 0.000 | 0.000 | 0.000 |
| xor | B | 100 | inverse_lr minus joint | 0.000 | -0.250 | 0.000 | -0.500 |
| xor | B | 100 | all_up minus joint | 0.000 | -0.250 | 0.000 | -0.500 |

## Figures

Each plot preserves the frozen forecasts. Grey dots show individual instances; only paired means define primary errors.

![Predicted versus observed Recall@2](figures/predicted_vs_observed.png)

![Ring scale paths](figures/paths_ring.png)

![XOR scale paths](figures/paths_xor.png)

Scale-path plots show the three matched paths from each anchor; single-parameter controls remain in the table. Multipliers use a logarithmic x axis. Lines connect tested points only and do not imply a measured continuous response.

## Evidence limits

- Only four previously observed datasets: two Ring and two XOR p128 instances.
- New parameter triples validate parameter extrapolation, not fresh-dataset generalization.
- Predictions and compact nominations are frozen; no refitting or outcome-based model selection.
- Full3D smoothing can revert toward its training target mean outside support; it is a reference, not ground truth.
- An incomplete or failed fit has undefined error; only complete instance pairs enter MAE.
- Tie-ambiguous recovery keeps the frozen point convention and bounds; it blocks a definitive threshold verdict.
- Per-instance deviations from a predicted pair mean are displayed but do not define primary MAE.

Failure and budget stoppage retain their evidence. Missing outcomes never count as zero recovery or zero prediction error. No automatic retry, extension, refitting or default promotion is part of this report.
