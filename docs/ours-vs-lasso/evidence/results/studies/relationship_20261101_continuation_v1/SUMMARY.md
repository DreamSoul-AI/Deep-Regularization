# C, rho and learning rate: paired relationship study

Status: **complete**. Accepted fits: **96/96**; complete pairs: **48/48**.

This separately authorized continuation reuses **44** accepted parent fits and plans **52** fits, including one restart of the job stopped by a status-file access error. Accepted so far: **44 reused + 52 newly completed**. The original failure record is preserved. Reuse supplies no new independent confirmation; models, forecasts and scientific settings remain fixed.

The outcome is Top-K feature recovery (Recall@2), not classification accuracy. The 12 configurations form a full 2 x 2 x 3 factorial: C={0.02,0.08}, rho={1,4}, learning rate={0.0002,0.001,0.005}. Training remains fixed at 120 epochs.

Previously observed instances 1/2 and fresh instances 3/4 are reported separately. Each task/cohort has only two independent instances. The same frozen response forecasts are assessed against each cohort; individual outcomes are never pooled into a four-instance confirmation.

## Frozen model nominations

| Task | Preselected model |
|---|---|
| ring | full3d |
| xor | full3d |

Nominations remain fixed from development data. No response model is refitted or selected using these outcomes.

## Forecast errors

MAE compares a frozen forecast with a complete two-instance mean. Macro rows weight Ring and XOR equally within each cohort. Missing or failed outcomes have undefined errors, and incomplete pairs never enter MAE. Smaller error concerns the response estimate; it does not establish better feature recovery.

| Cohort | Task | Model | Complete pairs | MAE | Worst absolute error | Ambiguous pairs |
|---|---|---|---:|---:|---:|---:|
| Previously observed | ring | product | 12/12 | 0.238 | 0.389 | 0 |
| Previously observed | ring | product_lr | 12/12 | 0.238 | 0.389 | 0 |
| Previously observed | ring | full3d | 12/12 | 0.181 | 0.343 | 0 |
| Previously observed | ring | quadratic_additive | 12/12 | 0.223 | 0.398 | 0 |
| Previously observed | ring | quadratic_full | 12/12 | 0.208 | 0.354 | 0 |
| Previously observed | ring | constant | 12/12 | 0.257 | 0.457 | 0 |
| Previously observed | ring | zero | 12/12 | 0.750 | 1.000 | 0 |
| Previously observed | xor | product | 12/12 | 0.299 | 0.607 | 0 |
| Previously observed | xor | product_lr | 12/12 | 0.286 | 0.581 | 0 |
| Previously observed | xor | full3d | 12/12 | 0.152 | 0.353 | 0 |
| Previously observed | xor | quadratic_additive | 12/12 | 0.280 | 0.584 | 0 |
| Previously observed | xor | quadratic_full | 12/12 | 0.234 | 0.489 | 0 |
| Previously observed | xor | constant | 12/12 | 0.276 | 0.472 | 0 |
| Previously observed | xor | zero | 12/12 | 0.646 | 1.000 | 0 |
| Previously observed | macro | product | 24/24 | 0.269 | 0.607 | 0 |
| Previously observed | macro | product_lr | 24/24 | 0.262 | 0.581 | 0 |
| Previously observed | macro | full3d | 24/24 | 0.167 | 0.353 | 0 |
| Previously observed | macro | quadratic_additive | 24/24 | 0.252 | 0.584 | 0 |
| Previously observed | macro | quadratic_full | 24/24 | 0.221 | 0.489 | 0 |
| Previously observed | macro | constant | 24/24 | 0.266 | 0.472 | 0 |
| Previously observed | macro | zero | 24/24 | 0.698 | 1.000 | 0 |
| Fresh | ring | product | 12/12 | 0.287 | 0.611 | 0 |
| Fresh | ring | product_lr | 12/12 | 0.287 | 0.611 | 0 |
| Fresh | ring | full3d | 12/12 | 0.273 | 0.661 | 0 |
| Fresh | ring | quadratic_additive | 12/12 | 0.293 | 0.663 | 0 |
| Fresh | ring | quadratic_full | 12/12 | 0.284 | 0.644 | 0 |
| Fresh | ring | constant | 12/12 | 0.368 | 0.707 | 0 |
| Fresh | ring | zero | 12/12 | 0.542 | 1.000 | 0 |
| Fresh | xor | product | 12/12 | 0.213 | 0.607 | 0 |
| Fresh | xor | product_lr | 12/12 | 0.190 | 0.581 | 0 |
| Fresh | xor | full3d | 12/12 | 0.129 | 0.305 | 0 |
| Fresh | xor | quadratic_additive | 12/12 | 0.187 | 0.517 | 0 |
| Fresh | xor | quadratic_full | 12/12 | 0.149 | 0.440 | 0 |
| Fresh | xor | constant | 12/12 | 0.176 | 0.472 | 0 |
| Fresh | xor | zero | 12/12 | 0.583 | 1.000 | 0 |
| Fresh | macro | product | 24/24 | 0.250 | 0.611 | 0 |
| Fresh | macro | product_lr | 24/24 | 0.239 | 0.611 | 0 |
| Fresh | macro | full3d | 24/24 | 0.201 | 0.661 | 0 |
| Fresh | macro | quadratic_additive | 24/24 | 0.240 | 0.663 | 0 |
| Fresh | macro | quadratic_full | 24/24 | 0.217 | 0.644 | 0 |
| Fresh | macro | constant | 24/24 | 0.272 | 0.707 | 0 |
| Fresh | macro | zero | 24/24 | 0.562 | 1.000 | 0 |

## Parameter relationships

Contrasts are computed within each instance before averaging its cohort. A nonzero contrast challenges an exact invariance on these tested settings; it does not establish a population law. Zero observed change is not proof of invariance. Bounds retain the frozen Top-K tie convention; ambiguous contrasts remain descriptive.

- Fixed product: `(C=.08,rho=1) - (C=.02,rho=4)`, so C*rho=0.08 in both conditions. The original product-only response predicts zero change.
- Fixed ratio: `(C=.08,rho=4) - (C=.02,rho=1)`, so C/rho=0.02 in both conditions.
- C and rho effects each change only that parameter, conditional on the other two. Their difference of differences measures the C-by-rho interaction at each learning rate.
- Learning-rate contrasts compare high versus low and middle versus the mean of the two endpoints, separately at all four C/rho combinations. The second contrast is discrete curvature on this equally spaced log grid, not proof of a continuous optimum.

| Cohort | Task | Contrast | Instance changes | Mean | Tie bounds | Product-only forecast | Nominated forecast |
|---|---|---|---|---:|---|---:|---:|
| Previously observed | ring | Product fixed; lr=0.0002 | I1: -1.000, I2: -0.500 | -0.750 | [-0.750, -0.750] | 0.000 | -0.314 |
| Previously observed | ring | Ratio fixed; lr=0.0002 | I1: -1.000, I2: 0.000 | -0.500 | [-0.500, -0.500] | -0.281 | -0.258 |
| Previously observed | ring | Product fixed; lr=0.001 | I1: -1.000, I2: 0.000 | -0.500 | [-0.500, -0.500] | 0.000 | -0.176 |
| Previously observed | ring | Ratio fixed; lr=0.001 | I1: -0.500, I2: 0.000 | -0.250 | [-0.250, -0.250] | -0.281 | -0.288 |
| Previously observed | ring | Product fixed; lr=0.005 | I1: 0.500, I2: 0.500 | 0.500 | [0.500, 0.500] | 0.000 | -0.004 |
| Previously observed | ring | Ratio fixed; lr=0.005 | I1: -1.000, I2: 0.000 | -0.500 | [-0.500, -0.500] | -0.281 | -0.313 |
| Previously observed | xor | Product fixed; lr=0.0002 | I1: -1.000, I2: -0.500 | -0.750 | [-0.750, -0.750] | 0.000 | -0.322 |
| Previously observed | xor | Ratio fixed; lr=0.0002 | I1: -1.000, I2: 0.000 | -0.500 | [-0.500, -0.500] | -0.287 | -0.183 |
| Previously observed | xor | Product fixed; lr=0.001 | I1: 0.000, I2: 0.000 | 0.000 | [0.000, 0.000] | 0.000 | 0.046 |
| Previously observed | xor | Ratio fixed; lr=0.001 | I1: -1.000, I2: 0.000 | -0.500 | [-0.500, -0.500] | -0.287 | -0.472 |
| Previously observed | xor | Product fixed; lr=0.005 | I1: 1.000, I2: 0.500 | 0.750 | [0.750, 0.750] | 0.000 | 0.240 |
| Previously observed | xor | Ratio fixed; lr=0.005 | I1: -1.000, I2: -0.500 | -0.750 | [-0.750, -0.750] | -0.287 | -0.597 |
| Fresh | ring | Product fixed; lr=0.0002 | I3: -1.000, I4: -1.000 | -1.000 | [-1.000, -1.000] | 0.000 | -0.314 |
| Fresh | ring | Ratio fixed; lr=0.0002 | I3: -1.000, I4: -0.500 | -0.750 | [-0.750, -0.750] | -0.281 | -0.258 |
| Fresh | ring | Product fixed; lr=0.001 | I3: 0.000, I4: -0.500 | -0.250 | [-0.250, -0.250] | 0.000 | -0.176 |
| Fresh | ring | Ratio fixed; lr=0.001 | I3: -0.500, I4: -0.500 | -0.500 | [-0.500, -0.500] | -0.281 | -0.288 |
| Fresh | ring | Product fixed; lr=0.005 | I3: 1.000, I4: 1.000 | 1.000 | [1.000, 1.000] | 0.000 | -0.004 |
| Fresh | ring | Ratio fixed; lr=0.005 | I3: -1.000, I4: 0.000 | -0.500 | [-0.500, -0.500] | -0.281 | -0.313 |
| Fresh | xor | Product fixed; lr=0.0002 | I3: 0.000, I4: 0.000 | 0.000 | [0.000, 0.000] | 0.000 | -0.322 |
| Fresh | xor | Ratio fixed; lr=0.0002 | I3: 0.000, I4: -0.500 | -0.250 | [-0.250, -0.250] | -0.287 | -0.183 |
| Fresh | xor | Product fixed; lr=0.001 | I3: 0.000, I4: 0.000 | 0.000 | [0.000, 0.000] | 0.000 | 0.046 |
| Fresh | xor | Ratio fixed; lr=0.001 | I3: 0.000, I4: -1.000 | -0.500 | [-0.500, -0.500] | -0.287 | -0.472 |
| Fresh | xor | Product fixed; lr=0.005 | I3: 0.500, I4: 1.000 | 0.750 | [0.750, 0.750] | 0.000 | 0.240 |
| Fresh | xor | Ratio fixed; lr=0.005 | I3: -0.500, I4: -0.500 | -0.500 | [-0.500, -0.500] | -0.287 | -0.597 |

All 116 cohort/task contrast records, their exact weighted terms, per-instance changes, bounds and seven frozen forecasts are in `summary.json`.

## Every outcome and its frozen estimate

| Cohort | Task | C | rho | Learning rate | Instance outcomes | Mean Recall@2 | Mean bounds | Nominated forecast |
|---|---|---:|---:|---:|---|---:|---|---:|
| Previously observed | ring | 0.02 | 1 | 0.0002 | I1: 1.000, I2: 1.000 | 1.000 | [1.000, 1.000] | 0.783 |
| Previously observed | ring | 0.02 | 1 | 0.001 | I1: 1.000, I2: 1.000 | 1.000 | [1.000, 1.000] | 0.776 |
| Previously observed | ring | 0.02 | 1 | 0.005 | I1: 1.000, I2: 1.000 | 1.000 | [1.000, 1.000] | 0.855 |
| Previously observed | ring | 0.02 | 4 | 0.0002 | I1: 1.000, I2: 1.000 | 1.000 | [1.000, 1.000] | 0.811 |
| Previously observed | ring | 0.02 | 4 | 0.001 | I1: 1.000, I2: 1.000 | 1.000 | [1.000, 1.000] | 0.696 |
| Previously observed | ring | 0.02 | 4 | 0.005 | I1: 0.500, I2: 0.500 | 0.500 | [0.500, 0.500] | 0.661 |
| Previously observed | ring | 0.08 | 1 | 0.0002 | I1: 0.000, I2: 0.500 | 0.250 | [0.250, 0.250] | 0.497 |
| Previously observed | ring | 0.08 | 1 | 0.001 | I1: 0.000, I2: 1.000 | 0.500 | [0.500, 0.500] | 0.520 |
| Previously observed | ring | 0.08 | 1 | 0.005 | I1: 1.000, I2: 1.000 | 1.000 | [1.000, 1.000] | 0.657 |
| Previously observed | ring | 0.08 | 4 | 0.0002 | I1: 0.000, I2: 1.000 | 0.500 | [0.500, 0.500] | 0.525 |
| Previously observed | ring | 0.08 | 4 | 0.001 | I1: 0.500, I2: 1.000 | 0.750 | [0.750, 0.750] | 0.489 |
| Previously observed | ring | 0.08 | 4 | 0.005 | I1: 0.000, I2: 1.000 | 0.500 | [0.500, 0.500] | 0.541 |
| Previously observed | xor | 0.02 | 1 | 0.0002 | I1: 1.000, I2: 1.000 | 1.000 | [1.000, 1.000] | 0.647 |
| Previously observed | xor | 0.02 | 1 | 0.001 | I1: 1.000, I2: 1.000 | 1.000 | [1.000, 1.000] | 0.835 |
| Previously observed | xor | 0.02 | 1 | 0.005 | I1: 1.000, I2: 1.000 | 1.000 | [1.000, 1.000] | 0.913 |
| Previously observed | xor | 0.02 | 4 | 0.0002 | I1: 1.000, I2: 1.000 | 1.000 | [1.000, 1.000] | 0.691 |
| Previously observed | xor | 0.02 | 4 | 0.001 | I1: 0.000, I2: 1.000 | 0.500 | [0.500, 0.500] | 0.493 |
| Previously observed | xor | 0.02 | 4 | 0.005 | I1: 0.000, I2: 0.500 | 0.250 | [0.250, 0.250] | 0.455 |
| Previously observed | xor | 0.08 | 1 | 0.0002 | I1: 0.000, I2: 0.500 | 0.250 | [0.250, 0.250] | 0.369 |
| Previously observed | xor | 0.08 | 1 | 0.001 | I1: 0.000, I2: 1.000 | 0.500 | [0.500, 0.500] | 0.539 |
| Previously observed | xor | 0.08 | 1 | 0.005 | I1: 1.000, I2: 1.000 | 1.000 | [1.000, 1.000] | 0.695 |
| Previously observed | xor | 0.08 | 4 | 0.0002 | I1: 0.000, I2: 1.000 | 0.500 | [0.500, 0.500] | 0.465 |
| Previously observed | xor | 0.08 | 4 | 0.001 | I1: 0.000, I2: 1.000 | 0.500 | [0.500, 0.500] | 0.363 |
| Previously observed | xor | 0.08 | 4 | 0.005 | I1: 0.000, I2: 0.500 | 0.250 | [0.250, 0.250] | 0.316 |
| Fresh | ring | 0.02 | 1 | 0.0002 | I3: 1.000, I4: 1.000 | 1.000 | [1.000, 1.000] | 0.783 |
| Fresh | ring | 0.02 | 1 | 0.001 | I3: 1.000, I4: 1.000 | 1.000 | [1.000, 1.000] | 0.776 |
| Fresh | ring | 0.02 | 1 | 0.005 | I3: 1.000, I4: 0.500 | 0.750 | [0.750, 0.750] | 0.855 |
| Fresh | ring | 0.02 | 4 | 0.0002 | I3: 1.000, I4: 1.000 | 1.000 | [1.000, 1.000] | 0.811 |
| Fresh | ring | 0.02 | 4 | 0.001 | I3: 0.500, I4: 0.500 | 0.500 | [0.500, 0.500] | 0.696 |
| Fresh | ring | 0.02 | 4 | 0.005 | I3: 0.000, I4: 0.000 | 0.000 | [0.000, 0.000] | 0.661 |
| Fresh | ring | 0.08 | 1 | 0.0002 | I3: 0.000, I4: 0.000 | 0.000 | [0.000, 0.000] | 0.497 |
| Fresh | ring | 0.08 | 1 | 0.001 | I3: 0.500, I4: 0.000 | 0.250 | [0.250, 0.250] | 0.520 |
| Fresh | ring | 0.08 | 1 | 0.005 | I3: 1.000, I4: 1.000 | 1.000 | [1.000, 1.000] | 0.657 |
| Fresh | ring | 0.08 | 4 | 0.0002 | I3: 0.000, I4: 0.500 | 0.250 | [0.250, 0.250] | 0.525 |
| Fresh | ring | 0.08 | 4 | 0.001 | I3: 0.500, I4: 0.500 | 0.500 | [0.500, 0.500] | 0.489 |
| Fresh | ring | 0.08 | 4 | 0.005 | I3: 0.000, I4: 0.500 | 0.250 | [0.250, 0.250] | 0.541 |
| Fresh | xor | 0.02 | 1 | 0.0002 | I3: 1.000, I4: 0.500 | 0.750 | [0.750, 0.750] | 0.647 |
| Fresh | xor | 0.02 | 1 | 0.001 | I3: 1.000, I4: 1.000 | 1.000 | [1.000, 1.000] | 0.835 |
| Fresh | xor | 0.02 | 1 | 0.005 | I3: 1.000, I4: 0.500 | 0.750 | [0.750, 0.750] | 0.913 |
| Fresh | xor | 0.02 | 4 | 0.0002 | I3: 1.000, I4: 0.000 | 0.500 | [0.500, 0.500] | 0.691 |
| Fresh | xor | 0.02 | 4 | 0.001 | I3: 1.000, I4: 0.000 | 0.500 | [0.500, 0.500] | 0.493 |
| Fresh | xor | 0.02 | 4 | 0.005 | I3: 0.500, I4: 0.000 | 0.250 | [0.250, 0.250] | 0.455 |
| Fresh | xor | 0.08 | 1 | 0.0002 | I3: 1.000, I4: 0.000 | 0.500 | [0.500, 0.500] | 0.369 |
| Fresh | xor | 0.08 | 1 | 0.001 | I3: 1.000, I4: 0.000 | 0.500 | [0.500, 0.500] | 0.539 |
| Fresh | xor | 0.08 | 1 | 0.005 | I3: 1.000, I4: 1.000 | 1.000 | [1.000, 1.000] | 0.695 |
| Fresh | xor | 0.08 | 4 | 0.0002 | I3: 1.000, I4: 0.000 | 0.500 | [0.500, 0.500] | 0.465 |
| Fresh | xor | 0.08 | 4 | 0.001 | I3: 1.000, I4: 0.000 | 0.500 | [0.500, 0.500] | 0.363 |
| Fresh | xor | 0.08 | 4 | 0.005 | I3: 0.500, I4: 0.000 | 0.250 | [0.250, 0.250] | 0.316 |

## Figures

![Previously observed instances](figures/recovery_old.png)

![Fresh instances](figures/recovery_fresh.png)

![Forecast errors](figures/prediction_errors.png)

![C and rho contrasts](figures/contrasts_C_rho.png)

![Learning-rate contrasts](figures/contrasts_lr.png)

Contrast ranges show the two individual values, not confidence intervals. Lines join tested settings only. The original studies and their plots are unchanged.

## Interpretation limits

- Two fresh instances per task permit a small prospective check of predeclared relationships, not broad population inference. Previously observed instances remain a separate comparison cohort.
- Each fixed-product or fixed-ratio contrast changes both C and rho; the full factorial supplies separate effects and interactions for interpretation.
- Finite Adam training and the changing ADMM state do not imply invariance of recovery under a single product or ratio. No convergence or universal recovery law is claimed.
- Model errors, contrasts and bounds preserve the frozen final-epoch Recall@2 definition. Native prediction, sparsity and margins are not success criteria or tie-breakers.
- No automatic retry, extension, post-outcome refitting or promotion of defaults is part of this report.
