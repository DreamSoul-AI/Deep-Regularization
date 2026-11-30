# C, rho and learning rate: paired relationship study

Status: **stopped_failure**. Accepted fits: **44/96**; complete pairs: **22/48**.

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
| Previously observed | ring | product | 6/12 | 0.274 | 0.389 | 0 |
| Previously observed | ring | product_lr | 6/12 | 0.274 | 0.389 | 0 |
| Previously observed | ring | full3d | 6/12 | 0.207 | 0.304 | 0 |
| Previously observed | ring | quadratic_additive | 6/12 | 0.247 | 0.348 | 0 |
| Previously observed | ring | quadratic_full | 6/12 | 0.231 | 0.334 | 0 |
| Previously observed | ring | constant | 6/12 | 0.279 | 0.293 | 0 |
| Previously observed | ring | zero | 6/12 | 0.917 | 1.000 | 0 |
| Previously observed | xor | product | 5/12 | 0.419 | 0.607 | 0 |
| Previously observed | xor | product_lr | 5/12 | 0.367 | 0.466 | 0 |
| Previously observed | xor | full3d | 5/12 | 0.184 | 0.353 | 0 |
| Previously observed | xor | quadratic_additive | 5/12 | 0.391 | 0.584 | 0 |
| Previously observed | xor | quadratic_full | 5/12 | 0.321 | 0.489 | 0 |
| Previously observed | xor | constant | 5/12 | 0.383 | 0.472 | 0 |
| Previously observed | xor | zero | 5/12 | 0.900 | 1.000 | 0 |
| Previously observed | macro | product | 11/24 | 0.347 | 0.607 | 0 |
| Previously observed | macro | product_lr | 11/24 | 0.321 | 0.466 | 0 |
| Previously observed | macro | full3d | 11/24 | 0.195 | 0.353 | 0 |
| Previously observed | macro | quadratic_additive | 11/24 | 0.319 | 0.584 | 0 |
| Previously observed | macro | quadratic_full | 11/24 | 0.276 | 0.489 | 0 |
| Previously observed | macro | constant | 11/24 | 0.331 | 0.472 | 0 |
| Previously observed | macro | zero | 11/24 | 0.908 | 1.000 | 0 |
| Fresh | ring | product | 6/12 | 0.270 | 0.611 | 0 |
| Fresh | ring | product_lr | 6/12 | 0.270 | 0.611 | 0 |
| Fresh | ring | full3d | 6/12 | 0.265 | 0.661 | 0 |
| Fresh | ring | quadratic_additive | 6/12 | 0.262 | 0.663 | 0 |
| Fresh | ring | quadratic_full | 6/12 | 0.256 | 0.644 | 0 |
| Fresh | ring | constant | 6/12 | 0.306 | 0.707 | 0 |
| Fresh | ring | zero | 6/12 | 0.708 | 1.000 | 0 |
| Fresh | xor | product | 5/12 | 0.219 | 0.460 | 0 |
| Fresh | xor | product_lr | 5/12 | 0.188 | 0.466 | 0 |
| Fresh | xor | full3d | 5/12 | 0.126 | 0.191 | 0 |
| Fresh | xor | quadratic_additive | 5/12 | 0.191 | 0.435 | 0 |
| Fresh | xor | quadratic_full | 5/12 | 0.125 | 0.341 | 0 |
| Fresh | xor | constant | 5/12 | 0.194 | 0.472 | 0 |
| Fresh | xor | zero | 5/12 | 0.700 | 1.000 | 0 |
| Fresh | macro | product | 11/24 | 0.244 | 0.611 | 0 |
| Fresh | macro | product_lr | 11/24 | 0.229 | 0.611 | 0 |
| Fresh | macro | full3d | 11/24 | 0.195 | 0.661 | 0 |
| Fresh | macro | quadratic_additive | 11/24 | 0.226 | 0.663 | 0 |
| Fresh | macro | quadratic_full | 11/24 | 0.191 | 0.644 | 0 |
| Fresh | macro | constant | 11/24 | 0.250 | 0.707 | 0 |
| Fresh | macro | zero | 11/24 | 0.704 | 1.000 | 0 |

## Parameter relationships

Contrasts are computed within each instance before averaging its cohort. A nonzero contrast challenges an exact invariance on these tested settings; it does not establish a population law. Zero observed change is not proof of invariance. Bounds retain the frozen Top-K tie convention; ambiguous contrasts remain descriptive.

- Fixed product: `(C=.08,rho=1) - (C=.02,rho=4)`, so C*rho=0.08 in both conditions. The original product-only response predicts zero change.
- Fixed ratio: `(C=.08,rho=4) - (C=.02,rho=1)`, so C/rho=0.02 in both conditions.
- C and rho effects each change only that parameter, conditional on the other two. Their difference of differences measures the C-by-rho interaction at each learning rate.
- Learning-rate contrasts compare high versus low and middle versus the mean of the two endpoints, separately at all four C/rho combinations. The second contrast is discrete curvature on this equally spaced log grid, not proof of a continuous optimum.

| Cohort | Task | Contrast | Instance changes | Mean | Tie bounds | Product-only forecast | Nominated forecast |
|---|---|---|---|---:|---|---:|---:|
| Previously observed | ring | Product fixed; lr=0.0002 | I1: —, I2: — | — | [—, —] | 0.000 | -0.314 |
| Previously observed | ring | Ratio fixed; lr=0.0002 | I1: —, I2: — | — | [—, —] | -0.281 | -0.258 |
| Previously observed | ring | Product fixed; lr=0.001 | I1: —, I2: — | — | [—, —] | 0.000 | -0.176 |
| Previously observed | ring | Ratio fixed; lr=0.001 | I1: —, I2: — | — | [—, —] | -0.281 | -0.288 |
| Previously observed | ring | Product fixed; lr=0.005 | I1: —, I2: — | — | [—, —] | 0.000 | -0.004 |
| Previously observed | ring | Ratio fixed; lr=0.005 | I1: —, I2: — | — | [—, —] | -0.281 | -0.313 |
| Previously observed | xor | Product fixed; lr=0.0002 | I1: —, I2: — | — | [—, —] | 0.000 | -0.322 |
| Previously observed | xor | Ratio fixed; lr=0.0002 | I1: —, I2: — | — | [—, —] | -0.287 | -0.183 |
| Previously observed | xor | Product fixed; lr=0.001 | I1: —, I2: — | — | [—, —] | 0.000 | 0.046 |
| Previously observed | xor | Ratio fixed; lr=0.001 | I1: —, I2: — | — | [—, —] | -0.287 | -0.472 |
| Previously observed | xor | Product fixed; lr=0.005 | I1: —, I2: — | — | [—, —] | 0.000 | 0.240 |
| Previously observed | xor | Ratio fixed; lr=0.005 | I1: —, I2: — | — | [—, —] | -0.287 | -0.597 |
| Fresh | ring | Product fixed; lr=0.0002 | I3: —, I4: — | — | [—, —] | 0.000 | -0.314 |
| Fresh | ring | Ratio fixed; lr=0.0002 | I3: —, I4: — | — | [—, —] | -0.281 | -0.258 |
| Fresh | ring | Product fixed; lr=0.001 | I3: —, I4: — | — | [—, —] | 0.000 | -0.176 |
| Fresh | ring | Ratio fixed; lr=0.001 | I3: —, I4: — | — | [—, —] | -0.281 | -0.288 |
| Fresh | ring | Product fixed; lr=0.005 | I3: —, I4: — | — | [—, —] | 0.000 | -0.004 |
| Fresh | ring | Ratio fixed; lr=0.005 | I3: —, I4: — | — | [—, —] | -0.281 | -0.313 |
| Fresh | xor | Product fixed; lr=0.0002 | I3: —, I4: — | — | [—, —] | 0.000 | -0.322 |
| Fresh | xor | Ratio fixed; lr=0.0002 | I3: —, I4: — | — | [—, —] | -0.287 | -0.183 |
| Fresh | xor | Product fixed; lr=0.001 | I3: —, I4: — | — | [—, —] | 0.000 | 0.046 |
| Fresh | xor | Ratio fixed; lr=0.001 | I3: —, I4: — | — | [—, —] | -0.287 | -0.472 |
| Fresh | xor | Product fixed; lr=0.005 | I3: —, I4: — | — | [—, —] | 0.000 | 0.240 |
| Fresh | xor | Ratio fixed; lr=0.005 | I3: —, I4: — | — | [—, —] | -0.287 | -0.597 |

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
| Previously observed | ring | 0.08 | 1 | 0.0002 | I1: —, I2: — | — | [—, —] | 0.497 |
| Previously observed | ring | 0.08 | 1 | 0.001 | I1: —, I2: — | — | [—, —] | 0.520 |
| Previously observed | ring | 0.08 | 1 | 0.005 | I1: —, I2: — | — | [—, —] | 0.657 |
| Previously observed | ring | 0.08 | 4 | 0.0002 | I1: —, I2: — | — | [—, —] | 0.525 |
| Previously observed | ring | 0.08 | 4 | 0.001 | I1: —, I2: — | — | [—, —] | 0.489 |
| Previously observed | ring | 0.08 | 4 | 0.005 | I1: —, I2: — | — | [—, —] | 0.541 |
| Previously observed | xor | 0.02 | 1 | 0.0002 | I1: 1.000, I2: 1.000 | 1.000 | [1.000, 1.000] | 0.647 |
| Previously observed | xor | 0.02 | 1 | 0.001 | I1: 1.000, I2: 1.000 | 1.000 | [1.000, 1.000] | 0.835 |
| Previously observed | xor | 0.02 | 1 | 0.005 | I1: 1.000, I2: 1.000 | 1.000 | [1.000, 1.000] | 0.913 |
| Previously observed | xor | 0.02 | 4 | 0.0002 | I1: 1.000, I2: 1.000 | 1.000 | [1.000, 1.000] | 0.691 |
| Previously observed | xor | 0.02 | 4 | 0.001 | I1: 0.000, I2: 1.000 | 0.500 | [0.500, 0.500] | 0.493 |
| Previously observed | xor | 0.02 | 4 | 0.005 | I1: —, I2: — | — | [—, —] | 0.455 |
| Previously observed | xor | 0.08 | 1 | 0.0002 | I1: —, I2: — | — | [—, —] | 0.369 |
| Previously observed | xor | 0.08 | 1 | 0.001 | I1: —, I2: — | — | [—, —] | 0.539 |
| Previously observed | xor | 0.08 | 1 | 0.005 | I1: —, I2: — | — | [—, —] | 0.695 |
| Previously observed | xor | 0.08 | 4 | 0.0002 | I1: —, I2: — | — | [—, —] | 0.465 |
| Previously observed | xor | 0.08 | 4 | 0.001 | I1: —, I2: — | — | [—, —] | 0.363 |
| Previously observed | xor | 0.08 | 4 | 0.005 | I1: —, I2: — | — | [—, —] | 0.316 |
| Fresh | ring | 0.02 | 1 | 0.0002 | I3: 1.000, I4: 1.000 | 1.000 | [1.000, 1.000] | 0.783 |
| Fresh | ring | 0.02 | 1 | 0.001 | I3: 1.000, I4: 1.000 | 1.000 | [1.000, 1.000] | 0.776 |
| Fresh | ring | 0.02 | 1 | 0.005 | I3: 1.000, I4: 0.500 | 0.750 | [0.750, 0.750] | 0.855 |
| Fresh | ring | 0.02 | 4 | 0.0002 | I3: 1.000, I4: 1.000 | 1.000 | [1.000, 1.000] | 0.811 |
| Fresh | ring | 0.02 | 4 | 0.001 | I3: 0.500, I4: 0.500 | 0.500 | [0.500, 0.500] | 0.696 |
| Fresh | ring | 0.02 | 4 | 0.005 | I3: 0.000, I4: 0.000 | 0.000 | [0.000, 0.000] | 0.661 |
| Fresh | ring | 0.08 | 1 | 0.0002 | I3: —, I4: — | — | [—, —] | 0.497 |
| Fresh | ring | 0.08 | 1 | 0.001 | I3: —, I4: — | — | [—, —] | 0.520 |
| Fresh | ring | 0.08 | 1 | 0.005 | I3: —, I4: — | — | [—, —] | 0.657 |
| Fresh | ring | 0.08 | 4 | 0.0002 | I3: —, I4: — | — | [—, —] | 0.525 |
| Fresh | ring | 0.08 | 4 | 0.001 | I3: —, I4: — | — | [—, —] | 0.489 |
| Fresh | ring | 0.08 | 4 | 0.005 | I3: —, I4: — | — | [—, —] | 0.541 |
| Fresh | xor | 0.02 | 1 | 0.0002 | I3: 1.000, I4: 0.500 | 0.750 | [0.750, 0.750] | 0.647 |
| Fresh | xor | 0.02 | 1 | 0.001 | I3: 1.000, I4: 1.000 | 1.000 | [1.000, 1.000] | 0.835 |
| Fresh | xor | 0.02 | 1 | 0.005 | I3: 1.000, I4: 0.500 | 0.750 | [0.750, 0.750] | 0.913 |
| Fresh | xor | 0.02 | 4 | 0.0002 | I3: 1.000, I4: 0.000 | 0.500 | [0.500, 0.500] | 0.691 |
| Fresh | xor | 0.02 | 4 | 0.001 | I3: 1.000, I4: 0.000 | 0.500 | [0.500, 0.500] | 0.493 |
| Fresh | xor | 0.02 | 4 | 0.005 | I3: —, I4: — | — | [—, —] | 0.455 |
| Fresh | xor | 0.08 | 1 | 0.0002 | I3: —, I4: — | — | [—, —] | 0.369 |
| Fresh | xor | 0.08 | 1 | 0.001 | I3: —, I4: — | — | [—, —] | 0.539 |
| Fresh | xor | 0.08 | 1 | 0.005 | I3: —, I4: — | — | [—, —] | 0.695 |
| Fresh | xor | 0.08 | 4 | 0.0002 | I3: —, I4: — | — | [—, —] | 0.465 |
| Fresh | xor | 0.08 | 4 | 0.001 | I3: —, I4: — | — | [—, —] | 0.363 |
| Fresh | xor | 0.08 | 4 | 0.005 | I3: —, I4: — | — | [—, —] | 0.316 |

## Figures

![Previously observed instances](figures/recovery_old.png)

![Fresh instances](figures/recovery_fresh.png)

![Forecast errors](figures/prediction_errors.png)

![C and rho contrasts](figures/contrasts_C_rho.png)

![Learning-rate contrasts](figures/contrasts_lr.png)

Contrast ranges show the two individual values, not confidence intervals. Lines join tested settings only. The original studies and their plots are unchanged.

Recorded stoppage: `rel_c0_r1_l2_xor_i1`; Worker rel_c0_r1_l2_xor_i1 exited 1; inspect rel_c0_r1_l2_xor_i1.txt. Remaining errors and outcomes are undefined.

## Interpretation limits

- Two fresh instances per task permit a small prospective check of predeclared relationships, not broad population inference. Previously observed instances remain a separate comparison cohort.
- Each fixed-product or fixed-ratio contrast changes both C and rho; the full factorial supplies separate effects and interactions for interpretation.
- Finite Adam training and the changing ADMM state do not imply invariance of recovery under a single product or ratio. No convergence or universal recovery law is claimed.
- Model errors, contrasts and bounds preserve the frozen final-epoch Recall@2 definition. Native prediction, sparsity and margins are not success criteria or tie-breakers.
- No automatic retry, extension, post-outcome refitting or promotion of defaults is part of this report.
