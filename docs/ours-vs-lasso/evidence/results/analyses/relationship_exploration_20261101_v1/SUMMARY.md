# Exploring the C, rho and learning-rate relationship

**Saved-outcome exploration; Top-K Recall@2 only.** All 600 existing outcomes have already been inspected. The response models describe observed parameter behavior; they do not establish a governing law.

## Matched retrospective error

MAE is in percentage points of the paired mean Recall@2. Each cohort is kept separate; macro averages Ring and XOR equally.

| Assessment | Task | Product | Product + LR | Full 3D | Additive quadratic | Pairwise quadratic | Training mean | Zero |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Main: nested smoothing CV | ring | 18.18 | 18.63 | 15.86 | 18.77 | 16.96 | 25.10 | 78.80 |
| Main: nested smoothing CV | xor | 25.42 | 24.88 | 19.95 | 24.56 | 24.24 | 31.58 | 61.00 |
| Main: nested smoothing CV | macro | 21.80 | 21.75 | 17.90 | 21.66 | 20.60 | 28.34 | 69.90 |
| Upper-C: retrospective | ring | 30.20 | 30.20 | 32.06 | 28.84 | 34.13 | 43.78 | 44.44 |
| Upper-C: retrospective | xor | 26.66 | 24.34 | 43.93 | 29.76 | 26.79 | 41.56 | 19.44 |
| Upper-C: retrospective | macro | 28.43 | 27.27 | 38.00 | 29.30 | 30.46 | 42.67 | 31.94 |
| Larger scales: retrospective | ring | 19.51 | 19.51 | 44.03 | 9.36 | 11.16 | 56.93 | 21.88 |
| Larger scales: retrospective | xor | 11.20 | 26.47 | 31.10 | 7.35 | 6.77 | 53.19 | 7.81 |
| Larger scales: retrospective | macro | 15.36 | 22.99 | 37.56 | 8.36 | 8.96 | 55.06 | 14.84 |

![Retrospective errors](figures/01_retrospective_errors.png)

## What adding coordinates changes

The anisotropic product-plus-learning-rate model includes infinite learning-rate bandwidth: it can exactly recover product-only behavior. Unlike the previous isotropic comparison, adding a coordinate therefore does not force that coordinate to influence distances. Full 3D retains the C/rho information lost by the product. Additive and pairwise quadratic models compare six main terms against nine terms that also include log-coordinate interactions.

| Task | Fitting scope | Product+LR bandwidths (product, LR) | Full 3D bandwidths (C, rho, LR) | Development-selected family |
|---|---|---|---|---|
| ring | main | 2.0, infinity (ignored) | 0.5, 1.0, 2.0 | full3d |
| ring | all_development | 2.0, infinity (ignored) | 2.0, 2.0, 2.0 | full3d |
| xor | main | 2.0, 0.5 | 2.0, 0.5, 0.5 | full3d |
| xor | all_development | 2.0, 0.5 | 2.0, 1.0, 0.5 | full3d |

Candidate counts differ: product 9, product+LR 36, full3D 81, additive quadratic 5, pairwise quadratic 5. Main nested CV tunes candidates within each outer training set, but cannot undo choosing these model families after observing historical results.

## What a product coordinate necessarily loses on these observed points

For every set of identical represented coordinates, the median paired outcome minimizes absolute error. Pooling those within-group errors gives an empirical minimum MAE for any deterministic function of those coordinates on this saved set. This is a descriptive finite-data bound, not a population impossibility theorem. Log-coordinate equality uses rounding to 12 decimals.

| Task | Saved scope | Coordinates | Cells / groups | Conflicting groups | Minimum empirical MAE (pp) | Largest observed recovery range (pp) |
|---|---|---|---:|---:|---:|---:|
| ring | main | product | 125 / 9 | 7 | 14.60 | 75.0 |
| ring | main | product_lr | 125 / 45 | 26 | 13.20 | 75.0 |
| ring | all_development | product | 150 / 11 | 8 | 15.17 | 100.0 |
| ring | all_development | product_lr | 150 / 56 | 28 | 13.33 | 100.0 |
| xor | main | product | 125 / 9 | 9 | 22.00 | 100.0 |
| xor | main | product_lr | 125 / 45 | 25 | 14.80 | 100.0 |
| xor | all_development | product | 150 / 11 | 10 | 21.17 | 100.0 |
| xor | all_development | product_lr | 150 / 56 | 28 | 14.00 | 100.0 |

![Saved counterexamples](figures/02_same_product_lr_counterexamples.png)

Both instance outcomes are retained in the counterexamples. Differences between paired means can reflect parameter effects on these particular training runs; they do not identify a population law from two datasets.

## All-data development selection and frozen next-step predictions

After assessing main-only fits, each response model is separately fitted to all 150 saved paired cells per task. The following development CV scores use these already-seen outcomes and are not another external validation set.

| Task | Product | Product + LR | Full 3D | Additive quadratic | Pairwise quadratic | Training mean | Zero |
|---|---:|---:|---:|---:|---:|---:|---:|
| ring | 18.43 | 18.43 | 16.17 | 17.54 | 16.89 | 30.67 | 70.67 |
| xor | 23.64 | 21.77 | 17.79 | 24.72 | 21.92 | 32.77 | 52.83 |
| macro | 21.04 | 20.10 | 16.98 | 21.13 | 19.41 | 31.72 | 61.75 |

![Frozen predictions](figures/03_frozen_predictions.png)

The 12 parameter settings were fixed before these new outcomes: C={0.02,0.08}, rho={1,4}, LR={0.0002,0.001,0.005}. IDs c0/c1, r0/r1 and l0/l1/l2 index those lists in order. predictions.json stores 168 forecasts: 12 settings x 2 tasks x 7 predictors, saved before new training. Old-instance and fresh-instance results must be assessed separately; no response model may be refitted using those outcomes.

## Evidence and limits

- Main nested assessment: 15 outer parameter-plane holdouts; 14 inner level holdouts on each 100-cell training set. Held-out counts weight inner MAE, so every cell contributes three times. Both original instances are aggregated before any split.
- Upper-C and larger-scale scores use only main-fitted models. Their outcomes never enter these fits; nevertheless all were already observed, so these comparisons remain retrospective.
- Main and all-data training-mean baselines are estimated within their applicable training folds; zero forecasts are fixed.
- Only two previously observed datasets per task underlie these 600 rows. Repeated hyperparameters and folds do not create new independent datasets. Per-instance deviations and worst errors are in summary.json.
- Kernel responses can return toward their training mean outside support. Quadratic responses can extrapolate sharply and are clipped to [0,1]. No predictive confidence intervals are claimed.
- Numeric parameters, every candidate score, selected OOF predictions, nested fits and source identities are saved. evidence.json is the separately supplied source audit; provenance.json and completion.json bind the new artifacts.
- No previous frozen report, result or source was modified, and this script launches no neural training.
