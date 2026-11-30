# Does adding learning rate improve the Top-K estimate?

Date: 2026-11-01. **Retrospective analysis of existing results; no new neural training.**

We compare a response curve of `log10(C*rho)/sqrt(2)` with a response surface that adds `log10(learning rate)`. Both use the same centered Gaussian kernel ridge estimator, clipping to [0,1], nine smoothing candidates and paired target definition. Only the 500 original main-grid rows enter fitting and smoothing selection.

## Matched error comparison

MAE is in percentage points of mean Recall@2. Delta = product-plus-learning-rate minus product-only error; **negative means adding learning rate helps**. Tasks are equally weighted in macro rows. The three cohorts are kept separate.

| Assessment | Task | Product only | + learning rate | Delta | Training mean | Always zero |
|---|---|---:|---:|---:|---:|---:|
| Main grid: nested smoothing CV | ring | 18.18 | 19.24 | +1.06 | 25.10 | 78.80 |
| Main grid: nested smoothing CV | xor | 25.42 | 26.14 | +0.72 | 31.58 | 61.00 |
| Main grid: nested smoothing CV | macro | 21.80 | 22.69 | +0.89 | 28.34 | 69.90 |
| Upper-C: retrospective | ring | 30.20 | 30.68 | +0.47 | 43.78 | 44.44 |
| Upper-C: retrospective | xor | 26.66 | 26.65 | -0.01 | 41.56 | 19.44 |
| Upper-C: retrospective | macro | 28.43 | 28.67 | +0.23 | 42.67 | 31.94 |
| Larger scales: retrospective | ring | 19.51 | 31.54 | +12.03 | 56.93 | 21.88 |
| Larger scales: retrospective | xor | 11.20 | 31.50 | +20.30 | 53.19 | 7.81 |
| Larger scales: retrospective | macro | 15.36 | 31.52 | +16.16 | 55.06 | 14.84 |

![Matched prediction errors](figures/01_error_comparison.png)

## What the comparison shows

- **Main grid: nested smoothing CV:** adding learning rate increases task-macro MAE by 0.89 points, from 21.80 to 22.69.
- **Upper-C: retrospective:** adding learning rate increases task-macro MAE by 0.23 points, from 28.43 to 28.67.
- **Larger scales: retrospective:** adding learning rate increases task-macro MAE by 16.16 points, from 15.36 to 31.52.

These comparisons establish estimation behavior for this kernel and smoothing search on the saved datasets. An observed learning-rate effect need not translate into lower error everywhere, particularly outside the fitting range.

## Pairing, error tails and zero-recovery cases

Counts are descriptive and overlapping; they are not independent trials. Main-grid cases include each of 125 configurations three times (one outer holdout per axis). Per-instance deviations from the predicted pair mean remain in summary.json.

| Assessment | Task | Scored cases / unique settings | Better / worse / tied with LR | Product worst error | +LR worst error | Zero-target cases |
|---|---|---:|---:|---:|---:|---:|
| Main grid: nested smoothing CV | ring | 375 / 125 | 137 / 223 / 15 | 70.29 | 64.97 | 0 |
| Main grid: nested smoothing CV | xor | 375 / 125 | 193 / 182 / 0 | 80.61 | 99.37 | 57 |
| Upper-C: retrospective | ring | 9 / 9 | 4 / 5 / 0 | 62.12 | 60.76 | 2 |
| Upper-C: retrospective | xor | 9 / 9 | 5 / 4 / 0 | 53.49 | 59.79 | 5 |
| Larger scales: retrospective | ring | 16 / 16 | 1 / 15 / 0 | 43.84 | 62.45 | 6 |
| Larger scales: retrospective | xor | 16 / 16 | 4 / 12 / 0 | 38.20 | 54.66 | 12 |

## Learning-rate dependence at fixed C and rho

![Learning-rate path comparison](figures/02_learning_rate_paths.png)

The mean target always uses the same two instances. Individual outcomes are shown because averaging can hide disagreement. See records.json for every parameter triple, both outcomes, source job identities, all predictions and paired errors.

## Fitting and verification

- Main-grid assessment uses 15 outer parameter-plane holdouts. Each outer fit selects smoothing using only its 100 training cells, through 14 inner plane holdouts. Their errors are pooled over 300 predictions so every inner cell receives equal weight. Outer outcomes never choose smoothing. Each model has the same nine candidates.
- Final response models are fitted to all 125 main-grid means per task after the original 15-fold development search. Upper-C (9 pairs/task) and larger-scale (16 pairs/task) outcomes are excluded from fitting and smoothing selection.
- The product representation was selected in earlier work using these same main-grid outcomes. Nested smoothing CV cannot undo that historical adaptation; every comparison here remains retrospective.
- Training-mean baselines are estimated inside the applicable training fold; zero forecasts are fixed. No diagnostics other than Top-K recovery select models or evaluate success.
- Original frozen product reproduction: maximum absolute difference 0, tolerance 1e-10; all 32 original larger-scale predictions checked.

| Task | Model | Full-grid selected bandwidth | Ridge | Development CV MAE (not primary assessment) |
|---|---|---:|---:|---:|
| ring | product | 2.0 | 0.1 | 18.08 |
| ring | product_lr | 2.0 | 1.0 | 19.17 |
| xor | product | 2.0 | 0.01 | 25.10 |
| xor | product_lr | 1.0 | 1.0 | 25.10 |

## Limits

- All outcomes were already inspected; this is not a new prospective validation
- Only two observed datasets per task; no population confidence intervals
- Same kernel and tuning budget; conclusion is conditional on this estimator and finite smoothing grid
- Adding learning rate changes kernel distances; dimensionality and smoothing interact
- Original product coordinate was chosen using the full previous grid; outer CV retunes smoothing only and does not undo that historical feature-choice adaptation
- Do not combine overlapping cohorts into a single overall error or promote a scientific default
- Neither representation retains the C/rho coordinate, so this comparison cannot establish that the product and learning rate fully determine recovery.
- A Gaussian smoother can revert toward its training-target mean outside projected support. The added coordinate can therefore change extrapolation behavior.
- Original study outputs and plots were read only. This analysis does not reopen, extend or retry any scientific study.

Evidence hashes, source snapshots and output hashes are in provenance.json. models.json retains all fitted parameters, tuning scores, nested folds and predictions.
