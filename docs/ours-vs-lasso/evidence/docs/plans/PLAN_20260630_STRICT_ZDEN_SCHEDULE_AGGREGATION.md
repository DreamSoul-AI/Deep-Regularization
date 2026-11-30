# Strict z-den Scheduling and Aggregation Plan

Date: 2026-06-30

Status: superseded on 2026-07-13 by
`PLAN_20260713_STRICT_TWO_COPY_RATIO_GLOBAL_CMAX.md`. This document retains the
older score-weighted, one-dual `z_den` direction for provenance only; do not use
it as the active implementation or experiment plan.

Purpose: make the strict `formula_z_den_weighted` variant competitive with
legacy run5 while keeping the theoretical story defensible.

## Fixed Method Axis

- z-step: `ratio_norm_update=formula_z_den_weighted`.
- Penalty weights: `lambda_j = C / score_j`, where `score_j` is the detached
  first-layer column norm for expanded term `j`.
- Score policy: freeze `score_j` after warmup for strict diagnostics. This gives
  a fixed weighted objective during each ADMM phase. Refreshing `score_j` every
  epoch should be treated as an adaptive reweighting heuristic, not fixed-objective
  ADMM.
- Denominator-copy update: fixed-denominator weighted soft-thresholding,
  followed by the radial denominator-copy cubic using
  `alpha = sum_j lambda_j |z_j|`.

This is the strict block update we can derive. The neural g-step remains an
inexact Adam update, so claims should say "ADMM-style" rather than exact ADMM
convergence for the full neural problem.

## Primary Metric

The primary metric is best-k support recovery in original feature space.
AUC is a sanity check that the predictor did not collapse, not the model
selection target.

## Primary Aggregation

Use `parent_weight_sum_eff` as the predeclared primary aggregation for expanded
gate runs:

```text
term_score_t = |g_t| * ||W1[:, t]||_2
parent_score_j = sum_{t containing j} (alpha_{t,j} / degree(t)) term_score_t
```

Rationale:

- The ADMM penalty weighting already uses the same first-layer column norm
  through `score_j`, so the readout is aligned with the trained sparse variable
  and learned predictor scale.
- Degree sharing prevents interaction terms from counting fully for every
  parent in a polynomial term.
- `degree_share_eff` is currently the same implementation and should be treated
  as a compatibility alias.
- `max_eff` is a useful secondary OR-style readout, but it is more sensitive to
  a single spurious high-scoring interaction term.
- `max_g` ignores first-layer column scale, so it is less aligned with the
  score-weighted penalty.

## Scheduling Families

### A. Single Fixed-C Objective

Run a one-phase schedule with a single C value and fixed rho. This is the
cleanest theoretical setting because the objective is fixed:

```text
min f(theta, g) + C * sum_j |z_j| / (score_j * ||z_den||_2)
```

The practical g-step is still inexact, but at least C and rho do not define a
moving target.

### B. Support-Path Continuation

A multiphase schedule is acceptable only as a continuation heuristic. It should
be selected to create a stable support path, not purely to maximize final
best-k. Desired path:

```text
dense -> intermediate hundreds -> tens -> small-but-nonzero final support
```

The latest strict weighted `Cscale=10` schedule fails this path criterion:
early phases stay almost fully dense and the final phase cliffs.

### C. Matched C/rho Threshold Checks

Since the z-step threshold contains roughly `C / rho`, compare matched pairs:

```text
Cscale=5,  rho=100
Cscale=10, rho=200
Cscale=20, rho=400
```

If these behave differently, rho is affecting the inexact g-step dynamics, not
only the z-threshold.

## Next Diagnostic Runs

Start with fold-1 diagnostics before any full 6-fold run.

1. Single-phase fixed-C grid on all four datasets, fold 1:
   - `C in {5, 10, 20, 40}`
   - `rho=200`
   - `epochs_per_phase=250`
   - `primary_aggregation=parent_weight_sum_eff`
   - `score_update_mode=freeze_after_warmup`

2. Matched C/rho check on Ring fold 1:
   - `(Cscale, rho) in {(5,100), (10,200), (20,400)}`
   - multiphase schedule shape `[0.1,0.2,0.5,1,2] * Cscale`
   - `primary_aggregation=parent_weight_sum_eff`
   - `score_update_mode=freeze_after_warmup`

Promote to full 6-fold only if fold-1 diagnostics satisfy:

- primary best-k is at least comparable to old run5 on the same fold,
- final z support is nonzero and not dense,
- phase z-support path is not a last-phase cliff.
