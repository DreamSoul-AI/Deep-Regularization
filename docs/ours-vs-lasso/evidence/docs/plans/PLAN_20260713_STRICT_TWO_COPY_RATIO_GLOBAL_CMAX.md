# Strict Two-Copy RatioNorm and Global Cmax Plan

Date: 2026-07-13
Status: completed diagnostic / superseded for execution on 2026-08-07

This file is retained for theory and experiment provenance. The 2026-07-23
diagnostic consolidation closed the scalar-`Cmax` search and kept strict
two-copy outside the active GRN-FS branch. The current execution plan is
`PLAN_20260807_POST_MEETING_SINGLE_DUAL_SCORE.md`; unchecked historical items
below do not authorize new runs.

This plan supersedes
`PLAN_20260630_STRICT_ZDEN_SCHEDULE_AGGREGATION.md`. The older plan keeps a
score-weighted penalty and a denominator copy without its own dual variable;
both choices are now out of scope.

## Fixed Decisions

- Keep a general regularization map `s(g)` in the theory.
- Use `s(g) = g` in the first controlled experiments.
- Define the regularizer only as

  \[
  R(s(g))=\frac{\|s(g)\|_1}{\|s(g)\|_2}.
  \]

- Use one regularization-strength hyperparameter, `C`:

  \[
  \min_{\theta,g}\mathcal L(\theta,g)+C R(s(g)).
  \]

- Remove the current external penalty score and every
  `lambda_j = C / score_j` rule from this method branch.
- Do not multiply `C` by a learned score, a dimension coefficient, a
  data-dependent lambda calibration, or a support controller.
- Use a strict two-copy splitting with `z`, `y`, and two scaled dual variables
  `u`, `w`.
- Update `C` once per ADMM epoch, because the auxiliary and dual updates remain
  epoch-level.
- Use a global increasing schedule over all ADMM epochs. Do not reset the
  schedule at phase boundaries.
- Fix `C_min = 0.01`. Sweep `C_max` across independent runs.

`rho` remains an ADMM algorithm parameter rather than a second regularization
coefficient. Use one shared, fixed `rho` for both constraints in the first
controlled experiment.

## Theory TODO

The derivation should keep the current `docs/new_formula.md` style: short
explanations, one algebraic step at a time, and a final code-correspondence
section. Do not compress the derivation into a proposition without showing the
intermediate subproblems.

- [x] Start from the unsplit objective

  \[
  \min_{\theta,g}\mathcal L(\theta,g)
  +C\frac{\|s(g)\|_1}{\|s(g)\|_2}.
  \]

- [x] Explain that `s(g)` belongs to the regularization path. The predictor and
  data loss continue to use `g`; the ADMM constraints contain `s(g)` only to
  implement the same regularizer.
- [x] Introduce two auxiliary copies:

  \[
  z=s(g),\qquad y=s(g),
  \]

  so the numerator and denominator can be updated separately.
- [x] Write the equivalent constrained objective

  \[
  \min_{\theta,g,z,y}
  \mathcal L(\theta,g)+C\frac{\|z\|_1}{\|y\|_2},
  \quad s(g)=z,\quad s(g)=y.
  \]

- [x] Introduce `u` for `s(g)=z` and `w` for `s(g)=y`. Explain in plain
  language that they are scaled dual variables that accumulate consensus
  errors; they are not slack variables or model parameters.
- [x] Write the scaled augmented Lagrangian with two quadratic terms. Use one
  shared `rho` initially and mention that constants independent of the primal
  variables may be omitted.
- [x] Derive the `(theta, g)` subproblem. State clearly that the neural problem
  has no closed form and is solved by the existing first-order optimizer on the
  data loss plus both consensus penalties.
- [x] Derive the `z` subproblem with `y` fixed:

  \[
  z^{k+1}=S\!\left(
  s(g^{k+1})+u^k,
  \frac{C}{\rho\|y^k\|_2}
  \right).
  \]

- [x] Derive the `y` subproblem with `z^{k+1}` fixed. Define

  \[
  q_y=s(g^{k+1})+w^k,\qquad y^{k+1}=\gamma q_y,
  \]

  and show step by step that the positive radial factor satisfies

  \[
  \gamma^3-\gamma^2
  -\frac{C\|z^{k+1}\|_1}{\rho\|q_y\|_2^3}=0.
  \]

- [x] State the numerical convention for zero or near-zero denominator norms.
  Keep the mathematical definition and the implementation epsilon separate.
- [x] Derive both scaled-dual updates:

  \[
  u^{k+1}=u^k+s(g^{k+1})-z^{k+1},
  \]

  \[
  w^{k+1}=w^k+s(g^{k+1})-y^{k+1}.
  \]

- [x] End with one unambiguous boxed update sequence:
  `(theta,g) -> z -> y -> u,w`.
- [x] Add a notation table for `g`, `s(g)`, `z`, `y`, `u`, `w`, `C`, and
  `rho`. Do not reuse `lambda` for either the regularization coefficient or the
  cubic radial factor.
- [x] Add a theory-to-code table using the final implementation names.
- [x] Audit current theory-facing docs and remove claims that the strict method
  uses `C / score`, a frozen score, or a one-dual `z_den` update.
- [x] Keep the convergence statement scoped: the `z` and `y` block minimizers
  are derived exactly for their fixed-block subproblems, while the neural
  `(theta,g)` step is an inexact optimizer step. Do not claim a full nonconvex
  ADMM convergence theorem without a separate proof.

### Theory completion gate

The theory task is complete only when the objective, augmented Lagrangian,
four update stages, final summary equations, and code mapping all use the same
symbols and the same centers (`g+u` for `z`, `g+w` for `y`).

## Implementation TODO

- [x] Add one explicit strict method mode,
  `ratio_norm_update="strict_two_copy"`. Do not silently change legacy modes
  that existing result files depend on.
- [x] Store four independent epoch-level states: `zk`, `yk`, `uk`, and `wk`.
- [x] Initialize a new phase with `zk = yk = s(g)` and `uk = wk = 0`, while
  keeping the global C-schedule index continuous across phases.
- [x] Make the g-step contain both detached consensus penalties:
  `s(g)-zk+uk` and `s(g)-yk+wk`.
- [x] Implement the scalar-C z update with no `/ score` weighting.
- [x] Implement the y radial/cubic update around `s(g)+wk`, not `s(g)+uk`.
- [x] Update both dual variables once per ADMM epoch.
- [x] If rho adaptation is later enabled, compute diagnostics for both
  constraints and rescale both `uk` and `wk`. Keep adaptive rho off in the
  first Cmax sweep.
- [x] Treat `z` as the sparse numerator copy for z-support logging and
  phase-boundary `mask_by_z`. Never use `y` as the pruning support.
- [x] Save `yk` and `wk` in checkpoints and result payloads alongside `zk` and
  `uk`.
- [x] Remove the old penalty score from this mode's threshold, logs, result
  label, and feature readout. Raw first-layer norms may remain clearly named
  diagnostics but must not affect training.

## Verification TODO

- [x] Unit-test the z soft-threshold update against its fixed-y scalar
  subproblem.
- [x] Unit-test the y radial update and verify the cubic residual and
  zero-center exact-radius edge case.
- [ ] Test that `u` and `w` respond only to their own consensus residuals.
- [x] Test that the strict two-copy training path replaces the legacy score by
  a constant-one diagnostic and saves all four independent states.
- [x] Test schedule endpoints and monotonicity.
- [ ] Test schedule continuity explicitly across phase boundaries.
- [ ] Test save/resume equivalence for all four ADMM states and the global
  schedule index.
- [ ] Add finite-value checks for zero support, small `||y||_2`, small
  `||g+w||_2`, and cubic-solver edge cases.
- [ ] Run a short deterministic smoke test and confirm that repeated runs with
  the same seed give the same C history, best-k, and z support.

## Experiment TODO

### Controlled setting

Hold all non-schedule axes fixed:

- synthetic tasks: XOR, Ring, Ring+XOR, and Ring+XOR+Sum;
- the current declared sample size, folds, and seeds;
- full degree-2 feature map for the primary sweep;
- current gated predictor, with `s(g)=g`;
- one uninterrupted ADMM run with 250 epochs, no phase boundary and no
  warmup; epoch 0 already uses `C_min=0.01`;
- no pruning or reweighting in the first Cmax sweep; final support is read from
  the numerator copy `z`, and any later phase-boundary mask must also use `z`;
- fixed baseline rho, no adaptive C, no adaptive rho, and no external score;
- identical total epoch and batch budgets across all runs.

The changed axes are only schedule family and `C_max`.

### Global epoch schedules

Let `t=0,...,T-1` index the single continuous ADMM run, with `T=250`. There is
no warmup and no phase reset. Set

\[
r_t=\frac{t}{T-1},\qquad C_{\min}=0.01.
\]

Linear increase:

\[
C_t=C_{\min}+(C_{\max}-C_{\min})r_t.
\]

Cosine increase:

\[
C_t=C_{\min}
+\frac{C_{\max}-C_{\min}}{2}
\left(1-\cos(\pi r_t)\right).
\]

- [x] Implement both schedules with a single global ADMM-epoch counter.
- [x] Log the complete `C_t` history, but do not use best-k, ground truth, or
  test performance to change the schedule.

### Cmax grid and run order

The original provisional grid was

```text
C_max in {5, 10, 15, 20}
schedule in {linear, cosine}
C_min = 0.01
```

The first fold-1 endpoint probe used a five-phase lifecycle with repeated
warmup and ADMM-state resets. It retained `8368-8384` of `8384` expanded terms,
but it is now superseded because the requested lifecycle has no phases. Do not
use that result to freeze or extend the Cmax range. First rerun the same
`C_max in {5,20}` endpoints in one continuous 250-epoch ADMM trajectory.

- [x] Preserve the completed five-phase endpoints as a superseded lifecycle
  diagnostic rather than deleting or relabeling their payloads.
- [x] Run the no-phase fold-1 probes at `C_max in {5,20}` on XOR and Ring for
  both linear and cosine schedules.
- [x] Decide whether the no-phase range brackets a nontrivial support using z
  support only: it does not. All eight dataset/configuration points retain
  `8384/8384` terms even with the wider `|z|>1e-2` diagnostic.
- [x] Extend only the upper endpoint to `C_max=50` for linear/cosine XOR/Ring
  fold 1. Do not add interior points or use best-k to move the grid.
- [x] Record the outcome: all four Cmax-50 points remain `8384/8384` at
  `|z|>1e-12`, `1e-4`, and `1e-2`; the exact final threshold is about
  `2.7303e-3` because `rho=200` and `||y||2` is about `91.56`.
- [ ] Keep the formal grid unfrozen. Choose the next upper endpoint from the
  strict threshold scale, not from best-k and not by filling arbitrary
  interior values inside a range that is entirely dense.
- [x] Probe the scale-informed `C_max=200` upper endpoint. It remains fully
  dense for both schedules and both fold-1 datasets: `8384/8384` even at
  `|z|>1e-2`, with mean `|z|=0.99985-0.99990` and best-k zero.
- [x] Before increasing C again, diagnose the symmetry of the all-one gate
  initialization under strict RatioNorm. The equal-positive gate vector is a
  stationary point of `||g||1/||g||2`, and the current no-warmup, `rho=200`
  trajectory has not broken that symmetry.
- [x] Test whether controlled symmetry breaking fixes the trajectory. Using
  mean-one positive log-normal gate initialization with
  `epsilon in {0,0.01,0.05}` and otherwise matching the linear Cmax-200
  protocol leaves every XOR/Ring fold-1 point at z support `8384/8384` and
  best-k `0`. The perturbed runs instead preserve the random initial ranking:
  term-gate Spearman is `0.963-0.999` and primary-score Spearman is
  `0.943-0.996`. Do not treat random gate initialization as a fix.
- [x] Separate rho calibration from a strict-two-copy-specific failure. With
  `epsilon=0.05` and the same linear `C:0.01->200` path, lowering rho from
  `200` to `20` to `2` changes XOR/Ring z support from `8384/8384` to
  `476/495` to `28/27`, but every best-k remains zero. The final `g-z`
  residual simultaneously worsens from about `0.004` to `0.27` and then
  `0.73-0.96`; sparsity alone is not convergence or recovery.
- [x] Add a matched direct-objective control that optimizes
  `L + C_t*||g||1/||g||2` without ADMM copies or duals. It also gives best-k
  zero on XOR/Ring fold 1, AUC `0.537/0.512`, and more than 8250 gates below
  `1e-2`. Current evidence therefore does not support blaming strict
  two-copy splitting alone. Keep the claim limited to this fold and C path.
- [x] Add a pending manifest row before the first probe and distinct manifest
  rows/result files for the formal runs.
- [ ] After the range is frozen, run the complete schedule-by-Cmax grid with
  matched folds and seeds.

### Metrics and figure

For every independent `(schedule, C_max)` run, record at least:

- final best-k from the declared `degree_share_g` original-space readout;
- final term-level z support
  `#{j : |z_j| > 1e-12}`;
- final parent z support as a secondary diagnostic;
- final AUC as a predictor-collapse sanity check;
- zero-support, all-zero-gate, and tied-readout flags;
- mean and standard deviation across the matched folds/seeds.

Do not convert an all-zero or fully tied readout into an apparently successful
best-k through deterministic index ordering. Mark that run as a collapsed/tied
diagnostic.

- [ ] Produce one multi-run summary figure, not an epoch trajectory figure.
- [ ] Use columns for the four synthetic datasets and two rows:
  top row `best-k vs C_max`, bottom row `final z support vs C_max`.
- [ ] Plot linear and cosine as separate, consistently styled lines in every
  panel, with matched-fold uncertainty.
- [ ] Keep best-k on `[0,1]`; use a support axis that displays zero and wide
  support ranges without hiding collapse.
- [ ] Store the plotted aggregate data in JSON/CSV so every point is traceable
  to its run payload.

### Experiment completion gate

The experiment task is complete only when all plotted points have exact
manifest provenance, the only changed axes are schedule family and `C_max`,
the strict method contains no score weighting, and the figure reports all
Cmax runs together with tie/collapse cases disclosed.
