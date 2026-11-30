# Round two: full parameter grid and direct LassoNet skip attribution

Authorized on **2026-10-29**: the user requested another grid search with enough
coverage to find patterns, while considering time cost, and requested skip
connection first before other LassoNet modifications. The user selected a local
wall-clock target of **about 1–2 hours**. This scope supersedes the earlier
preparation-only boundary for these two experiments only.

## Questions and fixed scientific budget

| Track | Question | Independent inputs | Runs |
|---|---|---|---:|
| Grid | How do C, rho and learning rate interact in the current square-input method? | Ring/XOR, p128, n1000, two fresh datasets per task, one fixed stratified 80/20 split per dataset | 27 triples × 4 datasets = 108 current trainings |
| Skip | Does the additive skip prediction help original LassoNet under its hierarchy? | XOR, p128/p512, n1000, two separate fresh datasets per dimension; fixed outer 80/20 and inner 10% validation | 2 arms × 4 datasets = 8 LassoNet paths |

Total **116 executions**, all serial. Internal order is frozen as alternating
blocks of one complete skip pair followed by one complete 27-point grid. There
is no adaptively chosen extra run, retuning, seed extension, automatic retry,
interrupted-job resume, cloud rental, or computer shutdown.

This round spends its budget on parameter coverage and independent datasets
instead of six overlapping folds. Each condition has only two independent
datasets and one split each. Its interpretation is an exploratory pattern map,
not a definitive optimum, significance claim, or independent confirmation of a
recipe chosen from these same outcomes.

## Full parameter grid

- C: **0.001, 0.01, 0.1**.
- rho: **0.1, 1, 10**.
- Adam learning rate: **0.0001, 0.001, 0.01**.

Execute every Cartesian combination: 27, not a subset or an interpolated surface.
These logarithmic levels span known successful and failed A1 regimes and allow
interactions to be observed. The upper C range above 0.1 is excluded because
earlier observations were already weak there; this is an explicit bounded
search region, not a universal parameter claim.

The current package and worker remain unchanged: affine raw transform 2X−1,
local [x,x²], 32–32 ReLU, BCE plus ADMM consensus, canonical signed RatioNorm prox,
effective gate g=s*block_norm(W), continuous Adam/z/u, no gate overwrite.
Use batch 64 and 120 epochs; no warm-up, dropout, weight decay, scheduler,
early stopping or support-driven epoch/model selection. All 27 settings within
one dataset share identical splits, column permutation, model initialization
and minibatch seeds. Validation arrays are empty. Score the fixed epoch 120
endpoint, with all input identities and diagnostics saved.

## Skip attribution before transfer

Use original LassoNet 0.0.20 with 32–32 hidden layers, batch 64, dropout 0,
maximum dense/path epochs 30/30, patience 10, lambda_start 3.2768,
path_multiplier 1.02, M 10, tol .9999, gamma/gamma_skip 0 and backtrack False.
Dense Adam lr .001 and sparse SGD lr .001 / momentum .9 are unchanged.
Both arms run on CPU with strict deterministic algorithms.

Software preflight exposed a NaN in the original skip-off proximal path on a
temporary four-feature random fixture. The retained evidence is under
`.runtime/grid_skip_software_check/`, separate from scientific results.
Both scientific arms therefore use **official LassoNet 0.0.20 plus the same
local zero-norm numerical boundary adapter**. Installed/vendor sources remain
unaltered. Ordinary columns execute the original routine unchanged.

For a zero or underflowed float32 selector norm, evaluate the same proximal
radius as `r_s = relu(norm(v) - a_s) / (1 + s*M^2)` in float64, avoiding
division by zero and `infinity * zero`. Preserve the original interval rule.
For nonzero v, use its stable normalized direction; at exactly zero v, a positive
radius has an arbitrary minimizing direction, fixed here to the first coordinate.
No denominator epsilon or tolerance change is introduced. Record activation
counts and first-hit details separately for exact zeros and norm underflow in
each arm. Nonfinite inputs remain failures. Verify ordinary-update equivalence,
boundary optimality/feasibility and both complete temporary-fixture paths before
freezing. This numerical adapter is disclosed, not called an unmodified baseline.

Fit feature means and standard deviations on the inner training rows only;
apply `(X−mean)/(std+1e−8)` to all splits. This follows the successful R63
standardized-input recipe. Raw arrays and scaler identities remain saved.
The validation split is supplied explicitly, so the estimator makes no hidden
additional split. Both arms share input arrays and initial parameter tensors.

The only intervention is the additive prediction contribution:

`logits = nonlinear_network(X) + a * skip_layer(X)`, with **a=1 or a=0**.

The skip weights remain parameters in both arms. They still control the
hierarchical proximal operation, feature eligibility and official first-removal
importance. Removing those selector weights would change the constraint and
would not isolate the direct prediction path. Initial tensors are paired;
initial predictions necessarily differ. The off arm is a deliberate ablation,
not an assertion that it is unchanged LassoNet.

This tests the direct skip contribution **with hierarchy retained**. It does
not yet test transferring skip to the current method or establish the hierarchy's
own contribution. A free skip added to the current model could bypass its
feature gate; that transfer needs a separate coherent model/readout identity.
No RatioNorm replacement of LassoNet's penalty or hybrid derivation is included.

Retain the original full increasing-lambda path and optimizer-state continuity.
Bound each path to 1000 sparse points plus dense initialization. All features must
leave the path for completed removal-lambda scores. Exhaustion is a retained
failure, not zero recovery or permission to extend. Native prediction uses the
earliest minimum validation-loss state; no test or support truth controls it.

## Measurements and analysis

For every job record training/validation/test prediction, feature scores,
true-feature ranks as passive diagnostics, boundary ties, steps/epochs,
runtime, initial/final state and input/source/config identities. Current recovery
uses final |g|; LassoNet recovery uses official first-removal-lambda scores.
Original feature ID breaks ties, with lower/upper recovery bounds also reported.
No selected-feature RF refits are run.

Show full 3×3 heatmaps for every learning-rate slice, separately for Ring/XOR
recovery and native test AUC. Report both independent instances and their equal
mean; partial cells stay provisional. For skip, report on/off paired differences
for each independent dataset, then the two-instance descriptive mean at each
dimension. Compare native update counts and path lengths; original path stopping
can produce different computation across arms, which remains a limitation.

## Runtime, freeze and failure contract

Existing A1 worker times averaged 32.7 s, plus roughly 6.75 s per-job orchestration.
The 108-job grid is estimated at 65–75 minutes. Eight CPU LassoNet paths add
roughly 10–30 minutes, with data-dependent path lengths. Target total: about
80–110 minutes, subject to local sharing and the standardized path length.

Before each job, check elapsed controller time against 7200 seconds, reserving
60 seconds for a current job or 180 seconds for a path. Stop before starting a job
when this target would be crossed. An active bounded job is allowed to finish
to preserve its evidence; therefore two hours is a scheduling target rather
than a hard mid-update kill. No unstarted work is automatically resumed.

Use the verified local Python 3.10 environment and RTX 3060 Ti for current jobs.
Keep the pinned Torch 2.5.1+cu121 user-site policy, deterministic float32, one
Torch intra-op thread, no TF32, and CUBLAS_WORKSPACE_CONFIG=:4096:8. Require
at least 2048 MiB free GPU memory at current-worker startup. Local keep-awake
is scoped to the controller and does not keep the display on.

Result root: `results/studies/grid_skip_20261029_v1/`.
Before launch, verify existing study/controller status to avoid duplicates;
run package and focused software tests with zero skips; freeze new sources,
official LassoNet files, this protocol, inputs, all 116 job settings and runtime.
Workers and controller execute only the source snapshot. Accept a job only
after successful status/input/config and saved-artifact checks. Completion
requires 116 accepted identities and final frozen-source/output verification.

The first numeric, software, resource or incomplete-path failure stops the
whole queue. Preserve completed jobs, active failure state and all unstarted
identities. Tests use temporary random inputs outside results. Historical
sources/results, A1/B1 frozen evidence and integration keepers remain untouched.
