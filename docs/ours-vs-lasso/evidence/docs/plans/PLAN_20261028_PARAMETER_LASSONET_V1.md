# A1 parameter diagnostics and B1 matched LassoNet reference

Authorized on 2026-10-28 by the user's instruction: “ok - agreed. Let's implement and run”.
Execution amendment, 2026-10-28: after AutoDL could not allocate a suitable
instance, the user instructed **"let's run locally."** The active destination is
the local Windows/Python3.10 workstation with RTX3060Ti. Local verification and
the source/input freeze precede scientific training. This supersedes the earlier
AutoDL-only restriction; no AutoDL instance or scientific run was created.
The 264-job scientific budget is unchanged. There is no rental lease, cloud
spending or automatic operating-system shutdown for local execution. The local
controller prevents automatic system sleep while it owns the study and releases
that request on exit; it does not change the display or global power settings.
The earlier CNY20 rental ceiling and verified provider shutdown requirements
remain applicable only if the user separately returns to AutoDL. Local execution
does not authorize a new cloud rental, automatic retry or budget extension.
This protocol supersedes the October 19 draft **only for this first round**.
The optional A2 interaction study, B2 path intervention and any hybrid remain deferred.

## Questions and fixed budget

| Track | Question | Data | Executions |
|---|---|---|---:|
| A1 | Conditional effects of C, rho and learning rate around trial8 | Ring/XOR, p128, n1000, two fresh instances per task, six unshuffled folds | 7 parameter triples × 24 folds = 168 current-method trainings |
| B1 | Does the original LassoNet reference recover high-dimensional features on matched data? | Ring/XOR, p128/p512, n1000, two separate fresh instances per cell, six unshuffled folds | 48 current-method trainings + 48 complete LassoNet paths |

Total: **216 current-method trainings and 48 LassoNet path fits**. These are
264 method executions, not equal amounts of computation. All work runs serially.
No observed score expands the budget, changes an epoch, or chooses new parameters.

## A1 parameters and paired controls

The anchor is the actual trial8 selection in
`results/ablation/square_joint_tuning_20261002_v1/selection.json`:

| Parameter | Low | Anchor | High |
|---|---:|---:|---:|
| C | 0.001 | 0.003171730342473674 | 0.1 |
| rho | 0.1 | 0.18857002282120344 | 10 |
| learning rate | 0.0001 | 0.0020843627765860726 | 0.01 |

Change one parameter at a time, keeping the other two at the anchor. The shared
center gives seven unique triples. These levels are not equally spaced in log
space; plots must show their actual values. A1 addresses conditional effects,
not interactions, global optimality or general parameter irrelevance.

The current package remains unchanged: `x=2Xraw-1`, local `[x,x²]`, two 32-unit
ReLU hidden layers, signed effective gate `g=s*block_norm(W)`, BCE neural update
plus quadratic ADMM consensus, canonical signed RatioNorm prox, continuous
Adam/z/u, and no z-to-gate overwrite. Adam, batch64,120epochs, no warm-up, weight
decay, dropout, scheduler or early stopping. Input arrays, feature permutation,
initialization and batch-order seed are identical across all seven points in a
fold. Each A1 fit uses the complete outer-training fold; validation is empty.

## B1 original reference and matching

Use installed **LassoNet 0.0.20**, with its source copied into the frozen study.
The local benchmark profile is `Feature-Selection-Benchmark/src/core.py`:
hidden32–32, batch64, dropout0, dense/path maximum epochs30/30, patience10,
lambda_start3.2768, tol0.9999. Resolve and record its inherited defaults:
M10, path multiplier1.02, gamma/gamma_skip0, dense Adam lr0.001,
sparse-path SGD lr0.001 momentum0.9, and backtrackFalse. Preserve the package's
hierarchical L1 prox, dense initialization, warm-started increasing-lambda path
and dropped batch remainder. This is not the different 100-wide candidate in
`src/matched_benchmark/`. Sources: [paper](https://jmlr.org/papers/v22/20-848.html),
[official implementation](https://github.com/lasso-net/lassonet/blob/master/lassonet/interfaces.py).
Its binary classifier keeps the original two-class logits and cross-entropy;
the current method retains its one-logit BCE implementation.

Both methods receive the same outer arrays, column permutation, training rows,
validation rows and held-out test rows. Within each outer-training fold, use a
fixed stratified 80/20 training/validation split. The current method also trains
only on that 80%; validation is recorded but does not select its epoch. LassoNet
receives explicit validation arrays, avoiding a hidden second split. The test
fold never enters training or selection. B1 uses separate inputs from A1.

The current method uses its fixed square transform and trial8. LassoNet receives
raw U[0,1] features as in the reference. Thus this compares whole pipelines:
preprocessing, parameterization, objective, updates and selection rules differ.
It does not identify a skip-connection effect or establish equal-compute superiority.

LassoNet completes when all features have left the path. Bound each fit to at
most 1000 sparse points plus dense initialization. If this cap is reached while
features remain, retain the trace and stop the study as `budget_exhausted`;
do not count it as a complete reference or automatically extend it.

## Inputs, outputs and evaluation

`experiments/deep_regularization/study_data.py` faithfully copies the frozen
synthetic Ring/XOR formulas and records their source. Fresh deterministic seed
namespaces distinguish A1 and B1 and every task/size/instance. Its manifest
records data, permutation, inner-split and initialization seeds, array hashes,
sample IDs, fold membership and original feature IDs. Exact arrays are sealed
before any training. Known support is used only for read-only diagnostics.

Primary feature endpoint: **Recall@2**, final positive absolute effective gates
for the current method; official removal-lambda `feature_importances_` for
LassoNet. Descending score and original feature ID break ties. Record boundary
ties, feature ranks and selected IDs; do not reinterpret tied rankings as a
clear separation. Native prediction is a separate endpoint: fixed epoch120
for the current method; earliest minimum validation-loss path state for
LassoNet. Report held-out AUC, accuracy and loss separately from recovery.
There is no RF500 selected-feature refit in this scope.

Record per-epoch/path loss, effective scores or active support, true-feature
ranks, train/validation/test prediction diagnostics, optimizer-step counts,
runtime and initial/final model state. Diagnostic support or test metrics must
never change training, stopping, model selection or the schedule. Checkpoints
are compact: current initial/latest/final state and latest chain; LassoNet
dense/final/best-validation states and path trace, not one model copy per point.

Report six-fold means and paired differences **per independent instance**,
then the two-instance descriptive aggregate. Six overlapping folds do not
create six independent data instances. No significance or universal recovery
claim follows from two instances. Prediction without feature recovery and
ranking formed then lost remain distinct observations.

## Freeze, verification and failure rules

Output: `E:/Projects/NEW_Pruning_20251110/results/studies/parameter_lassonet_20261028_v1/`.
Run software verification and `prepare --execution-target local` on this
workstation, so Python, package versions, GPU identity and input paths describe
the actual execution runtime. Prior AutoDL bundles are retained preparation
artifacts, not an active deployment or evidence of remote verification. Only
scoped sources and LassoNet are copied into the local study snapshot; historical
result folders, linked integration payloads and local credentials are excluded.
One controller launches
one child worker at a time from its immutable `source_snapshot/`. The freeze
includes sources, LassoNet source, exact inputs, all 264 resolved job settings,
environment versions and software verification evidence. Each worker verifies
the freeze and writes its input identity, status, diagnostics and saved outputs.
The experiment manifest is updated before launch. Existing runs and finalizers
must be checked to prevent duplicate launches.

The current method uses CUDA0; LassoNet uses CPU. Local preflight showed that LassoNet's
original CUDA prox calls `cumsum`, which the installed Torch2.5.1 rejects under
strict deterministic algorithms. Choosing CPU preserves its original implementation
without weakening that setting. This device difference also prevents a matched-device
runtime claim. Both use deterministic algorithms, float32 and one Torch intra-op
CPU thread; the inter-op thread count is also recorded.
Current CUDA uses no TF32, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, and at least 2048MiB
free at worker startup. External GPU sharing is allowed. No fallback device,
tolerance change, retry, seed extension or interrupted-job restart occurs
automatically. A numeric/software/resource failure or incomplete LassoNet path
stops the controller and preserves the job's inputs and available numerical
state. Completed jobs remain evidence; unstarted jobs remain unstarted.

Before formal launch, run current-package regression tests and focused tests
for generator identities/splits, budget, original-ID readouts, validation
selection, failure handling and tiny CPU/CUDA software fixtures. Software
fixtures stay outside `results/`; their performance is not scientific evidence.
The controller writes a provisional review table after each completed job and
a hashed completion record only after all264 succeed and identities reverify.

Existing TPE/ranking evidence remains useful context; no historical training is
repeated or retroactively converted into these fresh A1/B1 observations. This
scope does not promote a recipe, modify a paper, claim novelty, or publish externally.
