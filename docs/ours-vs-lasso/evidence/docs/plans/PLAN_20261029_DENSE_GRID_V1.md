# Dense C/rho/learning-rate mapping

Authorized **October 29, 2026**: the user requested a denser search to reveal
parameter patterns, chose **about 4–5 hours for a full denser grid**, and asked
to continue. This is a new, separately frozen study. The completed A1/B1 and
grid/skip studies remain closed. No LassoNet rerun or architectural change is
included in this scope.

## Questions and coverage

Map the transitions and interactions in the current square-input method,
including whether the successful high-C region continues above the previous
search ceiling. A denser grid can reveal irregularity or dataset disagreement;
it does not guarantee a smooth or universal pattern.

The main grid is the full Cartesian product of five levels per parameter:

| Parameter | Tested values (rounded for display) |
|---|---|
| C | 0.001, 0.00316228, 0.01, 0.0316228, 0.1 |
| rho | 0.1, 0.316228, 1, 3.16228, 10 |
| Learning rate | 0.0001, 0.000316228, 0.001, 0.00316228, 0.01 |

Intermediate values are geometric midpoints of the old levels. Exact binary
floating-point values are saved in `study.json`; rounded labels never define
the worker configuration. Adjacent tested values differ by about sqrt(10),
rather than a factor of ten.

The main grid has **125 triples × two tasks × two instances = 500 evaluations**.
Reuse all **108** matching verified fits from `grid_skip_20261029_v1`; perform
the remaining **392** fits once. No old endpoint is retrained.

Then perform nine predeclared upper-C combinations: C = sqrt(0.1),
rho in {0.1, sqrt(0.1), 1}, and learning rate in {0.001, sqrt(0.001×0.01), 0.01}.
This adds **36 new fits**, examining the prior successful region above C=0.1.
It is a separate limited extension, not a fully evaluated sixth C plane.

Fixed total: **428 new trainings + 108 reused evaluations = 536 evaluations**.
The 392 main additions run before the 36 upper-C checks. Within each triple,
run Ring instance 1, Ring instance 2, XOR instance 1, XOR instance 2. No adaptive
sampling, extra seeds, tolerance changes, automatic retries or extensions.

## Paired inputs and unchanged training

Use the same four Ring/XOR p128, n1000 datasets from the completed parent, with
the same 800/200 train/test rows, feature permutations and initialization seeds.
Validation arrays remain empty. Copy the four raw input archives byte-for-byte
into the new result root. Retain exact original input hashes and identifiers.
All new fits are paired with the old endpoints within each dataset.

These datasets and held-out outcomes have already been inspected and informed
this design. The new surface is **exploratory refinement on previously observed
data**, not fresh confirmation or an unbiased estimate of a selected recipe.
There remain only two independent datasets per task and one split per dataset.
More hyperparameter points do not increase the number of independent datasets.

Keep the numerical worker and all current-package source files byte-identical
to the parent's frozen sources. Affine 2X−1, local [x,x²], 32–32 ReLU,
effective gate g=s*block_norm(W), BCE/ADMM, signed RatioNorm prox, continuous
Adam/z/u and no gate overwrite remain unchanged. Use 120 epochs, batch 64,
no dropout, weight decay, scheduler, warm-up, support-selected checkpoint or
early stopping. C/rho/lr are the only numerical differences between grid points.
Check saved pre/post-initialization hashes against the reused dataset partner
before accepting each new fit. Test labels and support remain passive diagnostics.

## Provenance and reuse

Parent root: `results/studies/grid_skip_20261029_v1/`.
Expected parent freeze SHA256:
`414fa4a6745daeca1442c42c5856ace2e09a0e7a1b54f5bff957e76cd475e2b4`.

Before preparation, verify the parent freeze, every frozen file, all completion
payload hashes, summaries, figures and accepted job identities. Verify current
worker/package bytes and the runtime match the parent. Preserve the parent
without edits. Copy original scalar results, audit/config/initialization records
and acceptance/completion evidence for the 108 reused fits into `reused_jobs/`.
Each copy has a reuse record linking it to its original job and parent freeze.
Reuse is never marked as newly completed training. The original checkpoints
remain in the parent; the copied evidence supports portable reporting.

Freeze all new sources, this protocol, copied inputs/reuse evidence, all job
configurations, runtime and passing software-verification evidence before one
launch. Workers execute only the new source snapshot. Recheck the complete
parent at closeout; include its identity in the new completion record.

## Measurements and plots

Record final Recall@2 and exact-score tie bounds, native train/test AUC,
accuracy and BCE, true-feature ranks, RatioNorm, objective, optimizer steps
and runtime. Selected-feature RF refitting is outside this scope.

Recovery averages can take only five levels with two true features and two
datasets. Add a continuous passive ranking diagnostic:

`normalized margin = (min true-feature |g| − max irrelevant-feature |g|) / max |g|`.

Use zero when all scores are zero. A positive margin means both true features
outrank every irrelevant feature; zero may be a tie. Retain raw margins and
true-feature ranks as well. This diagnostic never chooses a checkpoint or run.

- Plot each task's five C×rho slices at the five learning rates, separately for
  recovery, prediction AUC and normalized ranking margin.
- Also show rho×learning-rate slices at fixed C and per-instance learning-rate
  profiles so coupled changes are visible without a three-dimensional surface.
- Keep cell labels short. Put instance ranges and exact values in tables or
  separate plots, avoiding the overlap in the previous AUC figure.
- Show upper-C checks separately with their actual limited coverage.
- Compare adjacent tested levels within each instance while holding the other
  two parameters fixed. Summarize consistent changes and reversals descriptively.
- Do not interpolate missing cells, smooth a fictitious boundary, pool folds
  as independent samples, claim significance, or promote a default recipe.

All figures derive from accepted fixed-endpoint outputs. Reused points are
identified explicitly. A cell requires both independent instances for its mean;
partial observations remain provisional. Terminal reports retain unfinished
cells if the queue stops. Historical fit timings are not counted as new runtime.

## Runtime and failure contract

Observed parent current-fit time: mean 32.046 s plus mean 6.136 s orchestration.
For 428 new fits, the estimate is about **4h32m**. Applying the prior per-job
95th-percentile time uniformly gives about 4h52m, a planning proxy rather than
a guaranteed upper bound. Local sharing or new configurations may take longer.

Before each new job, check elapsed controller time against **18,000 seconds**,
reserving 60 seconds. Stop starting jobs when that target would be crossed.
Let the active fixed-120-epoch job finish; five hours is a scheduling target,
not a mid-update termination. No unstarted work automatically resumes.

Use the verified local Python 3.10 / Torch 2.5.1+cu121 environment, original user-site
policy, strict deterministic float32 on the RTX 3060 Ti, one CPU thread, no TF32,
CUBLAS_WORKSPACE_CONFIG=:4096:8 and at least 2048 MiB free GPU memory. Execution
is serial. The controller keeps the system awake only during its own lifetime;
it neither keeps the display on nor shuts down the computer. No cloud rental.

The first numeric, software, resource or identity failure stops the queue and
retains all evidence. No automatic retry, resume, repair of scientific outputs,
seed extension or changed tolerance. Preparation/software tests use temporary
fixtures outside results and do not count as scientific training.

New root: `results/studies/dense_grid_20261029_v1/`.
Completion requires 428 accepted new fits, 108 verified reused evaluations,
the complete 536-row report, unchanged frozen evidence and saved artifact hashes.
Actual `run_status.json` governs progress; a plan or registration is not a result.
