# Predicting Top-K recovery at larger parameter scales

Date: 2026-10-30. Authorized by the user: build an approximate predictive model,
freeze predictions, then validate; local runtime budget about 1-2 hours.
Study: `predictive_scaling_20261030_v1`. Status is governed by its run_status.json.

## Question and target

Can a compact combination of C, rho and learning rate predict mean Recall@2 at
new absolute scales? The target is Top-K feature recovery only, not classifier
prediction. This is a prospective test of parameter extrapolation on the same
four previously observed Ring/XOR p128 instances, one split per instance. It is
not fresh-data confirmation. No default promotion follows from this study.

## Fit before observing new outcomes

Verify the completed dense parent and its coarse parent. Use only the 500 main
grid rows, aggregated to 125 configuration means per task, each from two instances.
The 36 already-seen upper-C rows are excluded from fitting and selection. Fit
separate Ring and XOR models. All coordinates below are base-10 logarithms.

| Family | Inputs |
|---|---|
| Constant baseline | Task training mean |
| Fixed ratio | log(C/rho) |
| Fixed two-coordinate | log(C/rho), log(lr*rho) |
| Learned one-coordinate | a log(C) + b log(rho) + c log(lr) |
| Full-coordinate control | log(C), log(rho), log(lr) |

Use centered Gaussian kernel ridge regression with predictions clipped to [0,1].
The learned direction is selected from sign-canonical primitive integer triples
in {-2,-1,0,1,2}, normalized to unit length. Search bandwidths 0.5,1,2 and ridge
values 0.01,0.1,1. Fixed ratio coordinates are divided by sqrt(2), so each coordinate projection
has unit Euclidean norm, just like each learned direction. Select by mean absolute error across 15 folds, each holding out
one whole C/rho/lr level; both instances always remain together. Every main-grid
configuration appears in three held-out planes; these are selection diagnostics,
not independent validation observations. Nominate a compact family separately
per task using the lowest development CV MAE among the three compact families;
round CV MAE to 12 decimal places and resolve ties in listed order.
Within a family, ties use deterministic direction/bandwidth/ridge iteration order. Retain all families and all predictions.

The Gaussian full-coordinate control returns toward the training mean far from
support. A compact model outperforming that control does not prove a scaling law.
Record raw and projected support distances. There are no confidence intervals
justified by two datasets or by overlapping parameter comparisons.

## Frozen prospective design: 64 new fits

Anchors A=(0.01,1,0.001), B=(0.01,0.1,0.001), ordered as C,rho,lr.
For each anchor and k in {sqrt(1000),100}, use:

| Path | New triple | Preserved coordinates |
|---|---|---|
| C/rho joint scaling | (k*C,k*rho,lr) | C/rho and lr |
| Inverse-lr compensation | (k*C,k*rho,lr/k) | C/rho and lr*rho |
| All increase | (k*C,k*rho,k*lr) | C/rho and lr/rho |

Add four one-coordinate controls relative to A: (1,1,0.001),
(0.01,sqrt(1000),0.001), (0.01,100,0.001), (0.01,1,sqrt(0.001)).
These 16 triples are absent from all 536 parent evaluations. Each is evaluated
on Ring and XOR, instances 1 and 2: 64 new fits. Controls precede scaling paths;
moderate k precedes k=100; within each scale use A then B, and the path order above.
Within each triple use Ring1, Ring2, XOR1, XOR2. No anchor retraining or new HPO.
Maxima: C=1, rho=100, lr=0.1. The inverse-lr path reaches 1e-5 deliberately.

## Unchanged worker and pairing

Copy the four verified input arrays and original initialization proof files.
Keep the identical numerical package, current worker, runtime, GPU, initialization
seed, fixed 120 epochs, local-square representation, Adam/ADMM updates and batch
size. Change only C/rho/lr and administrative study/job/protocol identifiers.
Compare initial parameter/RNG identities to the original input partner. Native
prediction diagnostics produced by the existing worker are retained but are not
model-selection or assessment criteria. No LassoNet, architecture change or RF run.

## Frozen assessment

Primary score: MAE between frozen predictions and observed two-instance mean
Recall@2 at the 16 new triples, separately by task and equally weighted across
tasks. Report all models, each instance, each path/scale, worst error and coverage.
The nominated compact model is assessed without refitting or replacement:

- Practical accuracy target: MAE <= 0.15 (15 percentage points).
- Useful against the constant baseline: MAE improvement >= 0.05.
- Competitive with full-coordinate control: MAE gap <= 0.025, descriptive only.

These are declared engineering tolerances, not statistical significance tests.
A useful-prediction claim requires both practical accuracy and baseline benefit
on each task; mixed results stay task-specific. Incomplete coverage or ambiguous
ranking ties block a definitive pass. Report tie bounds if present. Numerical
failure has undefined error, not Recall@2=0; never silently omit it or substitute
another point. Success does not establish exact ratio invariance or generality.

## Freeze, execution and failure rules

Before any new worker, freeze this protocol, numerical sources, model artifacts,
CV selection, candidate identities, exact predictions, inputs, initialization
proofs, parent evidence and successful local software verification. Register the
freeze in docs/EXPERIMENT_MANIFEST.md. Launch once from source_snapshot.
Expected wall time from old timings: about 45-60 minutes; no guarantee at new scales.
Cap: 7200 seconds, checked before each job with 60 seconds reserve; an active
bounded fit may finish after the target. Serial local GPU jobs, >=2048 MiB free.
First scientific/software/resource failure stops the queue and preserves inputs,
outputs and error. No automatic retry, resume, extension or tolerances changes.
No cloud rental or computer shutdown. Any later model refit is a separate scope.
