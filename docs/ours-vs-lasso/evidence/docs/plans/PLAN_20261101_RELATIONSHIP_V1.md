# Disentangling C, rho and learning rate with saved evidence and a prospective factorial

Date: 2026-11-01. The user authorized broader exploration and up to 1-2 hours
of additional local scientific runs. This is a separate scope; prior studies
remain closed. Analysis: `relationship_exploration_20261101_v1`. New study:
`relationship_20261101_v1`. All claims concern Top-K Recall@2 only.

## Question and existing evidence

Does recovery depend mainly on C*rho, or also on its allocation between C and
rho and on a conditional learning-rate window? Same-product and same-ratio
counterexamples already rule out exact global invariance on the observed data.
A useful approximation may still exist. The neural step contains a rho-weighted
consensus penalty; the proximal step uses C/rho conditional on its current
center. Continuous Adam and finite 120-epoch dynamics do not imply an exact
product, ratio or lr*rho law.

Authenticate all 536 dense-grid and 64 scaling rows. They are now development
data, not untouched validation. Fit task-specific response models to two-instance
mean Recall@2. Compare product KRR, product-plus-lr KRR with an anisotropic
bandwidth (including an infinite lr bandwidth), full-three-coordinate anisotropic
KRR, additive quadratic and pairwise quadratic log-coordinate ridge models.
Bandwidths .5,1,2; kernel ridge .01,.1,1; polynomial ridge .01,.1,1,10,100.
Candidate counts are 9,36,81,5,5 respectively. The LR model contains product-only
as an exact candidate. Ties use deterministic bandwidth-major candidate order;
within each product bandwidth, the ignored-lr option comes first. This is not a
global complexity preference across bandwidths.

For the 500-row main grid, use 15 whole-level outer holdouts and tune solely
inside each training fold, pooling inner held-out errors by cell count. Score
each outer appearance before averaging; appearances are overlapping, not
independent datasets. Score the 36 upper-C and 64 scaling rows separately with
main-only fits as retrospective diagnostics. Fit final candidates to all 150
paired means per task, selecting by whole-coordinate-level CV with cell-count
weighting, and freeze all predictions. Do not select with any new study outcome.
Include training-mean and always-zero forecasts. Existing analyses/plots remain
unchanged. No claim that main-grid nested CV removes earlier model-choice adaptation.

## Fixed prospective design: 96 new fits

Use the complete 2 x 2 x 3 factorial:

| Parameter | Values |
|---|---|
| C | 0.02, 0.08 |
| rho | 1, 4 |
| Learning rate | 0.0002, 0.001, 0.005 |

All 12 triples are absent from the 600 development evaluations. The intermediate
C/rho values resolve the observed transition region, while three learning rates
can expose a window rather than impose a monotone trend. Each triple is run on
Ring and XOR p128, two original datasets plus two new independent datasets per
task: 12 x 2 x 4 =96. Old instances1/2 and fresh3/4 are separate assessment
cohorts. Never describe four datasets per task as four fresh confirmations.

Preserve each old NPZ byte identity and initial parameter/RNG proof. For fresh
datasets use the unchanged Ring/XOR generator, n=1000, p=128, one stratified
800/200 split, no inner validation, and a fixed feature permutation. New seeds
for data/init/permutation/split come from separate namespaces starting at
2026110100/2126110100/2226110100/2426110100, plus task_index*1000+instance*10.
Check seed and raw-data identity against prior October28/29 manifests. Generate
once without inspecting recovery; all 12 fits per dataset share inputs and
initialization. Keep the current numerical worker and package byte-identical,
120 epochs, CUDA, hidden layers[32,32], batch64 and checkpoint every10epochs.

## Frozen contrasts and assessment

For every task, cohort and learning rate, report all individual outcomes and
pair means, with the following contrasts frozen before new outcomes:

- Fixed product .08: Recall(.08,1,lr) - Recall(.02,4,lr). Product-only and
  product-plus-lr models predict zero; a nonzero result exposes omitted allocation.
- Fixed ratio .02: Recall(.08,4,lr) - Recall(.02,1,lr). This changes absolute
  scale while preserving C/rho.
- C effects at each rho; rho effects at each C.
- C-by-rho difference-in-differences at each lr; compare these across lr to
  expose conditional three-way behavior.
- High-minus-low lr and middle-minus-average-extremes at each C/rho pair.

Score every frozen model's mean absolute error and worst error separately for
old/fresh, each task and equal-task macro. Compare the preselected nominee to
product, training mean and zero, retaining all models even when the nominee
loses. Compare frozen numerical contrast predictions to observations; signs
and magnitudes are descriptive, not significance tests with n=2. An effect
seen in both fresh instances is limited replication, not a universal rule.
No binary general-law declaration or default promotion follows from this round.
Incomplete pairs have no primary target/error. Ties require recovery bounds
and block definitive conclusions; numeric failure has undefined error.

## Freeze and execution

Record model-selection evidence, every forecast and contrast, input manifest,
source snapshot, successful software preflight and parent evidence in the
freeze. Register the freeze and launch once from that snapshot. Queue config
blocks as C/rho pairs, then learning rate; within each configuration run both
cohorts and tasks as declared by the frozen job list. No adaptive point choice,
post-outcome refitting, retry, resume or budget extension.

Previous 64-fit run took43.8minutes; 96fits nominally65.7minutes plus auditing.
Target7200seconds with60seconds reserve, checked between jobs. An active bounded
fit may finish afterward. Stop on first software/numeric/resource failure and
preserve all evidence. Serial local jobs with at least2048MiB free GPU memory;
no cloud rental, computer shutdown, architecture change or LassoNet experiment.
