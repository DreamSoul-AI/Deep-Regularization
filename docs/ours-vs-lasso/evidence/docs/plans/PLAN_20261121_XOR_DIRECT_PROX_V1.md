# XOR512: all-new bidirectional component experiments

**November 21, 2026 — COMPLETE; independently verified and documented November22.**

All16 new fits finished at21:14 local in150.1minutes, within the five-hour
hard cap. Zero reused outcomes, no failed fit, supervisor exit0. The frozen
verifier checked101 frozen files,227 output hashes,16 accepted outcomes,
12 paired contrasts and38,400 trajectory rows. All three plot pairs were
inspected. [Frozen report](../../results/studies/xor_bidirectional_20261121_v1/SUMMARY.md).

L_native/L_affine/L_delayed scored100%/0% Recall@2; L_adam100%/100%.
All four current arms scored0%/0%, also at every saved epoch. Primary
boundaries are unambiguous; numerical-guard activations and censoring are0.
The primary Adam effect is0/+100pp; other primary contrasts are0/0pp.
No tested single transfer achieves the current-method XOR512 goal.

The separate [readout audit](../../results/analyses/xor_bidirectional_readout_20261122_v1/audit.json)
explains native LassoNet instance2: the true features disappear at6,420/6,600
updates, re-enter at6,540/6,660, and both reach the norm Top-2 by9,030.
First-removal history retains their earlier disappearance; its final0%
does not mean the norm ranking never recovered. Secondary last-nonempty
recovery is100%. Affine/delayed instance2 secondary50% values have0–50%
tie bounds from padding with zero scores, not established recovery.
Original primary and secondary reports remain unchanged. No new defaults,
extra fits or combinations follow from this closeout.

The user rejected filling the comparison from earlier results and authorized
up to 4–5 hours for several new component comparisons. This replaces the earlier
saved-control draft at this stable path. No old outcome, trained checkpoint or
accepted-job receipt is included in the new comparison. All previous studies
remain closed and unchanged.

## Investigation logic

For each implementation difference, run both directions:

1. Start from LassoNet and replace that component with our choice.
2. Start from our method and replace that component with LassoNet's choice.
3. Compare each modified method against its own newly trained native baseline,
   on exactly the same input instance and training-example order.
4. Evaluate final declared Recall@2 and retain both instance outcomes and exact
   score-tie bounds. Inspect ranking trajectories only to explain the endpoint.

A reverse loss asks whether a component helps LassoNet in its own background.
A forward gain asks whether it transfers to ours. They are different questions.
Do not claim a unique cause from either direction alone, or interpret zero
versus zero as proof that a component cannot matter in a combination.

| Reverse effect inside LassoNet | Forward effect inside ours | Interpretation in this setting |
|---|---|---|
| Recovery decreases | Recovery increases | Reciprocal evidence that the implementation choice matters in both backgrounds |
| Recovery decreases | No increase | Useful to LassoNet, insufficient alone to rescue ours |
| No decrease detected | Recovery increases | Useful transfer, not shown indispensable to LassoNet |
| No decrease detected | No increase | No detected endpoint effect; floor/ceiling and interactions remain possible |
| Ambiguous ties or incomplete run | Any | Keep the comparison inconclusive |

## One common input pair; every fit is new

Use the same two XOR512 input arrays for all arms. They are the fixed comparison
inputs already selected for this project, copied from the original component
input directory. Reusing inputs is not reusing trained results. These datasets
have been observed before; this is controlled mechanism exploration, not fresh
held-out confirmation. Do not introduce separate A/B groups for different swaps.

- Instance 1 input SHA256: `174ed6fd469b8c0b4e003d55b883990ea1dacb87148e3855731b6a795642d84e`.
- Instance 2 input SHA256: `acb249f8b3e7a15e5dcc350c502d3bd50be546aece8ca5662cbee0ada7b489fa`.
- New initialization seeds: 11370001 and 11380001.
- New sampler base seeds: 31370001 and 31380001; epoch seed = base + epoch index.
- Each input has 720 fit rows, 80 validation rows and 200 test rows, with the
  original feature permutation preserved. Validation/test data and true support
  do not choose parameters, stopping epochs, path points or variants.
- Each fit starts from its seeded initialization, never a trained checkpoint.
  Initial parameters match exactly within model families. Actual minibatch
  orders match across all arms on each input. Architectures differ across
  families, so identical cross-family parameter initialization is not claimed.

## This round: 16 new fits, zero reused outcomes

Eight arms, two instances each. Every fit has 2,400 epochs, batch size 72,
24,000 supervised updates and 1,728,000 example presentations. There are no
additional combination arms or adaptive hyperparameter choices in this round.

| Component | LassoNet native choice | Our native choice | New reverse arm inside LassoNet | New forward arm inside ours |
|---|---|---|---|---|
| Input scaling | Train-only z-score | Affine 2x-1 | L_affine | O_zscore |
| Optimizer policy | Adam for 300 updates, then SGD momentum .9 | Continuous Adam | L_adam | O_switch |
| Regularizer-update cadence | Joint prox every update | Scalar RatioNorm prox/dual every 10 updates | L_delayed | O_frequent |

The remaining four fits are the two **new L_native** and two **new O_native**
controls. Each baseline is trained once per instance and is the common control
for the three swaps within that method. All 16 result rows must have origin=new.

The three components are selected because they admit precise bounded update
contracts without inventing a new joint RatioNorm/hierarchy solver. Selection
is not based on importing earlier effect estimates into this new experiment.

### Native LassoNet and its three variants

Official LassoNet 0.0.20 model/prox plus the documented zero-norm radial adapter,
inside a fixed-update experimental loop. This is not a claim to reproduce its
original early-stopped training driver.

- Raw inputs, 32–32 ReLU hidden layers, two output logits and cross-entropy,
  additive skip, hierarchy M=10 and native group-L1 penalty.
- Learning rate .001 in both optimizers, 300 dense updates with lambda=0,
  then 395 path points of 60 updates each,
  `lambda[j] = 3.2768 * 1.02**j`.
- No early stopping/backtracking; all scheduled updates continue after empty
  support. Weights remain continuous in all arms. No cold-weight restart.
- L_affine changes only input scaling.
- L_adam keeps the dense Adam optimizer and its existing moments through all
  24,000 updates. Its first 300 updates must match the new L_native baseline.
- L_delayed retains the native Adam-to-SGD transition. It applies the unchanged
  joint prox once per ten supervised updates, with
  `tau_block = sum(eta * lambda)` over that block, equal to `10*eta*lambda` here.
  Dense-phase hierarchy projection is also delayed to the block boundary.
  Lambda and optimizer boundaries align with blocks.

The delayed arm preserves the sum of nominal proximal coefficients, not the
nonlinear shrinkage or optimization trajectory. Hierarchy can be violated
between block boundaries. Require feasibility after each joint prox and record
intermediate violations. This exchanges cadence, **not** the scalar ADMM solver.

Keeping LassoNet's own group-L1 defines its native recipient background. No
standalone L1 is added to our method.

### Our method and its three variants

Unchanged factorized local-square gated model, 32–32 ReLU, one binary logit,
BCE and signed canonical RatioNorm with z/dual state. C=.01, rho=1, lr=.001.
Current restored-default-weight initialization; no additional warmup or path.

- O_native uses affine inputs, continuous Adam and one prox/dual operation
  after each ten-minibatch epoch.
- O_zscore changes only train-fit scaling, applied before constructing x².
- O_switch changes only optimizer policy: Adam300 then fresh SGD momentum .9.
  Its first 300 updates must match the new O_native baseline exactly. Weights,
  z and u remain continuous; fresh SGD state begins only at the declared switch.
- O_frequent changes only prox/dual frequency to every minibatch. It retains
  continuous Adam and the original scalar RatioNorm operation at C/rho=.01.

No z-to-g overwrite, added skip, hierarchy, standalone L1, or post-outcome
strength adjustment. More frequent auxiliary updates are not a direct joint
projection of the predictor weights.

## Readout, comparisons and figures

- LassoNet primary: first-removal point across the 395 recorded path points;
  unremoved features tie above removed features. Report censoring and exact
  boundary-tie intervals. Keep last-nonempty skip-norm recovery as a separately
  predeclared secondary readout; do not choose the better readout afterward.
- Ours primary: final nonzero-only Top-2 of |g|. All-zero scores select nothing.
- Six paired contrasts, each on both instances: every variant minus its newly
  trained native control. This gives 16 new outcomes and 12 contrast rows.
- Do not pool effects across different model families/readouts. Equal update
  counts and examples do not imply equal FLOPs or elapsed time.
- Record all epoch score vectors. Plot primary Recall@2 in two recipient panels;
  plot both true-feature ranks with tie bands and instantaneous norm Recall@2
  over training updates. LassoNet's norm trajectory is distinct from its primary
  removal-history score. Diagnostics cannot select a stopping point or winner.
- Report whether an effect repeats on both instances. A useful method candidate
  must subsequently pass a separately scoped fresh-input check. No default or
  universal law follows from this two-instance exploration.

## Verification and execution

New study root: `results/studies/xor_bidirectional_20261121_v1`.

Before launch: validate native-update equivalence on small random software
inputs; exact optimizer state continuity/switch timing; delayed-prox coefficient
sums and manual block updates; common-data initialization and sampler pairing;
all-new result lineage; score/readout reconstruction and tamper rejection.
Verify CPU/CUDA execution and require zero skipped software checks. A synthetic
full-dimensional timing check must leave room for all jobs, audits and reporting.

Freeze the finalized protocol, input arrays, all job identities, implementation,
unchanged numerical sources, installed LassoNet sources, runtime and successful
preflight. Register once. Every worker records completion hashes; the controller
checks identities, budgets, moments, input transforms, path/feedback traces,
paired initializations and minibatches, and all reported scores.

All current-method feedback centers, states and certificates are retained.
Verify every recurrence and certificate; independently replay 129 predetermined
proximal updates per fit (or every update for shorter software checks). Repeated
reporting verifies saved evidence without rerunning the numerical solver.

Hard local maximum: **18,000 seconds (5 hours)** from supervisor launch, including
startup, training, worker/controller audits and reports. Work deadline: 17,700
seconds. The owned process tree is stopped at 17,940 seconds, leaving 60 seconds
for cleanup. No automatic retries, extensions, extra fits or computer shutdown.
Stop on the first numerical/software failure or budget exhaustion and retain
accepted/partial evidence. Monitor in this chat; no completion automation.

## Remaining differences: next-stage design, not extra fits now

| Difference | Required next comparison design |
|---|---|
| Raw versus local-square input basis | Group expanded channels by original feature in LassoNet; remove square channels in ours; check equivalent original-feature selection budgets |
| Additive skip prediction | Separate prediction-off ablation from removal of the selector/hierarchy; define how a new skip shares our feature scores |
| Explicit hierarchy versus factorized effective gates | Include an independent-selector parameterization control; adding hierarchy is not a one-line constraint on existing g |
| Increasing versus fixed penalty | Define strength and path readout without true-support tuning; lambda and C are not interchangeable numbers |
| Direct versus auxiliary-variable regularization | Include a direct-weight matrix-ADMM bridge to separate update delivery from parameterization changes |
| Group-L1 versus RatioNorm inside LassoNet | Derive and check a valid constrained joint update before training; do not substitute a ratio penalty in an L1 prox formula |

Our method retains RatioNorm without standalone L1 throughout. Weight continuity
is already shared and is not counted as a differing component. Combinations are
later fixed-scope tests motivated by the new reciprocal evidence, not an automatic
search over every combination. The direct-column derivation remains available in
[the existing Scheme D analysis](../analysis/SCHEME_D_DIRECT_COLUMN_THEORY_20260819.md);
its prior results are not used as outcomes for this new investigation.

## Preparation record

Software preflight:628/628 passed, zero skips. An initial long temporary-path
run failed on Windows file creation; the unchanged checks passed with a short
workspace temporary directory. The random-input timing estimate is10,821.54
seconds before margin and14,426.925seconds with25% variation plus900seconds
for final verification/reporting. After timing, only failure-state preservation
was expanded; the successful training path is unchanged and the final628-test
preflight covers that source. No scientific outcome has been produced yet.

Launch record:101 frozen files; freeze `b9db4dea2f7f223000e5660a0fe43eb5e647f953865d7a0b344f11ed9c6c46c2`. Supervisor31220, controller27356. Work deadline23:39:09, tree stop23:43:09, hard total deadline23:44:09. The source snapshot retains the exact pre-launch protocol. Follow [run status](../../results/studies/xor_bidirectional_20261121_v1/run_status.json).
