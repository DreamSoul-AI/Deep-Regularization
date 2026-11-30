# XOR512 minimal-change investigation: first two-hour round

Authorized November 19, 2026: investigate the LassoNet/current-method gap,
seek the smallest useful change, and continue toward a verified result. The
user explicitly limited the **first round to two hours locally**. Recall@2
is the only success criterion. No standalone L1 is introduced.

## Evidence and causal question

The saved, controlled 24,000-update LassoNet reference recovered both features
on both component-study datasets. Removing its additive skip or resetting
optimizer momentum between path points retained this outcome. Also resetting
weights destroyed it. Weight continuation is useful there, but our method
already preserves weights. Scaling transfer, hierarchy transfer, the tested
RatioNorm ramp and square-channel deletion did not close the gap. These are
conditional results, not proofs that those components never matter.

The remaining inexpensive, separable differences are optimizer policy and
feedback frequency. LassoNet's joint proximal update is not the same operation
as our split auxiliary update. This round tests two transfers of update policy
without changing our representation, objective, canonical solver or readout.

## Frozen first-round design

Root: `results/studies/xor_update_20261119_v1`.
Parent: `results/studies/xor_components_20261109_v1`, freeze
`b4210308d7a3c078c7f9302f774443ef8a8e158a620b1864419c3c3fccf71e5d`.
Preserve its complete inventory and numerical package; verify its two accepted
`current_affine` controls before reuse. Reused fits are not new independent data.
The recorded Windows build changed from10.0.26120 to10.0.26300. Python,
PyTorch2.5.1+cu121, CUDA12.1 and GPU driver610.88 match the parent; the current
runtime is frozen separately. This is not an identical whole-host environment.
Require the first30 Adam epochs of B to match the saved parent numerically.

| Arm | Optimizer | RatioNorm prox and dual | Fits |
|---|---|---|---:|
| Baseline A | Adam throughout | Every 10 minibatches | 2 reused |
| Optimizer B | Adam first 300 updates, then SGD momentum .9 | Every 10 minibatches | 2 new |
| Feedback C | Adam throughout | Every minibatch | 2 new |

All arms: the same two observed XOR512 datasets, K=2, 720 fit rows, affine
inputs plus local square, 32–32 ReLU, same initial weights and actual batch
orders, batch72, 2400 epochs / 24,000 neural updates, C=.01, rho=1, lr=.001.
Continuous weights/z/u. B starts fresh SGD momentum at the declared switch;
its initial 30 Adam epochs must match the preserved baseline exactly.
C increases prox/dual updates from 2400 to 24,000. This is a change in ADMM
dynamics and computation, not a mathematically equivalent LassoNet joint prox.
No additive skip, hierarchy, penalty path, extra epochs, alternate ranking,
true-support checkpoint selection or package-default changes.

The two primary contrasts are B−A and C−A, each reported separately for both
instances and as a mean. Final nonzero-only |g| Recall@2 uses the existing
tie bounds. All-zero scores select no features. A provisional candidate must
have an unambiguous lower Recall bound of 1 on **both** observed instances.
An improvement below this threshold is progress, not achieving the target.
The combination B+C and its interaction are **not** tested in this round.

## Runtime and evidence

A software-only timing check on random 512-vectors measured approximately
0.043 seconds per canonical prox call. Four fits require 52,800 prox calls
(about 38 minutes at that rate), plus neural training and auditing. Prior
24,000-update fits took roughly 8–12 minutes of training plus audit each.
The forecast is roughly 75–105 minutes with uncertainty. Six new factorial
fits would risk the two-hour limit, so only four are declared.

Use the existing outer Windows process-tree supervisor: 7200 seconds from
launch including startup, training, audits and reports; 6900 seconds work;
owned-tree stop at7140 with60 seconds cleanup reserve. Preparation/software
preflight occurs before scientific launch. No extension or automatic retry.
Jobs run B instance1, B instance2, C instance1, C instance2. Stop at first
failure or budget exhaustion and preserve all accepted/partial evidence.
Monitor in the current chat, not through an automation.

Freeze all inputs, experiment source, unchanged numerical package, protocol,
runtime and zero-skip preflight before one launch. Save every prox center,
g/z/u, its online canonical certificate, every epoch readout, initialization,
optimizer transition states, final state and actual minibatch-order hashes.
Check every dual recurrence and certificate. Independently replay the
canonical solver at **129 uniformly spaced predetermined updates**, including
first and last (all updates for smaller software tests). This is explicitly
a sampled independent replay, not a redundant second solve of all24,000 calls.
Controller/report checks reuse that audit after checking artifact hashes and
all recurrences; no repeated full numerical audit during reporting.

Software checks must cover exact equivalence with the existing canonical loop
before interventions, agreement with a manually switched reference optimizer,
CPU/CUDA execution, state/weight continuity, counters, actual batch orders,
full small-case prox replay and rejection of tampered traces. The signed
RatioNorm solver and current package remain byte-identical to the parent.

## Decision sequence toward the requested goal

1. Complete and verify these four fits; show final Recall@2 and true-feature
   ranks through training, with diagnostics clearly separated from success.
2. If one single change reaches100% on both observed datasets, freeze that
   candidate before a separately budgeted paired fresh-dataset confirmation.
   Do not tune on the fresh confirmation outcomes. If both succeed, prefer
   optimizer-only for lower added computation; this tie rule is predeclared.
3. If only partial recovery occurs or both fail, the next discriminating test
   is their combination, followed if needed by a derived joint RatioNorm
   predictor/selector update. A new model or joint-prox claim requires its own
   derivation and implementation checks. Do not infer the penalty itself is
   uniquely responsible from a failed transfer.

These later stages remain a research plan, not extra fits hidden inside this
first-round budget. No method is guaranteed to meet the target. Report actual
negative or ambiguous outcomes faithfully, and preserve all original plots.
