# Candidate 4: staged ADMM-LassoNet / RatioNorm pilot

Date: 2026-11-29. User corrected the requested candidate from 1 to **4**.
This separately authorized pilot does not reopen any historical study. Candidate
1 has only a scoring utility and 16 passing software checks; no candidate-1
scientific fit was started. Keep those files outside this scientific comparison.

## Scope and decision

Run four new stage-1 fits: native LassoNet and three-copy ADMM-L1 on the two
previously observed XOR512 inputs. Use new paired initialization/sampler seeds
261129101/102 and 261129201/202. No historical outcomes/checkpoints are reused.
Admit two ADMM-RatioNorm fits only if **both native and ADMM-L1 achieve an exact,
unambiguous primary Recall@2 of 100% on both inputs**, and the remaining budget
admits both fits plus reporting. Freeze that decision before outcomes. No extra
arms, tuning, repeats, extension, fresh confirmation, or default promotion.

One outer process-tree supervisor bounds training, validation and reporting to
7200 seconds: work deadline 6900, tree termination at 7140, cleanup reserve 60.
Preparation/software verification precede that run envelope. Timing uses random
labels only. Numerical or integrity failure stops the run; a scientific gate
failure completes stage 1 and leaves RatioNorm untested.

## Common model and training

Reuse official LassoNet 0.0.20 and the documented exact-zero radial guard from
the existing controlled worker. Raw inputs, train-only z-score, two logits,
32--32 ReLU, skip, M=10 hierarchy, no dropout or weight decay. Each fit receives
24,000 updates, batch 72, 720 training rows: 300 dense Adam updates, followed by
23,700 SGD updates with momentum .9. Learning rate .001 throughout. A fixed
395-point path starts at 3.2768, grows by 1.02, and uses 60 updates per point.
This is the project's controlled fixed-update loop, not the original paper's
early-stopped training protocol. All arms have the **same dense prefix**, including
lambda-zero hierarchy projection; initialize ADMM copies at its endpoint.

## Three-copy split

For skip B and first-layer W, minimize task loss plus lambda R(Z), subject to
B=Z, B=P, W=T, and max|T[:,j]| <= 10 ||P[:,j]||2.
With scaled duals Uz, Up, Ut, a neural minibatch step uses

    CE + rho/2 * (||B-Z+Uz||F^2 + ||B-P+Up||F^2 + ||W-T+Ut||F^2).

After each neural step, with all centers formed from the newly updated B,W:

    Z = prox_(lambda/rho R)(B+Uz)
    (P,T) = Euclidean hierarchy projection(B+Up, W+Ut)
    Uz += B-Z; Up += B-P; Ut += W-T.

All copies are one separable auxiliary block. Neural optimization is finite and
nonconvex: this is ADMM-style training, not a globally convergent/exact ADMM solve.
Actual B,W are not projected or overwritten with Z/P/T after these operations.
Report all three consensus residuals, actual hierarchy violation and feasible
copy violation separately. No support threshold or post-hoc hard deletion.

Freeze rho=1/(3*lr)=333.3333333333333. This gives lr*(2*rho)=2/3 for the two
skip-copy quadratic curvatures, a fixed optimization-scale choice independent
of labels/support/outcomes, not an estimated optimum or convergence guarantee.

L1 uses sum_j ||Z[:,j]||2 and ordinary group soft threshold. RatioNorm uses
sum_j ||Z[:,j]||2 / ||Z||F, with R(0)=1. Its matrix prox reduces to the existing
certified signed RatioNorm prox on nonnegative column norms, then restores
directions. The hierarchy projection uses official prox with lambda=0; it is
**not** the November24 capped joint RatioNorm descent procedure.

For RatioNorm only, multiply the common lambda path by a scalar fixed from the
common dense-prefix endpoint: sqrt(number of nonzero columns) / ||grad R(B)||F.
This matches the initial L1 and RatioNorm penalty-gradient norms. It uses no
true support, outcome, validation score or grid search. A degenerate gradient
fails rather than silently selecting a coefficient. This convention is a
predeclared scale bridge, not equivalence of the two objectives.

## Readout identity and limits

Primary: first exact-zero column at each fixed path endpoint; never-zero columns
tie above all removed columns. Native scores use actual B; ADMM scores use its
declared **sparse selector copy Z**. These share the first-removal functional but
not the finite-state tensor. Call ADMM's result copy-based ranking, never actual
model deletion. It is a solver-plus-finite-consensus comparison, not evidence that
both models realize the same sparse forward path. Z-only sparsity is insufficient
for a claim of actual model sparsity or convergence.

Keep actual-B first-removal, final actual-B norms, final Z norms and last nonempty
selector norms as separate diagnostics. No retrospective readout selection.
Report deterministic tie-break values **and exact-score recovery bounds**; only
the lower bound 1 qualifies. Nonzero-norm diagnostics never pad with zeros.
All scoring of recovery occurs after fixed training; known support never enters
training, the coefficient bridge, timing or configuration choice.

## Evidence and checks

Before launch: all current software tests and targeted new tests pass with zero
skips. Freeze exact sources, vendored LassoNet, protocol, configuration, inputs,
software checks, timing and the original input-study inventory. Run frozen source
once; preserve all old sources/results and the package defaults.

Check initialization, dense-prefix state and minibatch identity across paired
arms. Record every update's residual/constraint/prox diagnostics, every epoch's
actual and selector norms, initial/warm/final states, and 129 predetermined full
update samples for independent recurrence/solver replay. Verify artifact hashes,
fixed updates, score reconstruction and branch decisions before final reporting.
No success or generality claim from two reused development inputs. The pilot
answers whether this fixed implementation is worth further investigation.
