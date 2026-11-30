# XOR512: remaining components and progressive combinations

November 23, 2026. Authorized: new reciprocal single-change experiments followed
by progressive combinations, one shared dataset pair, up to 10–12 hours total.
The user explicitly permits an L1 diagnostic control in our model; the main
method and its progressive variants remain RatioNorm-only. Software gate passed
639/639 checks with zero skips. All25 arm configurations passed random-input
timing checks; the50-fit estimate with margin/startup/audit/report reserves is
40,047.19seconds (11.12hours), within the12-hour cap. This is the design to freeze;
the study's actual run_status.json governs launch/completion. All prior studies
remain closed and immutable.

## Logic and limits

Train all controls and variants anew. Keep the same two original XOR512 arrays,
720 fit rows, batch72, 24,000 supervised updates per fit. Use new paired training
seeds, with matched minibatches across all models. No old outcomes/checkpoints
populate this study. Two observed inputs support mechanism exploration only.

First evaluate individual modifications against the recipient's new native
control. Then evaluate fixed cumulative prefixes against both their immediate
predecessor and the native baseline. The ordering is fixed before outcomes,
not chosen by Recall@2. Each prefix starts from initialization: progressive
means cumulative model changes, not warm-starting a later arm from a trained arm.

Some structural differences cannot be changed independently. Adding our
hierarchy requires independent selector/direct-weight coordinates; an uncoupled
bridge separates that construction from its coupling constraint. Delayed or
split regularization is not a transplant of an identical scalar update.
Removing LassoNet hierarchy is a constraint ablation, not our implicit gated
coupling. Removing both hierarchy and additive skip disconnects its selector;
ties or zeros then indicate a noninformative readout, not learned recovery.

## Stage 1: single changes and necessary bridges (36 new fits)

Each row below has two independent paired training instances on the shared
input pair. Eighteen arms, each with 24,000 updates.

| Arm | Change from newly trained native recipient |
|---|---|
| L_native | Controlled official0.0.20 architecture/prox, z-score, raw, skip, M10, group-L1 path, Adam300 then SGD.9 |
| O_native | Current square/affine factorized model, C=.01,rho1,lr.001, continuous Adam, epoch RatioNorm feedback |
| L_square | Add zero-initialized square channels to nonlinear input blocks; raw predictive skip unchanged; hierarchy groups both channels by original feature |
| O_raw | Remove square channel; preserve initial raw channel and downstream weights |
| L_no_skip | Remove additive skip prediction; retain selector, penalty and hierarchy |
| O_skip | Add raw-input linear prediction using the signed effective gate g; no new independent unpenalized skip score |
| L_no_hierarchy | Remove explicit hierarchy; retain predictive skip/group-L1 (constraint ablation) |
| O_independent | Direct input blocks A, independent theta initialized to g, no coupling; negative-control bridge |
| O_hierarchy | Same independent construction plus max|A_j| <=10|theta_j| after each update |
| L_fixed | Replace sparse-phase lambda path by its arithmetic mean, preserving dense phase and total coefficient sum |
| O_path | Dense zero-penalty phase then geometric path normalized so its total C equals fixed-C total over24,000 updates |
| L_split_l1 | Same objective/architecture/hierarchy; scalar norm split, projected neural steps and L1 z/dual every minibatch |
| O_matrix | Direct A, matrix A=Z split and group RatioNorm prox every minibatch; bridge for parameterization, consensus geometry and cadence |
| O_direct | Same direct A, supervised Adam then group RatioNorm prox directly on A, coefficient lr*C; no Z/U |
| L_split_ratio | Replace L1 by RatioNorm within the L_split_l1 update, retaining hierarchy; compare against bridge, not only native |
| O_l1_control | Replace signed RatioNorm z-prox by signed L1 soft threshold; diagnostic only |
| L_one_logit | Replace two logits by their difference; preserve initial binary probability, first layer and skip prediction |
| O_two_logits | Symmetric logits (-f/2,f/2); preserve initial binary probability, backbone and gate |

Penalty calibration uses initial coefficients only: replacing group-L1 by
RatioNorm multiplies its coefficient by ||g_initial||2; replacing RatioNorm by
L1 divides by ||g_initial||2. This matches initial penalty value, not gradients
or later effective strength. No outcome-dependent calibration. L_one_logit is
an output/selector-geometry change as well as a loss representation change;
do not call it a pure CE-versus-BCE effect.

## Stage 2: fixed progressive comparisons (14 new fits)

No singles are repeated. Report the following chains, including their already
newly trained stage1 controls; all later prefixes are newly initialized fits.

LassoNet chain: L_native -> L_square -> L_square_no_skip ->
L_square_no_skip_no_hierarchy -> L_square_no_skip_no_hierarchy_fixed.
There are three new prefixes × two instances. The joint skip/hierarchy removal
is a declared disconnection control, not a claim to reproduce our gated model.

Our chain: O_native -> O_raw -> O_raw_skip -> O_raw_skip_hierarchy ->
O_raw_skip_hierarchy_path. Also train O_raw_skip_independent as the bridge for
the hierarchy step. Four new arms × two instances. The bridge changes coordinates
and scoring; hierarchy-minus-bridge isolates coupling within that construction,
while hierarchy-minus-raw-skip measures the whole transfer. No standalone L1
is added to this chain. The count is50 new fits overall.

These fixed chains test specified interactions, not every subset or ordering.
The available square-by-skip-removal (LassoNet) and raw-by-skip-addition (ours)
2x2 cells also give predeclared difference-of-differences interactions, reported
per instance with tie bounds. Neither one identifies all higher-order effects.
Output-head changes and penalty/delivery alternatives remain individually
controlled tests in this round. Original early-stopping/backtracking LassoNet
driver is outside the equal-update design, not claimed covered.

## Valid updates and evidence

LassoNet's native joint prox remains official0.0.20 plus the existing zero-norm
guard. The square variant reshapes [hidden,feature,channel] into [hidden*channel,
feature] for the same feature-wise constraint/prox; its skip stays on raw inputs.

The LassoNet split bridge minimizes the finite-step augmented objective
CE + rho/2||g-z+u||², g_j=||beta_j||2, with exact radial hierarchy projection
after the neural optimizer step. Its scalar z-step uses soft threshold or the
existing canonical signed RatioNorm prox; u <- u+g-z. rho=1. This is projected
finite-step ADMM-style optimization, not an exact neural solve, a new exact
joint RatioNorm prox, or an inherited LassoNet guarantee. Keeping this bridge
identical across both penalties isolates their conditional effect.

Direct group RatioNorm reduces to canonical scalar prox on input-block norms,
then reconstructs each block along its center direction. Matrix splitting uses
C/rho; direct delivery uses lr*C. Signed scalar coordinates remain unchanged
in the original gated model and independent-selector variant.
The C=0 dense phase in our path removes the RatioNorm coefficient only; its
neural consensus term remains. Projection counters in the implementation also
include native joint proximal calls, including shrinkage-only calls when
hierarchy is removed; they are not evidence that a removed constraint was active.

Use the new study's fixed native primary readouts: LassoNet first-removal
checkpoint over395 fixed observation points; ours final nonzero-only |g|,
|theta| or block norm as declared by the arm. For every arm also report final
norm and last-nonempty checkpoint norm Recall@2 with a common nonzero-only rule.
These secondary readouts do not replace primary outcomes or pick a winning
checkpoint. All-zero scores select nothing. Positive exact-score ties retain
recovery bounds. Save each epoch's feature scores and both true-feature ranks.

No optimization of classification metrics or held-out support. Save initial
and final weights/optimizer/RNG, actual batch hashes, every scalar feedback
state and certificate, prescribed projection samples, schedules and update
counters. Group/matrix updates save scalar certificates, reconstruction and
dual-recursion checks plus selected full-block replays to avoid unbounded
matrix trace storage. Numerical failure preserves state and stops the study.

## Budget and release gate

One outer supervisor covers both stages: hard43,200seconds, work42,600seconds,
owned-tree stop43,140seconds, final cleanup reserve60seconds. Reporting has
600seconds within the total. Serial jobs, no automatic retries or extension.
Stage2 begins only after every stage1 job is accepted; it is not gated on a
favorable scientific result. Report partial coverage honestly if budget stops.

Before freeze: test native equivalence, function-preserving transforms,
original-feature grouping, exact update recurrences/projection certificates,
penalty calibration, readout/tie policies, paired orders, artifact-tamper
rejection and failure/budget handling. Time random full-dimensional software
jobs; all50 fit estimates plus a margin and reporting must fit the12-hour cap.
If they do not, revise the pre-outcome design and communicate the tradeoff;
never silently truncate epochs or substitute previous results. Freeze and
register source/config/inputs/identities/readouts before one launch. Monitor
in this chat; do not create a completion automation.
