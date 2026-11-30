# XOR512: mechanism isolation, bounded rescue, and conditional confirmation

Authorized November 24, 2026: implement the proposed mechanism investigation,
with a maximum 10–12 hours locally across stages. Main candidates remain
RatioNorm-only. L1 is the positive reference/diagnostic, never a promoted default.
All earlier studies remain closed. No old outcomes populate this study.

## Scope and decision order

New root: `results/studies/xor_mechanism_20261124_v1`.
One supervisor covers startup, training, audits, decisions and reports: 43,200 s
total, 42,600 s work, owned-tree stop at 43,140 s. No retry or extension. Each
stage needs a conservative timing admission before starting. Failure preserves
all evidence. A scientifically uninformative gate closes the experiment without
spending the remainder on redundant combinations. This does not mean every
possible comparison or the conditional confirmation has been completed.

All fits have 24,000 supervised updates, batch72, 720 fit rows, 32–32 hidden
layers. Matching examples/updates does not match proximal work, FLOPs or time.
Development uses the SAME two observed XOR512 input arrays as the previous
bidirectional comparisons, with new training/sampler seeds. Every arm on an
instance has the same actual minibatch order. No selected training checkpoint
is reused. Decisions may use development Recall@2, never fresh support/outcomes.

## Stage 1: fourteen fresh fits

Each arm is run on both development inputs:

1. `L_native`: controlled official group-L1/hierarchy reference. The new common
   operator's L1 branch is this EXACT official call, checked in software; an
   identical duplicate training would add no information.
2. `O_native`: unchanged signed factorized scalar-split baseline.
3. `O_absolute`: same factorized predictor with magnitude coordinate |g| in
   the scalar split. This is the necessary signed-to-magnitude bridge.
4. `O_scalar_direct`: direct effective input blocks, scalar split on block
   norms, same rho/C and once-per-epoch feedback. Comparing it with O_absolute
   isolates parameterization conditional on the common norm-coordinate split.
5–7. `L_ratio_small`, `L_ratio_center`, `L_ratio_large`: same LassoNet model,
   hierarchy, path and optimizer; bounded joint RatioNorm descent, with frozen
   coefficient multipliers 0.1, 1, 10. The scale is calibrated by the initial
   penalty-gradient Frobenius norm, not by true support or observed recovery.

For effective block A_j=s_j W_j, |g_j|=||A_j||2. RatioNorm(g)=RatioNorm(|g|).
The magnitude bridge and direct model share the prediction function, scalar
augmented objective, initial function, initial norm coordinate and readout.
They differ in parameterization and induced finite-step optimizer dynamics.
The signed baseline additionally differs in split-coordinate geometry; that
contrast is reported separately. No matrix-split/cadence change is hidden here.

## Bounded RatioNorm joint update (new algorithm, not an exact joint prox)

Let beta be skip weights, W first-layer blocks, S(beta)=sum_j||beta_j||2,
r=||beta||F, and Rbar(beta)=S/r for beta!=0, Rbar(0)=1. At a supervised center
(q,V), minimize approximately

    F(beta,W)=.5||beta-q||²+.5||W-V||²+alpha Rbar(beta)
    subject to max|W_j| <= 10||beta_j||2.

Start with the official zero-penalty hierarchy projection. At anchor (b,A),
test the surrogate

    alpha/r S(beta) - alpha S(b)/r³ <b,beta-b>
      + L/2 (||beta-b||²+||W-A||²).

Its value and first derivative match the RatioNorm penalty at the nonzero
anchor. Combining it with the Euclidean distance yields an official
group-L1/hierarchy prox at centers

    (q+(L+alpha*S(b)/r³)b)/(1+L), (V+L*A)/(1+L),
    threshold alpha/(r*(1+L)).

The group-L1 term belongs to a numerical surrogate; the scientific objective
is RatioNorm ONLY. Accept a proposal only when the surrogate upper-bounds the
actual RatioNorm penalty at that proposal AND the actual F does not increase,
up to declared float32 roundoff. Use at most3 accepted iterations and10
backtracking attempts per iteration. A rejected iteration retains the last
feasible state. Compare the feasible zero candidate with Rbar(0)=1. Record all
descent/feasibility certificates, iteration caps and129 full-state replays.
This gives checked finite objective descent, not global prox optimality,
convergence of the network, or inherited LassoNet guarantees.

Calibration: ||grad S(beta0)||F / ||grad R(beta0)||F, multiplied by the frozen
0.1/1/10 scale. Degenerate initial gradients fail rather than choosing a hidden
fallback. Equal initial gradient norm does not imply equivalent later strength.
Both coefficient magnitudes and realized update diagnostics are retained.

## Stage 2: conditional small factorial and progressive tests

Do NOT require perfect single-arm recovery to test an interaction. Always
retain the four-fit parameterization-by-input-basis factorial completion below
when its runtime fits. If O_scalar_direct already gives exact Recall@2=1 and
improves O_native on both inputs, prioritize this smaller current-family branch.
An exact1/1 RatioNorm rescue can also admit the LassoNet-family branch when
the native L1 reference is mixed; this supports a whole-method rescue question,
not component necessity where the reference failed. Otherwise, if L_native
gives exact1/1, admit an additional LassoNet-family
factorial/progressive branch when at least one L_ratio arm has an unambiguous
positive primary score. Choose it by maximum mean, then maximum worst-instance
score, then fixed order center, small, large. Ambiguous ties cannot nominate.
No positive L_ratio signal: run the current factorial only. The perfect
two-instance recovery rule applies to final candidate admission, not to singles.

For every branch, add O_absolute_raw and O_scalar_direct_raw
(four fits). Together with stage1 these form a parameterization-by-input-basis
2x2. Prefer successful direct-square, then direct-raw. Its withdrawal control
is the corresponding factorized magnitude-coordinate arm.

For an admitted LassoNet-family RatioNorm branch, fix its multiplier before adding
one-logit, affine, one-logit+affine (six fits: a complete2x2 including stage1),
then cumulatively continuous Adam and square inputs (four fits). Each prefix
starts anew. Prefer the closest successful prefix to ours in the fixed order
square, Adam, one+affine, one, affine, initial RatioNorm recipient. This remains
a multi-component RatioNorm hybrid, NOT automatically a minimal change to ours.
Final candidates must have exact lower-bound Recall@2=1 on BOTH development
inputs and exceed O_native on both. Prefer successful current direct-square,
then direct-raw, before any LassoNet-family hybrid. If none qualifies, close
without claiming that the unrun fresh stage failed. For a chosen hybrid,
train the chosen configuration with scalar-split RatioNorm and projected
hierarchy (two fits) as its update-delivery withdrawal control, using the SAME
initial-gradient calibration and path. This is an update-protocol comparison:
the split uses C/rho and a dual, whereas direct delivery uses learning_rate*C;
equal initial penalty-gradient calibration is not equal finite-step behavior.
Report removal effects without assuming
that withdrawal must hurt. If it ties, necessity is not established.

## Stage 3: conditional independent confirmation (40 fits)

Only after a development candidate qualifies: five new input datasets, two paired
training seeds per dataset, four arms (O_native, L_native, frozen candidate,
frozen withdrawal). All four arms share every dataset; no separate A/B method
cohorts. Ten training replicates are FIVE independent datasets, not ten.
The candidate and withdrawal configuration hashes are sealed before any fresh
training/evaluation. No fresh-outcome replacement, tuning or extra run.
Run in two balanced panels of20 fits: seed1 on all five datasets/all four arms,
then seed2 on the same five datasets/all four arms. Admission requires the
ENTIRE next panel to fit the conservative remaining runtime estimate. Panel2
admission depends only on runtime, never panel1 outcomes. If only panel1 fits,
report partial confirmation on five datasets/one training seed each: robustness
across training seeds is untested, and the intended40-fit confirmation is
incomplete. Never replace the candidate using either panel's outcomes.

All fresh inputs/seeds are prepared and frozen before launch. They remain
unused if the gate/budget does not admit confirmation. Report per-dataset
seed-averaged paired Recall@2, individual seeds and exact-boundary tie limits;
no universal law or global-minimum/default claim from five instances.

## Readouts and software release

Sole research endpoint: Recall@2. Native current-family final nonzero block/gate
norm; LassoNet-family first-removal score over395 predetermined checkpoints.
Report final and last-nonempty norm Recall@2 separately as predeclared secondary
views. A primary tie never qualifies via a favorable secondary result. This
preserves the pipeline comparison; different native readouts are not concealed.

Before release: check objective/gradient equivalence, L1-special-case equality,
random low-dimensional brute-force reference bounds and feasible descent,
zero/near-zero numerical cases, CPU/CUDA norm layout, source/hash tampering,
paired orders, stage selection and absolute-budget behavior. Full repository
software preflight has zero skips. Random-label full-width timing is separate
from scientific results. Freeze sources, inputs, decision rules and evidence.
No scientific retry; current-chat monitoring, no completion automation.
