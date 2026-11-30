# XOR512: borrowing hierarchical coupling

Authorized November 10, 2026: test borrowing LassoNet's hierarchy for our method,
with the same local 1–2 hour budget and Recall@2 as the only research outcome.
New root: `results/studies/xor_hierarchy_20261110_v1/`. Prior studies remain closed.

## Motivation and the parameterization issue

The completed equal-budget component study recovered both features on both
instances with LassoNet's controlled reference, affine scaling, no additive
skip, and optimizer resets. Restoring dense weights at each path point instead
gave 0% on both. Our method already preserves weights, including in its failed
C-ramp study. No-hierarchy LassoNet produced a 512-way tie, with Recall bounds
0–100%; its ID tie-break is not successful feature recovery or evidence that
hierarchy is unnecessary. Direct z-score transfer left our method at 0%.

LassoNet bounds the nonlinear first-layer coefficients by an independent skip
selector; see the [paper](https://www.jmlr.org/papers/v22/20-848.html) and
[official implementation](https://github.com/lasso-net/lassonet).
For our current local-square block, the actual input coefficients are
`A_j=s_j W_j`, and `|g_j|=|s_j| ||W_j||F=||A_j||F`. Therefore
`max|A_j| <= M|g_j|` is already true for M>=1. Applying this directly would
not borrow an independent hierarchy. Bounding raw W by g instead would largely
constrain the redundant scale s, which is a different intervention.

The experimental model introduces an independent signed selector theta and
direct input blocks A. It retains the local-square predictor, ReLU32/32,
one-logit BCE, affine input transform, RatioNorm, and continuous Adam/z/u.
There is no additive skip prediction. All raw and square coefficients for an
original feature belong to the same block. Replacing s with theta preserves
parameter count, but changes optimization geometry and the selection coordinate.
This is an explicit experimental variant, not an unchanged package method.

## Objective and concrete updates

For the coupled arms:

`min BCE(f_A([x,x^2]),y) + C RatioNorm(z)`

subject to `theta=z` and `max_{hidden,channel}|A_j| <= M |theta_j|`.
Use the package's existing definition and zero convention for RatioNorm.
At each minibatch, Adam updates the smooth augmented objective
`BCE + (rho/2)||theta-z+u||^2`, then project `(theta,A)` onto the hierarchy.
Keep Adam's moments; do not reset optimizer or weights. At each epoch end:

1. `v=theta+u`.
2. `z=canonical_signed_ratio_prox(v,C/rho)`.
3. `u=u+theta-z`.

The neural block is projected Adam with an **Euclidean** projection; this is
not an Adam-metric proximal step or an exact neural subproblem solve. No
convergence or recovery guarantee is transferred from LassoNet. The constraint
holds for theta/A after every minibatch; z need not satisfy it before consensus.

Projection is separable by original feature. For incoming `a=|theta_j|` and
descending `b=sort(|A_j|)`, solve the convex radial problem

`min_{t>=0} .5(t-a)^2 + .5 sum_l max(b_l-Mt,0)^2`.

With q clipped entries the candidate is
`t_q=(a+M sum_{l<=q} b_l)/(1+q M^2)`.
Choose the interval `b_(q+1)<=M t_q<=b_q`, restore the incoming selector sign,
and clip each weight to `[-M t_q,M t_q]`. At an exactly zero incoming selector,
both signs tie: choose positive deterministically. A zero selector with a live
weight block can revive; no division by its norm or zero-locking rule is used.
The radial solve uses float64 then casts to the model float32. Check normalized
radial stationarity <=1e-12 and float32 feasibility violation <=2e-6 every step.
Record first/selected/last projection inputs and outputs for replay. These are
numerical implementation checks, not success metrics.

## Frozen design: eight new fits

Two fresh independent XOR512 datasets, n=1000 and K=2. Shared 720/80/200
fit/validation/test splits and feature permutation within each dataset. Only fit
rows and labels enter training. No true support, validation scores, or test
metrics choose M, epochs, stopping, penalty, or a readout.

| Arm | Predictor and selector | Hierarchy | Purpose |
|---|---|---|---|
| current | Existing factorized s/W, effective g | None added | Measured baseline |
| uncoupled | Direct A, independent theta | None | Parameterization/control |
| hierarchy_M10 | Direct A, independent theta | M=10 | Primary transfer from the prior LassoNet M |
| hierarchy_M1 | Direct A, independent theta | M=1 | Predeclared tighter-coupling check |

All arms use **2400 epochs, batch72, 24,000 Adam updates, 1,728,000 example
presentations, C=.01, rho=1, lr=.001**, on the local CUDA GPU. No C path, L1
substitution, input-scaling change, additive skip, or new architecture search.
The baseline uses restored-default-weight initialization. For the experimental
arms initialize `A=sW`, `theta=g` from the same baseline draw; biases and later
layers are copied exactly. Initial predictor functions agree up to documented
float32 arithmetic differences, not necessarily bitwise. The M=1/10 hierarchy
is initially feasible. No projection-based initialization adjustment is needed.
Exact epoch permutations are paired across all arms using the same package
sampler; reset only the epoch sampling seed, never learned state.

The uncoupled selector has no supervised-gradient connection to A: it is a
deliberately disconnected negative control, not a competitive selection method.
Coupled-minus-uncoupled isolates the constraint within the new parameterization.
Coupled-minus-current tests the whole transfer, including parameterization and
readout changes. Improvement against the disconnected control alone is not
improvement over our method.

Data/init/permutation/split/validation/sampler seed bases:
3066111000/3166111000/3266111000/3466111000/3566111000/3666111000 plus 10000 times
instance (1,2). Reject prior manifest seed, sampler-range, and raw-array identity
collisions before freeze. Queue arms in table order, both instances per arm.

## Outcome and interpretation

Primary outcome is final Recall@2: current ranks final |g|, experimental arms
rank final |theta|. All arms use the package's nonzero-only Top-K policy: select
at most K strictly positive scores, so all-zero scores give zero recovery;
do not fill remaining positions with zero-score original feature IDs.
No path/readout/epoch selection after outcomes, no secondary
predictive objective. Report both instance values, means, exact-score tie bounds,
and six paired contrasts per instance: M10-minus-uncoupled, M1-minus-uncoupled,
M10-minus-current, M1-minus-current, uncoupled-minus-current, M1-minus-M10.
Report incomplete coverage and intervention inactivity explicitly. ID tie-breaks
do not establish learned recovery when bounds cross competing outcomes.

M10 is the primary transfer; M1 is a predeclared sensitivity test, not a best-M
search. Improvement in both fresh instances supports this tested transfer only;
two instances cannot establish a general law or promote package defaults. A
failure cannot exclude other couplings or penalty schedules. Equal updates and
examples do not imply equal FLOPs, compute time, or optimization trajectories.

## Verification and execution

Software checks cover the independent scalar optimization oracle, equality to
the official hierarchy projection at nonzero selector inputs, zero-radius
revival, signed/tied/zero cases, idempotence, CPU/CUDA workers, initial-function
and sampler pairing, RatioNorm/dual recurrence, projection evidence and failure
retention. Full current preflight must pass with zero skips before one freeze
and launch. No scientific pilots, retries, resumes, extensions, or outcome-based
repairs. The only changes are experiment-local; package defaults stay intact.

Historical 24,000-update current jobs took 588–752 seconds each. Eight comparable
fits suggest 78–100 minutes before additional projection and audits; runtime is
uncertain. Training and worker audits share a strict **6900-second** deadline,
with 300 seconds reporting reserve inside 7200 seconds. No new worker in the
final 60 seconds. The controller bounds its own active worker; if the cap or a
failure is reached, preserve partial results and stop without automatic retry.

Completion requires frozen source/input/protocol/preflight hashes, all eight
accepted identities, job artifact hashes, eight rows and twelve paired contrasts,
initialization and 2400 sampler hashes per instance, all prox/dual replays,
projection certificates/samples and report/figure hashes. A read-only monitor
reports verified completion or stoppage once and is removed. Existing studies,
including original plots, remain unchanged.
