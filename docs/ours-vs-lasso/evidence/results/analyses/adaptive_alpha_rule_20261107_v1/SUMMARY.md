# Choosing alpha from the current center and a feature budget

Created: 2026-11-07; checked through 2026-11-08. Status: **derived proposal with deterministic algebra checks; no neural training or recovery validation**.

Hold rho at a fixed positive value rho_0. Use K for the final feature-selection budget and m for the auxiliary support target. A first candidate is **m = min(p, 2K)**, so our Recall@2 tasks would target four auxiliary coordinates while still selecting and evaluating exactly two final features. The multiplier two is a proposed design choice, not an empirically established optimum.

## 1. What is being controlled

At each auxiliary update, the current implementation computes v = g_new + u_old and solves

$$
z_\alpha\in\arg\min_z\left\{\tfrac12\|z-v\|_2^2+\alpha\bar R(z)\right\},
\qquad \alpha=C/\rho_0,
$$

where $\bar R(z)=\|z\|_1/\|z\|_2$ for nonzero z and $\bar R(0)=1$. The final readout remains Top-K of $|g|$. Controlling the number of nonzero entries in z does not identify which entries are true features and does not enforce the same support in g.

The proposed controller chooses alpha from v and m, then sets **C_t = rho_0 alpha_t**. This is an adaptive penalty policy. It changes the original fixed-C algorithm; it does not establish convergence or improved Recall@K. Rho and the neural learning rate still affect future v values.

[Current update](../../../src/deep_regularization/training/admm.py) · [Current numerical proximal solver](../../../src/deep_regularization/solvers/canonical.py)

## 2. A concrete rank-gap formula

Sort the magnitudes of v:

$$a_1\ge a_2\ge\cdots\ge a_p\ge0.$$

Suppose m < p and the boundary has a strict gap $a_m>a_{m+1}$. Choose the midpoint cutoff and define

$$
\tau=\frac{a_m+a_{m+1}}2,\qquad
B=\sqrt{\sum_{i=1}^{m}(a_i-\tau)^2},\qquad
P=\sum_{i=1}^{m}a_i(a_i-\tau).
$$

The proposed penalty is

$$\boxed{\alpha_{\rm gap}(v,m)=\tau\frac{P}{B},\qquad C_{\rm gap}=\rho_0\alpha_{\rm gap}.}$$

Its corresponding stationary candidate, in sorted magnitude coordinates, is

$$\widetilde z_i=\frac{P}{B^2}(a_i-\tau)_+.$$

Restore the original coordinate order and signs afterward. This candidate has exactly m nonzeros. To derive it, write $|z|=r q$, with $q\ge0$ and $\|q\|_2=1$. For a fixed direction, the best radius is $r=a^\top q$. The regular stationary equations imply

$$q=(a-\tau)_+/B,\qquad r=P/B,\qquad \tau=\alpha/r.$$

These give the boxed formula. They also give $1-\alpha\|z\|_1/\|z\|_2^3=B^2/P>0$ and the inactive-coordinate condition $a_i\le\tau$.

**Stationarity is insufficient.** A different support can have a smaller objective. Evaluate alpha_gap with the existing canonical solver, which compares all its enumerated candidates, and accept it only when its returned solution actually has m nonzeros. The implementation's certificate is a numerical KKT check, not an interval-arithmetic proof that all possible roots were recovered.

If the boundary magnitudes tie, skip this formula and use the bounded search below. If v already has at most m active coordinates, use alpha = 0: the penalty cannot supply meaningful additional candidates absent from v.

## 3. Deterministic selection and fallback

Let n(alpha) be the support count returned by the solver under its existing support tolerance. The prototype uses $|z_i|>10^{-7}$ consistently, including alpha = 0. In exact mathematics, the corresponding quantity counts strictly nonzero entries.

1. Set m = min(p, 2K). Evaluate alpha = 0. If n(0) <= m, return this solution and record whether the target was met, the center had too few active entries, or the center was zero.
2. When the rank gap exceeds twice the support tolerance, evaluate alpha_gap. If n(alpha_gap) = m, return this evaluated solution.
3. For a nonzero center, use the search endpoint

   $$\alpha_{\rm hi}>\frac{1+\sqrt2}{4}\|v\|_2^2.$$

   The right side is a universal upper bound on the one-coordinate transition. The prototype uses the next representable float above it. Verify that the solver returns one active coordinate; a numerical discrepancy is an error, not permission to alter tolerances. For target m = 1, this gives a direct candidate.
4. For m >= 2, bracket the target between an evaluated alpha with n >= m and an evaluated alpha with n < m. Bisect arithmetically at most 12 times. Return the first evaluated solution with exactly m entries. If a sampled support count increases as alpha increases, stop and retain the diagnostics because this invalidates the numerical bracketing assumption.
5. If exact m is unresolved, choose among evaluated candidates with n >= m by minimizing

   $$\boxed{\big(n(\alpha)-m,\ \alpha\big)\quad\text{lexicographically}.}$$

   This keeps the closest sampled larger support. If several sampled penalties give that count, it chooses the smallest penalty. It never deliberately undershoots m when the center initially contains enough active coordinates. Alpha = 0 is an allowed fallback, which must be disclosed in any future experiment using the policy.

Return the **already evaluated** z together with alpha and its audit record. Keep the solver's existing deterministic tie rule; do not force m entries by dropping tied coordinates or inventing small nonzeros. A failed certificate or numerical inconsistency raises and preserves evidence.

Twelve refinements yield a finite search rule, not a proof that the desired support is impossible. The recorded status is therefore `target_unresolved_keep_extra`. Even if an m-support minimizer exists in theory, a narrow interval or the existing objective tie rule could prevent this search from returning it.

The worst case uses 15 solver evaluations: zero, gap proposal, upper endpoint, and twelve midpoints. This overhead needs profiling before any future training run. It is not covered by a previous experiment's runtime authorization.

### Why scalar bracketing is appropriate in exact arithmetic

For exact global minimizers at alpha_1 < alpha_2, adding their two optimality inequalities yields

$$\bar R(z_{\alpha_2})\le\bar R(z_{\alpha_1}).$$

This inequality alone would not establish monotone support for an arbitrary penalty. Here the regular solution directions have the particular form $q(\tau)=(a-\tau)_+/B$. On a segment with s active entries, let $S=\sum(a_i-\tau)$. Then

$$\frac{d\|q(\tau)\|_1}{d\tau}=\frac{S^2-sB^2}{B^3}\le0,$$

strictly when active magnitudes differ. These directions lose coordinates as tau increases. Sorting follows from rearrangement of the squared-error term; a negative regular scaling would reverse the ordering and cannot minimize when the active magnitudes differ. The degenerate tied-maximum segment reduces to the concave scalar comparison described below, whose intermediate supports cannot beat both endpoints. Thus the exact global solution path can drop support discontinuously, while its support does not increase with alpha. At ties use the declared smallest-support rule. Numerical candidate enumeration and absolute support tolerances are separate approximations, which is why the implementation checks its sampled ordering.

## 4. An exact example where m is impossible

Take v = (1,1,1,1,1,1,1,1). After optimizing the radius, write $s=\|q\|_1\in[1,\sqrt8]$. The variable part of the objective is

$$-s^2/2+\alpha s.$$

This is strictly concave in s, so its minimum is at s = 1 or s = sqrt(8). The solution therefore has either one or eight nonzeros. The transition is at

$$\alpha_*=(\sqrt8+1)/2\approx1.91421.$$

At the transition those endpoints tie; an intermediate support still has strictly larger objective. No alpha gives exactly four nonzeros. For K = 2 and m = 4, our conservative fallback returns the eight-coordinate solution, with alpha = 0 under the stated weakest-penalty tie rule. This example also shows why one must not promise a unique alpha or exact support for every v and K.

## 5. Why the auxiliary target should be larger than K

Using m = K immediately suppresses every current candidate outside K auxiliary entries. Early rankings can be wrong. With m > K, more candidates remain available for later neural and dual updates. This is a reason to test an oversized target, not proof that increasing m improves recovery.

For the current tasks, the initial proposal is **K = 2, m = 4**. A larger m weakens the immediate sparsity pressure and also retains more irrelevant coordinates. No function of v and K alone can tell whether those extra coordinates contain true features: the same v could be associated with different unknown supports.

The m target is held fixed for this first proposal. There is no new epoch schedule, warmup, hard deletion, or gate overwrite. The final score remains Recall@K from the learned effective gates, and all true-support labels stay outside the alpha controller. Coordinates may return in later iterations because v changes; a zero entry in z does not permanently remove an input feature.

Rho and learning rate remain choices. The support multiplier and finite search resolution are also explicit policy choices. This reduces manual tuning of the absolute C scale; it does not eliminate every hyperparameter.

## 6. What has been checked

The isolated [prototype](rule.py) exercises the actual current proximal solver on small deterministic vectors and saves [its checks](algebra_checks.json). It neither imports a training runner nor modifies the reusable package.

| Algebra case | Final K | Target m | Chosen alpha | Returned support | Meaning |
|---|---:|---:|---:|---:|---|
| v = (3, 2, 1.2, .9, .3, .2, .1, .05) | 2 | 4 | 2.30694858 | 4 | Gap candidate survives the solver's candidate comparison |
| v = (1.07, 1.06, ..., 1.00) | 2 | 4 | 0 | 8 | Gap penalty 1.91751333 returns eight; finite search leaves four unresolved |
| Eight equal unit entries | 2 | 4 | 0 | 8 | Four is impossible; keep extra candidates |
| v = (3, 2, 0, 0, 0, 0, 0, 0) | 2 | 4 | 0 | 2 | Center has fewer active coordinates than the target |
| Zero vector | 2 | 4 | 0 | 0 | No coordinate evidence in the center |

The nearly equal example explicitly checks that an m-support stationary construction can lose the solver's objective comparison. The stationary equations, single-coordinate/full-support boundaries, sign/permutation behavior on the first untied example, and scaling that example by three were also checked. In exact arithmetic, scaling v by t > 0 scales the formula and search endpoints by t^2 and z by t. Absolute numerical tolerances can break that covariance near their thresholds. Index-based tie handling can also break permutation covariance on tied inputs.

**Confirmed:** the fixed-center algebra, the need to check competing supports, a precise missing-support fallback, and the listed numerical checks. **Unconfirmed:** better Recall@K, the best support multiplier, a best fixed rho, training stability, and the runtime overhead on p128/p512 trajectories. No historical study or default was changed.

Related derivation: [C/rho threshold and scale bounds](../c_ceiling_20261106_v1/SUMMARY.md). Background on computing a fixed-penalty L1/L2 proximal operator: [Min Tao, SIAM Journal on Optimization](https://epubs.siam.org/doi/10.1137/20M136801X). The inverse selection of alpha and the oversized support target specified here are proposals, not results established by that reference.
