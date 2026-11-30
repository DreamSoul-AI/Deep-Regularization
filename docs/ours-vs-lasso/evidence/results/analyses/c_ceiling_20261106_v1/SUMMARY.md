# How large should C be for a midpoint search?

**C = 100 is a defensible upper endpoint for the next search.** At each nonzero center saved in the October dense-grid and larger-scale runs, the current auxiliary update would admit a one-coordinate solution by C = 100, holding that center and its recorded ρ fixed. The largest such threshold was 84.639 on Ring and 93.961 on XOR. A model trained from the beginning at a larger C can reach different centers. Its final Top-K Recall@2 still needs to be measured.

## The historical largest-C formula

The June run5 derivation defined a coordinate threshold and a schedule endpoint:

$$
C_{\mathrm{crit},j}=\rho\,s_j\,|z_j+u_j|,\qquad
C_{\mathrm{zero}}=\max_j C_{\mathrm{crit},j},\qquad
C_{\max}=\eta C_{\mathrm{zero}}.
$$

Here $s_j$ was the external score used by that particular soft-threshold step. The saved $z+u$ (after the dual update) reconstructs its previous center. On six Ring folds at ρ = 200, mean $C_{\mathrm{zero}}$ was 341.4215. The historical choice $\eta=0.01$ gave the schedule endpoint 3.4142. The coefficient 0.01 was a range-setting convention. The later July two-copy branch also tested much larger scheduled C values with a different update.

[Historical derivation](../../../docs/analysis/C_ZERO_DERIVATION_AND_GLMNET_LIMITS_20260605.md) · [Six-fold source result](../../ablation/verify_czero_run5_ring_full_20260605_103809.json) · [July two-copy record](../../../docs/analysis/STRICT_TWO_DUAL_ADMM_EXPERIMENT_SUMMARY_20260723.md)

## The corresponding threshold for the current solver

The current method applies the signed RatioNorm proximal update to $v=g+u$ with $\lambda=C/\rho$. Its objective is

$$
\tfrac12\|z-v\|_2^2+\lambda\bar R(z),\qquad
\bar R(z)=\|z\|_1/\|z\|_2\quad(z\ne0),\quad \bar R(0)=1.
$$

Write $a=|v|$, $m=\max_j a_j>0$. Keeping just a largest coordinate at its original value pays the same penalty as zero and reduces the squared-error term by $m^2/2$. Thus zero cannot minimize this objective for a nonzero center, at any finite C. **The relevant endpoint is the first C for which a one-coordinate solution is globally optimal at that center.**

To derive it, align signs with $v$ and write $|z|=r q$ with $q\ge0$, $\|q\|_2=1$. For each direction $q$, minimizing over $r$ gives $r=a^\top q$. Dropping the common constant, the objective becomes $-(a^\top q)^2/2+\lambda\|q\|_1$. Comparing each direction to the best one-coordinate direction gives the exact threshold

$$
\boxed{\displaystyle
C_1(v,\rho)=\frac{\rho}{2}
\sup_{q\ge0,\,\|q\|_2=1,\,\|q\|_1>1}
\frac{(a^\top q)^2-m^2}{\|q\|_1-1}.}
$$

Use zero for the threshold when $v$ is already one-sparse. At equality a multi-coordinate minimizer may tie. Strictly above the threshold only one-coordinate directions can minimize. Ties for the largest entry of $|v|$ may still give a choice of coordinate. The training implementation reads the final Top-K features from $|g|$, while this formula concerns one update of $z$.

For a quick conservative bound, let $b$ be the second-largest entry of $a$ and $L=\|v\|_2$. Write $h=\|q\|_1-1$. Then $a^\top q\le m+b h$ and $a^\top q\le L$. Multiplying the two inequalities $a^\top q-m\le b h$ and $a^\top q+m\le L+m$ when the numerator is positive gives

$$
C_1(v,\rho)\le\tfrac{\rho}{2}\,b\,(m+L).
$$

Replacing $b$ with $m$ gives a looser bound. That looser calculation supplied the preliminary suggestion of 256. The numerical intervals below evaluate the exact threshold more tightly.

[Current training update](../../../src/deep_regularization/training/admm.py) · [Signed RatioNorm objective and implementation](../../../src/deep_regularization/solvers/canonical.py)

## A bound combining C and ρ

The update uses $\alpha=C/\rho$. At a fixed nonzero center $v$, write $\alpha_1(v)=C_1(v,\rho)/\rho$ for the first ratio at which a one-coordinate minimizer exists. Scaling $v$ by $k>0$ scales $\alpha_1$ by $k^2$. This explains why an absolute ratio cutoff needs a specified set of centers.

For a bound that applies to any nonzero center, define the dimensionless strength $\gamma=C/(\rho\|v\|_2^2)$. For the current signed RatioNorm objective, its one-coordinate threshold satisfies the sharp bound

$$
0\le \gamma_1(v)=\frac{\alpha_1(v)}{\|v\|_2^2}
\le \frac{1+\sqrt2}{4}=0.60355339\ldots
$$

To see why, use the bound $\alpha_1\le b(m+L)/2$ above. Since $m$ and $b$ are the two largest magnitudes and $L=\|v\|_2$, we have $mb\le L^2/2$ and $b\le L/\sqrt2$. Adding the resulting bounds on $mb$ and $bL$ gives the constant. A center with two equal nonzero magnitudes attains it: the one-coordinate solution and the full two-coordinate vector tie in objective at exactly this value. A center that already has one nonzero coordinate has threshold zero. Above the exact constant every minimizer has one nonzero coordinate. The guarantee describes this auxiliary update only.

For the 600 trajectories below, ρ was constant within each trajectory. Dividing **each trajectory's** two saved threshold bounds by its own ρ, then taking maxima, gives the following brackets (rounded outward). The largest absolute C₁ and the largest ratio occur at different centers.

| Saved settings | Largest α₁, Ring | Largest α₁, XOR |
|---|---:|---:|
| Dense main grid | [77.412, 77.415] | [97.812, 97.813] |
| Upper-C check | [35.084, 35.087] | [19.826, 19.835] |
| Larger-scale runs | [19.187, 19.188] | [17.062, 17.063] |

Thus $C/\rho=100$ covers all 72,000 **frozen auxiliary inputs** inspected here. The largest ratio actually used to train the 600 selectors was about 3.1623. At that ratio and lr = 0.001 (C ≈ 0.31623, ρ = 0.1), both Ring instances recovered both features and both XOR instances recovered neither. A separate within-task contrast also holds the ratio and learning rate fixed: on each fresh Ring instance, Recall@2 went from 100% at (C, ρ) = (0.02, 1) to 50% at (0.08, 4). A range for final Top-K accuracy still requires full training comparisons.

[Per-setting outcomes](../formula_range_20261106_v1/paired_predictions.csv) · [Within-task fixed-ratio comparisons](../../studies/relationship_20261101_continuation_v1/SUMMARY.md)

## Thresholds from saved centers

Each entry encloses the **largest** fixed-center threshold among that task's 120 epoch boundaries and both previously observed instances for every setting in the group. Bounds are rounded outward. The 108 reused dense-grid fits are counted once.

| Saved settings | Centers per task | Ring maximum C₁ | XOR maximum C₁ |
|---|---:|---:|---:|
| Main grid, 125 settings | 30,000 | [16.526, 16.532] | [22.050, 22.051] |
| Upper-C check, 9 settings | 2,160 | [24.612, 24.627] | [19.826, 19.835] |
| Larger-scale runs, 16 settings | 3,840 | [84.63873, 84.63884] | [93.96096, 93.96106] |

Both overall maxima came from epoch 120 of runs originally trained with **C = 1, ρ = 100, learning rate = 0.1**. Re-evaluating only those two saved vectors with the current solver gave the following check. The numerical certificates passed at all four values.

| Fixed center | C just below the threshold | Nonzero coordinates in z | C just above the threshold | Nonzero coordinates in z |
|---|---:|---:|---:|---:|
| Ring, instance 2 | 83.79 | 3 | 85.49 | 1 |
| XOR, instance 1 | 93.02 | 3 | 94.90 | 1 |

## How the bounds were checked

For any $t\ge0$, a direction with $h=\|q\|_1-1$ satisfies

$$a^\top q\le t(1+h)+\|(a-t)_+\|_2.$$

At $q=(a-t)_+/\|(a-t)_+\|_2$ this is an equality whenever the denominator is nonzero. The calculation uses 257 evenly spaced $t$ values from the second-largest magnitude to zero. The feasible directions give a lower bound on the supremum. The limiting direction that adds a small amount of the second coordinate gives the additional lower bound $C_1\ge\rho m b$.

For the upper bound, intersect the adjacent affine upper lines as functions of $h$. Their intercepts are ordered by convexity of $\|(a-t)_+\|_2$ in $t$. On each segment the squared upper line minus $m^2$, divided by $h$, has the form $A h+B+D/h$ with $D\ge0$. Its maximum is therefore at a segment endpoint. At $h\downarrow0$ use the limiting first segment. The last segment is horizontal and its positive score decreases with $h$. This bounds the continuous set of directions between sampled points. Bounds are analytical in real arithmetic and evaluated in float64; the widest individual numerical interval across all centers was 0.061 in C units.

The calculation verified each input log against its completion inventory and checked one-coordinate, equal-magnitude, sign/permutation and scale cases. It used logged proximal centers and ρ only. It read neither feature identities nor recovery scores to choose the endpoint.

## What this tells us about the other parameters

- **ρ.** At a fixed center, $C_1=\rho\,\lambda_1(v)$ is exactly linear in ρ. For fixed C and $\lambda_1(v)>0$, the one-coordinate condition is $\rho\le C/\lambda_1(v)$. Changing ρ in training also changes the neural update and future centers. The fixed-center formula supplies no independent largest ρ for the training run.
- **Learning rate.** Learning rate changes the center through the neural steps. It does not appear in the proximal threshold once $v$ is held fixed. A practical upper learning rate requires training evidence under a declared criterion.
- **Top-K recovery.** $C_1(kv,\rho)=k^2 C_1(v,\rho)$ for $k>0$. A single C cannot cover arbitrary center magnitudes. On the saved range, **1, 3.1623, 10, 31.6228, 100** would give a geometric midpoint and two half-interval midpoints. A subsequent experiment could use fixed ρ/lr pairs, retain instance-level Recall@2 and check whether the behavior persists above 100. A fall or plateau in Recall@2 requires measurements of separately trained selectors. No monotone search rule follows from the derivation.

[Per-trajectory bounds, witness epochs and input hashes](thresholds.json) · [Reproduce the calculation](derive_ceiling.py)

## What knowing the Top-K budget adds

Knowing K fixes the evaluation budget. The current readout ranks $|g|$ and selects K features. Its success depends on which features reach the top of that ranking.

For the narrower question of obtaining K nonzero coordinates in one auxiliary update, define

$$
\mathcal A_K(v)=\{\alpha\ge0:\ \text{some global minimizer }z
\text{ of }\tfrac12\|z-v\|_2^2+\alpha\bar R(z)
\text{ has }\|z\|_0=K\}.
$$

This set depends on the magnitudes and gaps in $v$, and it can be empty. For any $t>0$, substituting $z=t w$ into the objective shows

$$\mathcal A_K(tv)=t^2\mathcal A_K(v).$$

The ranking and the desired K stay the same under this scaling, while every positive penalty boundary scales by $t^2$. Therefore K alone cannot determine a numeric α. Given a frozen v, the current solver can be used to search for penalties whose globally optimal candidate has the desired support. At tied optima, its declared deterministic tie rule also determines which candidate it returns.

For K at least two, a necessary condition for such an auxiliary minimizer is

$$
\alpha\le\alpha_1(v)\le\frac{1+\sqrt2}{4}\|v\|_2^2.
$$

Equality may permit a tie. This is a necessary bound for a multi-coordinate auxiliary solution. It gives no guarantee that the final learned gates rank the K true features first. An α calibrated from K and a saved state would therefore be a candidate to evaluate by Recall@K. Maintaining exactly K auxiliary coordinates throughout training would introduce an adaptive penalty policy that requires a separately defined experiment.
