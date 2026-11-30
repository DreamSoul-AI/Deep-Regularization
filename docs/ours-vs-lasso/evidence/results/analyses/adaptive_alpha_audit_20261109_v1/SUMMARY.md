# Why all adaptive updates selected alpha = 0

Date: November 9, 2026. **Saved-result diagnosis only; no neural training, retry, extension or change to the closed study.**

The requested support sizes were genuinely unavailable for these saved centers. The zero penalty was a separate consequence of the specified fallback: it preferred the weakest penalty among equally dense solutions. The search followed that specification, but the fallback made all three adaptive arms identical and unsuitable for testing the effect of m.

## Evidence and coverage

The original study's freeze, all 75 frozen files, 16 accepted jobs, and all 148 completion output hashes were verified before analysis. Frozen evidence was checked again afterward and remained unchanged. Original freeze: `e2fe89180563335bd6a85df8cb5a27801a420f1f255bdde6ffc4bbd8ebedbf65`; completion SHA256: `ac7b8548d8530ca47918505551be2816c8c9600ecb6613c644ce4adda50236f4`.

There are 1,440 adaptive updates: three arms x four datasets x 120 epochs. Within each dataset the three arms saved identical v values, so these provide **480 distinct saved centers**, not 1,440 independent states or data instances.

| Check | Result | Interpretation |
|---|---|---|
| All recorded search evaluations | 21,600 evaluations; 9,605 returned support128 and 11,995 returned support1 | No sampled support2,4,8; includes1,440 identity evaluations at alpha0 |
| Positive-alpha evaluations retaining128 entries | 8,165 | The search did try positive penalties; zero was not forced by failure to evaluate them |
| Fallback replay from each trace | 1,440/1,440 select alpha0 under `(support-m, alpha)` | Implementation agrees with the frozen tie rule |
| Mid-gap stationary candidates | All1,440 lose to a feasible dense or one-coordinate candidate; smallest objective excess2.60423 | The rank-gap formula supplies a stationary candidate, not the global proximal solution |
| Analytical exclusion, evaluated with directed decimal bounds | All480 centers exclude every support size2 through8 for every alpha>=0 | This rules out missed narrow intervals for the requested exact supports |
| Extra transition refinement | Eight centers: first/final epoch of each dataset;24 additional bisections each | Observed support remains128 on one side and1 on the other |
| Independent objective comparison | Full-support direction minimization versus one-coordinate objective | Crossing agrees with each refined bracket; midpoint differences below8.2e-11 |
| Numerical support tolerance check | Smallest dense magnitude at the eight lower transition endpoints:0.0898662; tolerance1e-7 | The observed dense states are far from the support-count cutoff |

The additional proximal evaluations use only saved v values and the frozen solver. They are mathematical diagnostics, not new selectors or new recovery experiments.

## The exact reason zero wins the fallback

For any requested m in {2,4,8}, every tested solution with support>=m had support128. The final rule was

$$\arg\min_{\alpha\ \text{tested},\ n(\alpha)\ge m}\big(n(\alpha)-m,\ \alpha\big).$$

The first term is identical across all feasible tested values, including alpha0. The second term chooses alpha0. This repeats every epoch and for every m. Thus the three arms have the same auxiliary update and training trajectory.

This is a **fallback-design failure for the intended comparison**, not an accidental reversal of the bisection inequalities or an unnoticed positive-alpha candidate. Selecting the strongest tested penalty before collapse would avoid the zero tie choice, but would still not produce2,4,8 nonzeros at these centers. It would also change future centers, so its training effect cannot be inferred from this audit.

With alpha0, z=v=g_new+u_old and the dual update gives u_new=0. The rho-weighted neural consensus term remains during the next neural block, anchoring g to its preceding auxiliary state. Therefore this should not be described as an ordinary unconstrained BCE-only training run.

## Why the target supports are impossible here

For a nonzero v, let a=sorted(|v|), L=||a||2 and R=||a||1/L. Aligning signs and writing |z|=r q, with q>=0 and ||q||2=1, the optimal radius is r=a^Tq. After removing a common constant, the objective is

$$J_\alpha(q)=-\tfrac12(a^\top q)^2+\alpha\|q\|_1.$$

Compare two feasible directions: the dense direction q_D=a/L and the largest-coordinate direction q_1=e_1. Their objective lines intersect at

$$\beta=\frac{L^2-a_1^2}{2(R-1)}.$$

To exclude support sizes2 through M, define

$$L_M=\sqrt{\sum_{i=1}^{M}a_i^2},\qquad B_M=\frac{a_2(a_1+L_M)}2.$$

For any direction with2 through M active coordinates, set s=||q||1 and d=a^Tq. Then1<s<=sqrt(M), d<=L_M, and

$$d\le a_1+a_2(s-1).$$

When d>=a_1 these inequalities imply

$$\frac{d^2-a_1^2}{2(s-1)}\le B_M.$$

When d<a_1, the same upper bound holds trivially. Therefore

$$J_\beta(q)-J_\beta(e_1)\ge(\beta-B_M)(s-1).$$

If **R>sqrt(M) and beta>B_M**, this is strictly positive. At alpha=beta the dense and one-coordinate directions tie, so q loses to both. For alpha>=beta it continues losing to the one-coordinate direction. For alpha<=beta,

$$J_\alpha(q)-J_\alpha(q_D)
=[J_\beta(q)-J_\beta(q_D)]+(\alpha-\beta)(s-R)>0,$$

so it loses to the dense direction. Thus such a q cannot be a global minimizer at **any alpha>=0**. No numerical proximal solver or monotonic-support assumption is needed for this exclusion.

The sufficient conditions hold for M=8 at all480 saved centers:

| Task / instance | Centers checked | Smallest certified lower bound on beta-B8 | R range (rounded) |
|---|---:|---:|---:|
| Ring /1 |120|0.275077|11.251–11.281|
| Ring /2 |120|0.309848|11.263–11.279|
| XOR /1 |120|0.300712|11.249–11.280|
| XOR /2 |120|0.299426|11.242–11.278|

Here sqrt(8) is about2.828, while the maximum possible R at p128 is sqrt(128), about11.314. The saved centers are dense with comparatively similar magnitudes, even though their top two entries can rank the true features correctly. The full-support versus concentrated-solution tradeoff skips the desired small supports.

The certificate calculation treats the saved binary floating-point centers exactly. Sums and squared norms are checked against rational arithmetic. Square roots are enclosed using adjacent80-digit Decimal values; subsequent lower/upper bounds use directed rounding. The table rounds the stored bounds for readability. This establishes the exclusion for the saved centers, not all future centers under a different policy.

## Refined transitions and independent objective checks

![Observed support transitions and independent objective comparison](support_transitions.png)

The left panels show frozen-solver evaluations. The right panels minimize the full-support direction directly over its cutoff tau and compare its objective with the one-coordinate solution, without using the solver's quartic reconstruction. This numerical comparison corroborates the observed128-to1 switch. The all-center proof above establishes the absence of supports2–8; the plots alone do not prove that every intermediate size9–127 is globally impossible.

| Final saved center | Independent full-versus-one crossing alpha | Frozen solver's refined bracket |
|---|---:|---|
| Ring /1 |0.998496316712|[0.998496316588,0.998496316765]|
| Ring /2 |1.012145269012|[1.012145268967,1.012145269146]|
| XOR /1 |1.056901210234|[1.056901210074,1.056901210260]|
| XOR /2 |0.995503889338|[0.995503889169,0.995503889344]|

## Consequence for the research decision

The frozen study still establishes100% Recall@2 for every arm on both fresh instances of Ring and XOR, with zero paired improvement over fixed C and no ambiguous ranking ties. It does **not** establish a benefit of m=K,2K,4K: the adaptive policies collapsed to the same alpha0 trajectory, and the baseline was already at the recovery ceiling.

More bisections cannot make the requested supports feasible for these centers. Before another training study, the controller needs an explicit policy for an unattainable support request; silently selecting zero should not count as a successful m intervention. A positive dense-side fallback can alter shrinkage but cannot by itself guarantee distinct m interventions. A mechanism that enforces cardinality would change the update objective and must be treated as a separate method choice. No such change or experiment was made here.

[Machine-readable audit, all certificates and traces](audit.json) · [Tolerance checks](tolerance_checks.json) · [Reproduce the main audit](audit_saved_centers.py) · [Original frozen study](../../studies/adaptive_alpha_20261108_v1/SUMMARY.md)
