# Draft benchmark for identifiable Top K feature recovery

Date: November 21, 2026. Status: design and scoped novelty review; execution
protocol and runtime budget remain unset. No scientific runs are authorized by
this document.

The proposed contribution is a compact interaction-recovery module with an
explicit, unique predictive support and analytically matched comparisons. The
question is whether feature selectors recover that support when marginal signal
disappears, the table widens, or correlated substitutes become informative.
Recall@K remains the research outcome. The novelty assessment below supports a
modest benchmark extension, not a new general-purpose generator or a new theorem.

## Construction and measured object

The first version fixes **K = 4** so additive, pairwise and four-way mechanisms
can use the same support size. Let p be even. Generate p/2 independent pairs:

\[
B_i\sim\operatorname{Unif}\{-1,1\},\quad
E_i\in\{-1,1\},\quad P(E_i=-1)=e,\quad C_i=B_iE_i,
\]

with independent flips. Embed each sign as a continuous column:
\(X_{i,1}=B_iR_{i,1}\), \(X_{i,2}=C_iR_{i,2}\), where all magnitudes are
independent Uniform(0,1). Every column is marginally Uniform(-1,1).
Use **e in {1/2, 1/4}** for every pair, including all nuisance pairs. This gives
signal and nuisance columns the same unlabelled pair structure. Select four
distinct pairs; one designated member of each is an active feature. Random
column permutation hides pair orientation and active identities. Below,
\(B_1,\ldots,B_4\) denote the four active signs after relabelling.

Generate each binary label independently with

\[
Y\mid X\sim\operatorname{Bernoulli}(\eta(X)),\qquad
\eta(X)=\tfrac12+\tau f(B_1,B_2,B_3,B_4),\qquad \tau=\tfrac15.
\]

| Mechanism | f(B) | \(J_j\), for j = 1,...,4 |
|---|---|---|
| Additive | \((B_1+B_2+B_3+B_4)/2\) | 1/4 each |
| Two pairs | \((B_1B_2+B_3B_4)/\sqrt2\) | 1/2 each |
| Four-way parity | \(B_1B_2B_3B_4\) | 1 each |
| Branching | \((1+B_1)B_2/2+(1-B_1)B_3B_4/2\) | 1/2 each |

Here \(J_j=\mathbb E[(f(B)-f(B^{\oplus j}))^2]/4\), where
\(B^{\oplus j}\) flips sign j. Each mechanism has mean zero and variance one;
\(|f|\le2\). Consequently \(0.1\le\eta\le0.9\), \(P(Y=1)=1/2\), and
\(\operatorname{Var}(\eta)=0.04\). These are population properties, not sample
rebalancing rules. Preserve natural finite-sample class imbalance.

The target support \(S^\star\) contains the four original continuous columns
whose signs enter f. A companion column is a noisy substitute, not an additional
support member. Its sign correlation with its active partner is \(1-2e\).
All unused pairs are independent of Y. The evaluator retains the support and
pair map; learners receive only permuted X, y and K.

Optional task-specific, invertible affine transformations may be sampled for
all columns from the same predeclared distribution. They preserve the guarantees
below. They are not additional mechanism families. Rotations, clipping,
missingness, exact duplicates and arbitrary neural/GP functions are outside
this first version.

## Explicit support guarantees

Define a feature's population conditional contribution as

\[
D_j=\mathbb E\!\left[\operatorname{Var}(\eta(X)\mid X_{-j})\right].
\]

This is a certificate of the data-generating distribution, not a learner score.
For binary Y, its conditional mean determines its full conditional law.

**Proposition.** Under the construction above, \(S^\star\) is the unique
minimal predictive support. Every sufficient feature subset contains
\(S^\star\). In particular, the only sufficient subset of size four is
\(S^\star\). For an active column j,

\[
D_j=4e(1-e)\tau^2J_j\ \ge\ 3/400=0.0075.
\]

For each column outside \(S^\star\), \(D_j=0\).

**Proof.** Given the active signs, label noise is independent of every other
column, so \(Y\perp X_{-S^\star}\mid X_{S^\star}\). Expand f uniquely in
products of independent fair signs, \(f=\sum_A a_A\prod_{i\in A}B_i\).
Those products are orthonormal, giving
\(J_j=\sum_{A\ni j}a_A^2\). Conditional on all columns except active column j,
the remaining uncertainty about \(B_j\) comes from its noisy companion:
\(\operatorname{Var}(B_j\mid C_j)=4e(1-e)\). Its independent magnitude carries
no further information. Hence the displayed formula follows. All four J values
are positive. If a sufficient subset omitted j, then eta would be measurable
from \(X_{-j}\), contradicting \(D_j>0\). Conversely, omitting a nuisance
column leaves all active signs observed, so its contribution is zero. This
establishes sufficiency, necessity and uniqueness. Invertible column maps
preserve the conditioning information. End of proof.

| Mechanism | Each active D at e = 1/2 | Each active D at e = 1/4 |
|---|---:|---:|
| Additive | 0.0100 | 0.0075 |
| Two pairs | 0.0200 | 0.0150 |
| Four-way parity | 0.0400 | 0.0300 |
| Branching | 0.0200 | 0.0150 |

Exact enumeration of the 16 active-sign configurations, together with exact
conditional calculations for both flip rates, checked every table entry,
probability bound and moment on November 21. This was algebra verification;
no datasets or fitted models were produced. The guarantee is population
identifiability. It does not guarantee recovery from 1,000 noisy observations
or success of a particular optimizer. At e = 0, interchangeable signs destroy
uniqueness; that setting is excluded.

## Comparisons and their limits

The primary mechanism contrast is **branching minus two-pair Recall@4**. These
cases match p, n, K, class prevalence, total probability variance, and every
active D. Branching has a marginal effect for B2, whereas the pair mechanism has
none. Their interaction geometries also differ, so this contrast does not
isolate marginal information as the sole cause of any recovery difference.

The additive/pair/parity sequence keeps total probability variance fixed but
changes D. Indeed, \(\sum_jJ_j=\sum_A|A|a_A^2\): moving energy to higher orders
in these homogeneous-order cases increases this sum at fixed total variance.
Equal probability variance also does not imply equal Bayes error. Do not
describe that sequence as matching every notion of signal strength or difficulty.
It deliberately contains unfaithful pure-interaction distributions; the proof
above does not require graphical faithfulness.

Two further paired contrasts are p = 512 minus p = 128, and e = 1/4 minus
e = 1/2, within each mechanism. The e contrast changes both proxy information
and the covariance of nuisance pairs. Matching pair structure prevents an
unlabelled correlation pattern from revealing the active locations.

These are stochastic threshold-interaction tasks. They do not reproduce the
existing deterministic XOR or radial Ring distribution, and they do not cover
the smooth-function diversity of a general tabular foundation-model prior.

## Compact proposed evaluation

| Item | Proposed value |
|---|---|
| Conditions | 4 mechanisms x 2 widths {128,512} x 2 flip rates {1/2,1/4}: 16 cells |
| Samples | 1,000 per task: 800 fit rows and 200 validation rows, split independently of support |
| Development | 2 independent bundles for the first 3 mechanisms: 24 tasks |
| Final evaluation | 8 new independent bundles for all 4 mechanisms: 128 tasks |
| Family holdout | No branching task outcomes used for method/configuration selection |
| Primary outcome | Final Recall@4; individual tasks, family means and paired differences |
| Candidate selectors | Current RatioNorm, LassoNet, RF importance, mutual information, ReliefF |

A bundle shares latent sign/magnitude draws, label uniforms and stable feature
identities across its paired conditions. Width 512 extends the nuisance pairs
of width 128. Couple flip rates with common uniforms. Randomize public column
order and record the identity maps. Development and final bundles use disjoint
seeds. The eight final bundles are the independent units; the 128 task rows
are not 128 independent replicates. Report all eight paired values and any
uncertainty at bundle level. One recorded model seed per task combines data
and optimization variability; it does not estimate them separately.

Each adapter must freeze its ranking, eligibility, stopping rule and budget
before final evaluation. Retain final nonzero |g| for the current method.
Selection is capped at four; selecting fewer retains denominator four. Resolve
exact score ties by a fixed public-column rule and report attainable tie bounds.
Method-specific score signs must retain their declared meanings. No final
support-based epoch/configuration choice or learner-performance-based task
rejection is permitted. AUC/BCE cannot override the Recall@4 comparison.

With one configuration, this design entails **152 fits per method**, or 760 for
all five candidates, before any additional development search. It is not
assumed to fit previous two-hour study budgets. An execution protocol must
resolve adapters, search counts, resources, hard runtime cap, failure policy,
seeds and frozen manifests before any launch. Generator checks must verify
the proof assumptions, pairing and absence of support metadata in learner
inputs. All-zero or all-one sampled labels are recorded under the declared
failure policy, never silently replaced by favorable seeds.

## What is new relative to the closest benchmarks

| Dimension | Existing nonlinear benchmark | SCM3K | Proposed module |
|---|---|---|---|
| Generators | Ring, XOR, their OR compositions, and a random DAG [N1,N2] | Six SCM families on random DAGs [S1] | Four threshold-interaction mechanisms |
| Truth definition | Fixed formula inputs; DAG ancestors k and ancestors plus fork-related variables k2 [N1,N2] | Target Markov boundary; conditional-mean minimality under Assumption 2.1 [S1] | Unique minimal predictive support, K = 4 |
| Recovery assessment | bestK and best2K; additional DAG k2 readouts [N3] | F1, precision and recall alongside prediction [S1] | Recall@4 and declared tie bounds |
| Quantitative guarantee | The reviewed generator code gives support identities, without this conditional-contribution bound | Section 2 gives qualitative minimality; this matched positive margin is not reported [S1] | Explicit D and uniform lower bound 0.0075 |
| Controlled comparison | Nonlinearity, nuisance width and mixed signals already present [N1,N3] | Width, graph density and boundary-size bands [S1] | Branch/pair match in total variance and all four D values |
| Substitutes | DAG-related relevance groups [N2] | Boundary-adjacent/proxy masks considered [S1] | Noisy companions with identical nuisance-pair structure and preserved unique support |

The local DAG is a material precedent. For example, in an observed chain
A -> B -> Y, both A and B are ancestors, while B alone can suffice for
prediction. Its ancestor labels therefore measure a different recovery target;
this is not a retroactive finding that its historical results are wrong.

**Established ingredients:** synthetic known-support tests, DAGs, nonlinear
composition, high dimensionality, interaction-only signals, signal calibration,
and recovery metrics. The older [Relief/ReBATE benchmark][R1] also covers main,
epistatic and heterogeneous associations using a large simulation suite.
Its GAMETES-based cases further limit any claim that interaction-controlled
feature-selection benchmarks are new.

**Scoped addition:** a reproducible module that packages an exact support
certificate, an explicit noisy-substitute margin, and the particular matched
branch/pair comparison. Those specifications were not found in the inspected
SCM3K paper or local nonlinear-benchmark sources. The formulas use standard
orthogonal-product and conditional-variance reasoning; they are not claimed
as novel mathematics. The SCM3K comparison is paper-level: an associated
generator repository was not located in the inspected paper, so unreported
features are not treated as proven software absences.

**Assessment:** suitable as a supplementary evaluation contribution if it
produces a useful, reproducible recovery finding. Standalone benchmark novelty
is not established. The first version is small enough to audit, but its four
templates and their permutations are not evidence of broad mechanism coverage.
Borrowing a TFM prior or adding more random seeds would not strengthen that
claim by itself. TabICLv2 supplies the task-distribution inspiration [T1]; this
version uses a restricted construction so its guarantees are explicit.

## Sources and inspected versions

- [S1: SCM3K paper, arXiv v1, Sections 2.1–2.2, 4 and 6][S1], accessed November 21, 2026.
- N1: [local nonlinear generators](../../Feature-Selection-Benchmark/src/data.py).
  SHA256 `e676fa774f4b7194ae599e0508b2d2feb553ef4c76de9ea64fd9865388cdfb24`.
- N2: [local DAG generator](../../Feature-Selection-Benchmark/src/dag.py).
  SHA256 `1f63e4bc8c57486011c07b4d981a760ace2dbb146e7876e934dcc0b473f5b773`.
  N1/N2 were unchanged relative to this checkout's Git index when inspected.
- N3: [local benchmark driver](../../Feature-Selection-Benchmark/main-benchmark.py),
  `process_dataset_`; this file already contains local modifications.
  [Authors' repository](https://github.com/AntoinePassemiers/Feature-Selection-Benchmark).
- [R1: Urbanowicz et al., Benchmarking Relief-Based Feature Selection Methods for Bioinformatics Data Mining, 2018][R1].
- [T1: TabICLv2, arXiv v1, Section 5][T1]. Its ExtraTrees learnability filter
  serves pretraining and is not an acceptance rule for this recovery benchmark.

[S1]: https://arxiv.org/html/2605.29411v1
[R1]: https://pmc.ncbi.nlm.nih.gov/articles/PMC6299838/
[T1]: https://arxiv.org/html/2602.11139v1
