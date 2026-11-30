# XOR512 mechanism closeout: claims and supporting evidence

Status: verified development completion; no independent confirmation was launched.
There are 28 unique trainings in this round: one preserved and 27 additional.
Original-launch elapsed 4.13 hours; original 12-hour deadline retained.
Independent frozen verification passed 129 frozen files, 136 unchanged parent
files, 424 output hashes, 28 outcome rows, 20 paired contrasts and four interaction
rows. All three displayed PNG figures were visually inspected; paired PDF
exports are available for the two retrospective figures.

## Primary Recall@2 on the shared development pair

Intervals are exact-score tie bounds, not confidence intervals. Native current
final norms and LassoNet first-removal scores remain separate readouts.

| Arm | Instance1 | Instance2 |
|---|---:|---:|
| LassoNet reference (group-L1) | 100% | 100% |
| Our signed factorized baseline | 0% | 0% |
| Ours: magnitude-coordinate bridge | 0% | 0% |
| Ours: direct weights, same scalar split | 0% | 0% |
| LassoNet structure + joint RatioNorm, scale 1 | 50%–100% (tie unresolved) | 50%–100% (tie unresolved) |
| LassoNet structure + joint RatioNorm, scale 0.1 | 0%–100% (tie unresolved) | 50%–100% (tie unresolved) |
| LassoNet structure + joint RatioNorm, scale 10 | 50% | 50% |
| Ours: magnitude bridge + raw input | 0% | 0% |
| Ours: direct weights + raw input | 0% | 0% |
| Scale 10 + one output logit | 50% | 50% |
| Scale 10 + affine scaling | 50% | 0% |
| Scale 10 + one logit + affine scaling | 50% | 50% |
| Previous combination + continuous Adam | 50% | 50% |
| Previous combination + square channels | 0% | 0% |

## Claims and evidence

| Claim | Supporting evidence | Limit |
|---|---|---|
| Parameterization alone, or together with raw inputs, did not rescue the current method. | All current-family cells0%/0%; parameterization × input-basis interaction0/0pp. | Two observed inputs and one paired training seed each. |
| A joint RatioNorm recipient provides partial recovery. | Strong scale50%/50%; center primary bounds50–100% on both. | Multi-component recipient; not a minimal successful change to ours. |
| Readout ambiguity is material. | Center retains two true and one false feature, primary ranks1–3; final norm50%/50%. Strong scale ranks the true pair2–3 at point290, with a false winner. | Strong final/last-nonempty norms0%; secondary scores never replace primary. |
| Output-head and scaling effects are conditional. | One-logit × affine interaction0/+50pp; combined50%/50%. | Interaction appears only in input2. |
| The final square addition harms this tested prefix. | Continuous-Adam prefix50%/50%; square prefix0%/0%. | This configuration does not establish universal harm from square features. |
| Dominant-group feedback is a concrete candidate mechanism. | At epoch1200, a false group norm≈6.5 has negative RatioNorm derivative; true norms≈.008 have positive derivatives. Algebra and finite-difference checks agree. | Regularizer term only; not total gradient or a causal intervention. Finite joint solver remains part of the contrast. |

The first300 updates have bit-for-bit equal saved score prefixes for the native
LassoNet and the three RatioNorm scales. At epoch600 the native true-feature
norm ranks are1/2 in both inputs, versus2/3 for center RatioNorm. These norms
are diagnostic/secondary for LassoNet, not substituted primary outcomes.

For g_j=||beta_j||2, S=sum(g), r=||g||2:

    R=S/r; dR/dg_j=1/r-S*g_j/r^3.

The penalty alone favors enlarging a group above r²/S. Group-L1's nonzero
radial derivative is+1. This explains a possible reinforcement mechanism in
the saved states, but not a unique cause or a guarantee about other solvers.

All 379,200 regularized joint-RatioNorm updates used the three-step cap.
Recorded objective changes were nonpositive, no inner iteration exhausted its
backtracking allowance, and numerical-guard activations were zero in all arms.
The largest recorded hierarchy violation was 2.98e-8. These are implementation
checks, not proof of inner convergence; a converged-solver comparison is untested.

## Coverage boundary

All14 initial and14 admitted stage2 fits completed. No RatioNorm candidate
met the frozen exact100%/100% criterion. Therefore the conditional two
delivery-withdrawal fits and40 fresh-data fits remain unrun. There is no
fresh-data confirmation result, no default promotion and no proven minimal
successful modification. Further causal intervention would require its own
fixed design; no additional training is started by this analysis.

![Primary versus secondary readouts](figures/readouts.png)

![True-feature norm ranks](figures/true_ranks.png)

[Frozen study](../../studies/xor_mechanism_20261124_continuation_v1/SUMMARY.md)
· [English report](../../../docs/reports/LASSONET_VS_RATIONORM_20261121.html)
· [Exact derivative evidence](penalty_gradient_diagnostics.json)
· [Solver diagnostics](solver_diagnostics.json)
· [Provenance](provenance.json)
