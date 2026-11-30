# XOR512: component attribution at a common update budget

Authorized November 9, 2026: isolate LassoNet components, control training budget, and test borrowing components to improve XOR512 Recall@2. Retain the local 1–2 hour envelope. New root: `results/studies/xor_components_20261109_v1/`. No closed run is reopened.

## What the existing evidence does and does not show

The closed `xor_path_20261109_v1` completed 10/10 jobs. Current-method baseline, longer fixed-C arms and the C ramp all scored 0% on both datasets; LassoNet scored 100% on both. However LassoNet used 74,503/73,282 updates, compared with 9,600 for each longer current arm. At the last recorded point before 9,600 updates, LassoNet still selected 298/291 features. Its completed-path ranking must not be described as a 9,600-update result. The earlier skip on/off study already recovered both XOR512 features on both instances, with hierarchy retained.

The official mechanism combines a linear skip selector, hierarchical coupling to the first nonlinear layer, and a dense-to-sparse regularization path. See the [original paper](https://www.jmlr.org/papers/v22/20-848.html) and [official implementation](https://github.com/lasso-net/lassonet). These motivate interventions; they do not prove what explains our saved outcomes. The installed 0.0.20 model/prox source is frozen for this round.

## Prospective design: 16 new jobs

Two fresh independent XOR512 datasets, n=1,000, K=2, shared 720/80/200 fit/validation/test rows and feature permutation across all arms. Only the fit rows enter training or scaler estimation. Validation/test prediction metrics are not used. Every arm has **2,400 epochs × 10 batches of 72 = 24,000 optimizer updates**, or 1,728,000 example presentations. A batch size of 72 avoids the previous mismatch between dropped and partial minibatches. All arms use identical epoch permutations within each dataset, with saved order hashes and RNG checks. Weight initialization is paired within each model family; different architectures cannot share an identical parameter tensor.

| Arm | Change from control | Interpretation |
|---|---|---|
| lasso_reference | Budget-controlled LassoNet recipe below | Positive control for this controlled experiment |
| lasso_affine | Replace train z-score with 2X−1 | Effect of input scaling at fixed architecture and training |
| lasso_no_skip | Zero additive skip prediction; retain selector, L1 and hierarchy | Effect of additive linear prediction |
| lasso_no_hierarchy | Group-L1 prox on skip coefficients only; no clipping/coupling of first-layer weights | Effect of hierarchical coupling, conditional on the same skip/readout |
| lasso_reset_optimizer | Reset sparse SGD momentum at every lambda point | Effect of carrying optimizer state along the path |
| lasso_cold_restart | Same momentum resets; additionally restore the same saved dense weights at every point | Effect of carrying weights, compared with lasso_reset_optimizer |
| current_affine | Current fixed C=.01, rho=1, lr=.001; affine + local square | Matched-budget baseline |
| current_zscore | Replace affine coordinate by train z-score, then local square | Direct transfer of input normalization only |

Current arms retain the package ADMM updates, signed RatioNorm prox, continuous Adam/z/u, effective-gate scoring, square32/32 ReLU and restored-default-weight initialization. The 24,000-update, batch72 baseline is newly measured; old results are not substituted. The scaler changes both the raw coordinate and its local square, but does not change architecture or parameter count. No hierarchy/RatioNorm hybrid is introduced here.

LassoNet arms use the official 0.0.20 model (512→32→32→2, ReLU, dropout0) and official hierarchical prox with the unchanged exact-zero radial adapter. M=10; Adam .001 for 30 dense epochs; SGD .001, momentum .9 for 395 lambda points × 6 epochs each. Lambda at point j is 3.2768×1.02^j for j=0,…,394. Dense lambda is zero; the hierarchical projection still operates in the dense phase when enabled. Group-L1-only replaces the hierarchical prox exclusively in the no-hierarchy arm. The no-skip hook preserves a zero gradient tensor for the selector so parameter ownership stays intact.

This is an **experimental fixed-update training loop**, not the original early-stopped LassoNet path: no validation stopping/backtracking, no automatic path stop at zero support, batch72, common package-style shuffled minibatches, and fewer epochs per path point. Scheduled updates continue after zero support so all completed arms use exactly the declared budget. No data-dependent lambda endpoint or added work. A failed positive control limits component attribution; it does not authorize changing this design or extending the run.

Epoch sampler seeds are reset to `sampler_seed + epoch`, with independent initialization seeds. Data/init/permutation/split/validation/sampler seed bases are 2066110900/2166110900/2266110900/2466110900/2566110900/2666110900 plus 10,000×instance (1,2). Reject prior manifest seed and raw-array identity collisions, including the declared sampler ranges. Queue the six LassoNet arms in table order (both instances per arm), then current_affine and current_zscore. No outcome-driven reordering.

## Readout and interpretation

Only Recall@2 is a research outcome. Current-method primary scores are final |g|. LassoNet primary scores order features by their first zero at a recorded path endpoint; once first removal occurs it is retained even if a feature re-enters. Unremoved features tie above all removed features at the budget endpoint. Record censor counts and exact-score tie bounds; a censored/tied ranking cannot establish a definitive advantage. The readout is shared across all six LassoNet arms, including cold restart.

A predeclared **secondary readout** uses skip-column norms at the last nonempty path endpoint, selected without true support. Evaluate it on the same trained path; no additional fits. Do not choose whichever readout wins after outcomes. This tests whether a conclusion depends on path-history aggregation. All-zero or exact-score boundary ties retain their bounds. Native prediction and sparsity do not determine success or break ties.

Seven paired contrasts, each on both instances: affine−reference; no-skip−reference; no-hierarchy−reference; reset-optimizer−reference; cold-restart−reset-optimizer; current-zscore−current-affine; LassoNet-reference−current-affine. The last is a whole-pipeline comparison, not component attribution. Equal updates and examples are not equal FLOPs or wall time. Architectures, objectives, optimizers and primary readouts still differ between model families.

A component is locally supported as helpful if removing it reduces unambiguously measured Recall@2 from a successful controlled reference, with both instance values reported. Zero versus zero is uninformative. Weight-continuation effects use the reset-optimizer control. Improvement in both current-zscore instances is limited direct-transfer evidence. Two independent instances do not establish a universal component law or authorize default promotion. This is a conditional one-factor ablation, not a complete interaction factorial or a proof of sufficiency.

## Integrity and execution limits

Software preflight must pass with zero skips before freeze. Tests cover official model/prox update equivalence, L1-only removal, initialization/minibatch pairing, weight/momentum restart semantics, train-only scaling, censor ties and stop evidence. Freeze source, vendor package, inputs, seed manifests, protocol and test proof before one launch. No scientific pilot or retrospective seed/epoch selection.

Training and worker audits share 6,900 seconds from launch, with 300 seconds reporting reserve inside 7,200 seconds. The controller refuses new jobs in the final 60 seconds and bounds its own active child. Historical timing suggests roughly 40–50 minutes for four current fits plus 15–40 minutes for twelve controlled LassoNet fits and audits; this is an estimate, not permission to extend. First software, numerical, resource or deadline failure stops and retains all evidence. No retry/resume, automatic schedule changes or extension.

Completion checks all frozen hashes, 16 accepted identities, every output hash, 16 primary rows, 14 contrasts, paired initializations and all 2,400 sampler hashes per instance, exact update counts, 395 lambda points, every current prox certificate, reset/continuation records, both readouts from saved scores, guard activations and the Recall plot. A read-only monitor stays quiet during normal progress, reports verified completion/stoppage once and is removed. Original reports and plots remain unchanged.
