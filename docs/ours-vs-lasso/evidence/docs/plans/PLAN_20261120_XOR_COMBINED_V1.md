# XOR512: combine optimizer policy and minibatch feedback

Authorized November20,2026: "test both changes together with another2-hour
budget. Keep RatioNorm without L1 and compare Recall@2 against the saved controls."

## Question and scope

Complete the2×2 factorial from the closed November19 study. Its two individual
interventions and the original baseline each scored0% Recall@2 on both observed
datasets. A failed individual transfer does not exclude a useful interaction.

New root: `results/studies/xor_combined_20261120_v1`.
Parent: `results/studies/xor_update_20261119_v1`, freeze
`308500c5a244efbd6f51eee53ec78dc4f3d63070118e13575132f809332b7d6a`.
Preserve the entire parent and its already preserved component-study grandparent.

| Arm | Neural optimizer | RatioNorm prox/dual timing | Fits |
|---|---|---|---:|
| A baseline | Adam | Every10 minibatches | 2 reused |
| B optimizer | Adam300 updates, then SGD momentum.9 | Every10 minibatches | 2 reused |
| C feedback | Adam | Every minibatch | 2 reused |
| D combined | Adam300 updates, then SGD momentum.9 | Every minibatch | **2 new** |

Exactly two new fits, one per previously observed XOR512 dataset. Both start
from the original random initialization, not the parent's trained checkpoint.
The combined arm's first300 updates must exactly match its saved feedback-only
control. At update301, switch to fresh SGD momentum while preserving all model
weights,z and u. Thereafter momentum continues; no further resets.

All arms retain720 fit rows,batch72,2400epochs/24,000 neural updates,
affine/local-square32–32 ReLU,matched initial weights and actual minibatches,
C=.01,rho=1,lr=.001,and final nonzero-only |g| Recall@2. The combined worker
already supports both flags; reuse it **byte-identically**, together with the
canonical package/solver. Only study orchestration/reporting and tests are new.
No standalone L1/group-L1, additive skip, hierarchy, C schedule, new dataset,
checkpoint selection, extra fit or package-default change is part of this scope.

## Outcomes and interpretation

Report all four arms' per-instance Recall@2, mean and exact-score tie bounds.
Primary transfer contrast: D−A. Also report D−B, D−C and the preserved B−A,C−A
contrasts. Interaction per dataset is D−B−C+A, with conservative tie bounds.
Eight report rows,ten paired contrasts,two interactions,four means.

An observed-data candidate reaches unambiguous Recall@2=1 on both datasets.
Less than this is not achieving the target. No universal mechanism or default
claim follows from two previously observed datasets. Fresh-data confirmation
would require a separate scope; this study does not silently launch it.

The saved successful LassoNet reference remains contextual evidence:100% on
both datasets at the same24,000 neural updates, with different architecture,
objective and first-removal readout. Equal updates/examples are not equal FLOPs
or wall time. Faster split ADMM feedback is not an exact LassoNet joint prox.

## Runtime, freezing and verification

The previous feedback-only fits took1401.5 and1377.6seconds, including worker
audit. Budget about45–50minutes for the pair plus controller/report checks,
under a new hard7200second envelope from launch. Existing outer supervisor:
6900seconds work,7140seconds owned-tree stop,60seconds cleanup reserve;
startup,training,audits and reports all count. Software preparation/preflight
precedes scientific launch. No retry,resume,extension or additional fits.
Monitor to verified completion or confirmed stoppage in this chat, not an automation.

Freeze exact jobs,inputs,source snapshots,protocol,runtime,preflight proof and
the complete parent inventory before one launch. Parent verification includes
its preserved304-file component-study inventory and six accepted controls.
Record runtime differences explicitly; use the same pinned numerical packages.

New software checks cover both flags together on CPU/CUDA, exact feedback-only
prefix,weight/z/u continuity,SGD state,24,000 neural and24,000 feedback counters,
small-case full solver replay,parent preservation,and rejection of a corrupted
feedback timestamp. Check factorial subtraction and tie intervals separately.
Run the complete current software preflight with zero skips before freezing.

For each scientific fit, save every g/z/u/center and online canonical solver
certificate. Verify all dual recurrences and certificates; independently replay
129 predeclared evenly spaced proximal updates including endpoints. Reuse this
worker audit after hashing rather than repeating all numerical solves. Confirm
initialization and all2400 actual minibatch-order hashes,optimizer transition,
final scores and Recall@2. Verify every job/report/figure hash,all accepted
identities,eight rows,ten contrasts,two interactions and19,200 saved-epoch
trajectory rows. Inspect Recall/rank/score-ratio plots. Preserve all original
reports/plots; rank and score curves remain diagnostics only.
