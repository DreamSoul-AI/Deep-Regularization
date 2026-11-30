# XOR512: remove local square channels

Authorized November 18: "let's try one without the 平方项". This is a new,
separate paired experiment, not a restart of any completed study.

## Question and scope

Does removing the local square channels improve final Recall@2 in the exact
24,000-update setup whose true-feature ranking drift was just examined?
Run two raw-input fits on the two previously observed XOR512 datasets from
`xor_components_20261109_v1`. Reuse its two accepted `current_affine` results
without modifying any parent file. No fresh-data confirmation is claimed.

Same 720 fit rows, input identities, initialization seeds, sampler seeds,
32–32 ReLU network, batch72, 2,400 epochs, 24,000 Adam updates, C=.01, rho=1,
lr=.001, continuous weights/moments/z/u and canonical signed RatioNorm prox.
Use affine input 2x-1, without the square channel. No standalone L1, hierarchy,
path, new hyperparameter search or LassoNet rerun. The current package numerical
core remains unchanged. Raw uses g=s||W_j||2 instead of the square block's
g=s||W_j||F. This changes representation, parameter count and gate geometry
together; it is not a pure information-only intervention.

Shared initial parameters and the retained linear channel must match exactly;
the removed square weights must be exactly zero. Initial training-set logits
must match with rtol1e-5/atol1e-6, initial effective gates with rtol1e-6/atol1e-7.
Check every epoch's sampler hash against the saved square run. Initial parameter
matching does not require the two different representations to remain numerically
identical during training.

## Outcomes and validity

Only final nonzero-only absolute-gate Recall@2 determines success. Report both
instance outcomes, mean, paired differences and exact-score boundary tie bounds.
Report true-feature rank intervals and score/second-largest-score trajectories
as explanations, with no support-based epoch selection or alternative readout.
There is no guarantee that removing square channels will improve recovery.
The older 120-epoch no-square failure used different parameters; it is background,
not this comparison's control. No default promotion from two observed instances.

## Execution and preservation

Root: `results/studies/xor_raw_20261118_v1`. Freeze the entire parent inventory,
parent freeze/completion/acceptance hashes, identical input files, numerical core,
new sources, this plan, software preflight evidence, exact jobs and readout before
a single launch. Parent freeze is
`b4210308d7a3c078c7f9302f774443ef8a8e158a620b1864419c3c3fccf71e5d`.
Run zero-skip local software preflight first. Small temporary random-data checks
are software verification, not scientific results.

Retain the established two-hour maximum: outer supervisor starts before evidence
auditing, work deadline6,900seconds, owned process-tree stop7,140seconds and final
cleanup inside7,200seconds. No retry, resume, extension, extra fit or automatic
change of parameters. First scientific failure stops and preserves partial
state. Worker and controller audit numerical updates; final verification checks
all frozen files, unchanged parent inventory, two accepted new identities, two
reused identities, artifact/report/figure hashes and all reported outcomes.
Monitor in the current chat until verified completion or a confirmed stop.
