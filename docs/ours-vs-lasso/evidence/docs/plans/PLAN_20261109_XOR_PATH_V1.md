# XOR512: duration and predetermined C schedule

Authorized November9,2026: retain the baseline explanation, tackle higher-dimensional XOR, and keep the next local experiment within1-2hours. Separate root `results/studies/xor_path_20261109_v1/`. This plan does not reopen any closed study.

## Question and prior evidence

The current rho1,C.01,lr.001 reference failed to recover either XOR512 feature on both fresh harder-study instances. Adaptive m=K/2K/4K all became the same alpha0 policy. Fixing that support fallback alone does not establish a feature-ranking benefit.

The completed October29 standardized LassoNet reference achieved100% Recall@2 at p512 with additive skip prediction on and off, two instances each, retaining hierarchy and its full regularization path. Earlier R63 showed first exact instantaneous rankings after2365-8822 updates, while its full path used about71000 updates. These historical observations motivate a bounded longer-training check; they do not establish a transferable recovery law. The new800-epoch current arms use9600 updates. LassoNet's completed path remains a positive whole-pipeline reference with different compute and readout.

## Frozen prospective design:10 jobs

Two fresh independent XOR datasets, n1000,p512,K2. Same original XOR generator and provenance as prior scopes. Each has one stratified outer800/200 split and10% inner validation: **720 fit /80 validation /200 test**. All arms use exactly the same rows and feature permutation within each instance. Compared with the November9 harder study, the fit count changes from800 to720 to share LassoNet's explicit validation split; do not substitute its old baseline. Current-method inputs remain affine2X-1 plus local squares; LassoNet uses train-fit z-scoring as in the successful reference.

| Arm | Epochs / current-method updates | Predetermined C |
|---|---|---|
| baseline_120 |120 /1440|0.01 throughout|
| fixed_01_800 |800 /9600|0.01 throughout|
| fixed_10_800 |800 /9600|0.1 throughout|
| ramp_800 |800 /9600|0 for epochs1-120;600 log-spaced values from0.0001 to0.1 in epochs121-720;0.1 for epochs721-800|
| lassonet |Full bounded reference path; actual updates reported|Official L1 hierarchy/path; no RatioNorm substitution|

All current arms hold rho1,lr.001,batch64,square32/32 ReLU and restored-default-weight initialization. Pair initialization and minibatch RNG; continuous Adam/z/u, no resets, gate overwrite, masks or early stopping. The zero-ratio warmup still has the neural consensus penalty and is not BCE-only pretraining. The ramp is an experiment-local scheduled-C algorithm, not a claim to reproduce LassoNet's full sparsification mechanism. Its positive endpoint0.1 is the predeclared upper coarse-grid level, not a tuned optimum. No outcome-driven schedule edits.

Primary paired contrasts: fixed_01_800 minus baseline_120 (duration); fixed_10_800 minus fixed_01_800 (strength); ramp_800 minus fixed_10_800 (schedule at equal duration and endpoint); ramp_800 minus fixed_01_800 (combined recipe). LassoNet minus baseline is a whole-pipeline reference only: preprocessing, optimizer, architecture, readout and compute differ. The three long current arms have equal update counts and sampler sequences. The C.01 long run must exactly reproduce the short baseline's first120 logged updates. Each dataset counts once regardless of prefixes or multiple arms.

LassoNet uses frozen0.0.20,32/32,30/30 max epochs per path point,patience10/10,lambda_start3.2768,M10,path_multiplier1.02,dense Adam.001,sparse SGD.001 momentum.9,1000 sparse-point cap, deterministic CPU, additive skip on and the same documented zero-norm radial adapter. Ordinary columns retain official prox. Record adapter activations; no numerical changes or retries. Keep first-removal-lambda Top2 ranking. Existing native-prediction diagnostics in the reference wrapper are not objectives or tie-breakers; no RF evaluation.

Seed bases for data/init/permutation/split/validation are2056110900/2156110900/2256110900/2456110900/2556110900 plus10*instance, instances1/2. Reject any overlap with prior manifests or raw-array identity before freezing. Queue both short baselines, both references, both C.01 long runs, both C.1 long runs, then both ramps. No performance-dependent reordering, omissions or added jobs.

## Assessment and budget

Only final Recall@2 and declared exact-score tie bounds determine success. No intermediate truth-selected epoch, hyperparameter choice, or seed replacement. Report both independent-instance outcomes and paired differences; improvement on both instances is limited replication, not a general high-dimensional result. A failed/unfinished path has no recovery score. Do not promote any default from this round. More training is explicitly a resource intervention, not a matched-duration comparison to the short baseline.

Measured prior p512 fixed-C jobs took about55seconds per120epochs including startup/audit; successful CPU LassoNet paths took228-231seconds. Eight current fits total5040epochs plus two reference paths plausibly fit the1-2hour cap; these are estimates, not permission to exceed it. Training/worker-audit deadline6900seconds from launch,300seconds reporting reserve within7200. Do not start a job in the last60seconds of training allocation; the controller bounds its own child tree. First software/numerical/resource/path-budget failure stops with all evidence retained. No automatic scientific retry/resume/extension.

Full local preflight with zero skips, source/config/input/runtime and reference-package freeze, manifest registration and a single launch are required. Completion verifies all10 accepted identities, job hashes, original-score recovery and ties, initialization/update pairing, exact baseline prefix, all C values,10 report rows,10 paired differences,five means,and both figures. Keep original reports/plots unchanged. A read-only completion monitor stays quiet during healthy progress and reports verified completion or stoppage once, then is removed.
