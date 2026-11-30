# Harder-task fixed-rho alpha comparison

Authorized November9,2026: try other tasks and higher dimensions to distinguish the m settings; user retained the local1-2hour budget. New root `results/studies/harder_alpha_20261109_v1/`. Previous studies remain closed.

## Rationale and saved-state screen

Alpha0 tied fixed C on the previous easy p128 tasks; it was not selected for superior Recall@K. Its fallback retained all128 entries. A read-only screen of the historical fixed-square broad study checked5,760 p512 epoch centers against saved audit hashes. The sufficient exclusion bound does not rule out small supports at many later centers. Replaying the unchanged controller on the two instance/fold0 final centers of Ring+XOR+Sum512 gives exact supports6,12,24 for m=K/2K/4K. Ring, XOR and Ring+XOR final centers often return larger supports with positive alpha. These are historical fixed-C trajectories at different rho/lr, not predictions for new adaptive trajectories. Six folds per instance overlap.

## Frozen prospective scope:40 fits

| Task | p | K | Adaptive targets |
|---|---:|---:|---|
| XOR |512|2|2,4,8|
| Ring+XOR |512|4|4,8,16|
| Ring+XOR+Sum |512|6|6,12,24|
| Ring+XOR+Sum |1024|6|6,12,24|

Two fresh independent datasets per cell, each with n1000 and a single stratified800/200 split. Five arms share each input, initialization, and minibatch RNG sequence: fixed C=.01; explicit alpha0 (C=0); unchanged adaptive m=K,2K,4K. Hold rho=1 and lr=.001. The zero control retains the within-neural-block consensus penalty and is not ordinary BCE-only training. The experiment-local envelope explicitly allows this declared zero-C control; public package configuration defaults are unchanged.

Use current restored-default-weight initialization, square channels,32/32 ReLU, batch64,120epochs, continuous Adam/z/u. No gate overwrite, mask, warmup, checkpoint selection or target-support-driven training changes. The adaptive rule, twelve refinements, solver tolerances, and weakest-penalty fallback stay byte-identical to the November8 frozen study. If it collapses again, report the collapse, not successful m control. Never use higher support attainment as a success metric or Recall tie-breaker.

Data/init/permutation/split seed namespaces2036110900/2136110900/2236110900/2436110900 plus cell_index*1000+instance*10. Reject prior seed/raw identity collisions before freezing. The initial preparation caught a collision in the earlier proposed namespace before any training or freeze; its two unused input files and evidence are preserved under `.runtime/harder_alpha_20261109/preparation_attempt_v1/`. No outcomes were generated or inspected when choosing the corrected disjoint namespace. Queue instance1's four cells, then instance2's; within each cell fixed C,alpha0,mK,m2K,m4K. No outcome-dependent reorder or extra fits.

The XOR and mixed-label equations exactly match the preserved upstream generator SHA256 `d50d1c19b73fba0626cce66a56a4de0a84c45ad65b4407a933cee2427bb01022`. Mixed Ring/XOR thresholds differ from standalone tasks. The Sum component includes the original independent Gaussian noise. Original support IDs are0..K-1 before feature permutation. Verify generation equivalence with the frozen reference and preserve GPL provenance. No historical arrays/results are reused as new evidence.

## Assessment

Only final Recall@K from abs(effective_gate), exact-score bounds and original-ID tie rule. True support does not enter the controller. Save all per-instance outcomes and paired differences versus both fixed-C and alpha0 controls. Per-cell means require both instances; no universal best-alpha or best-m claim. An overall macro, if shown, weights the four task/dimension cells equally and is secondary to their individual results. With only two independent instances per cell, differences are descriptive.

Save alpha traces, actual auxiliary support and trajectory hashes as intervention-validity evidence. Report how many epochs attained the declared m or fell back to zero. Identical trajectories across m arms block attributing a recovery result to distinct support targets. A Recall ceiling likewise cannot establish an advantage. Do not modify the policy after seeing results.

## Runtime, freeze and failure rules

Full local software preflight must pass with zero skips. Freeze protocol/source/config/data/runtime/test evidence and the saved-state screen before launching once; register the freeze. Previous adaptive source snapshot and outputs remain unchanged. Serial CUDA jobs, at least2048MiB free, external sharing allowed. No cloud or OS shutdown.

Training and worker-audit deadline6900seconds from controller start;300seconds reserved for report/verification within7200seconds. Do not launch in the last60seconds of training allocation. Worker checks between epochs; controller enforces its child-process deadline. First numerical/software/resource failure stops; retain partial evidence, no automatic retry/resume/extension. Incomplete cells have no primary paired conclusion. Completion requires all40 accepted identities, pairing checks, frozen/artifact hashes and report agreement. A read-only monitor reports verified completion or stoppage once.
