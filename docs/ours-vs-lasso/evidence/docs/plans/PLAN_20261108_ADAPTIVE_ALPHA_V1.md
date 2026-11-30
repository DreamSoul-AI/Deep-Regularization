# Fixed-rho adaptive-alpha comparison

Authorized November 8, 2026: implement and test m=K, 2K, 4K against fixed C on Ring/XOR, Recall@K only, local 1-2 hour budget. Study: `results/studies/adaptive_alpha_20261108_v1`.

## Frozen design

Sixteen new fits: four arms x Ring/XOR x two fresh independent datasets per task. p128, n1000, one stratified 800/200 split; K=2. All arms share inputs, initialization and minibatch RNG sequence within each dataset. Data/init/permutation/split seed namespaces are 2026110800/2126110800/2226110800/2426110800 plus task_index*1000+instance*10. Reject prior seed/raw-array collisions before freezing. No outcome-dependent seeds or replacements.

Hold rho=1 and learning rate=0.001 for every arm. Fixed baseline C=0.01: the central triple of the earlier coarse grid, not retrospectively selected as best per task. Adaptive targets are 2,4,8. Each uses the rank-gap seed, canonical candidate comparison, at most twelve bisections and the conservative closest-sampled-larger-support fallback from the November 7 derivation. Same support tolerance 1e-7, solver tolerances, signed prox, 120 epochs, continuous Adam, square representation, ReLU, hidden widths32/32, batch64. No warmup, masks, gate overwrite, early stopping, or support-dependent tuning.

Use the current package initialization, which restores the original same-seed raw Linear draw before column normalization (`apply_default_weight`); this differs from earlier unit-column starts. Measure the fixed-C baseline afresh. The four-arm comparison is paired internally; no historical result is substituted. The adaptive algorithm has its own identity and experiment-local class; the reusable fixed-C algorithm remains unchanged. The saved shared base configuration is used for neural settings, and `actual_algorithm` records the real policy.

## Measurement and evidence

Evaluate final Recall@2 from abs(effective_gate), with original-ID tie rule and exact-score recovery bounds. Read true support only for final evaluation. No native prediction or downstream RF comparisons. Report all16 outcomes, both per-task instances, and paired differences of each adaptive arm against baseline. Two instances per task support limited replication, not a best universal multiplier or general recovery claim. Ties/incomplete pairs block definitive rankings; failures have no assigned recovery score.

Record each searched alpha/count, fallback, C_t, actual rho and g/z/u/center every epoch as implementation diagnostics only. Save initial/final model, optimizer, RNG and auxiliary state; verify neural step counts, gate geometry, dual recurrence, replay the chosen prox, and verify initial model/minibatch pairing. Numerical certification is a floating KKT/candidate check, not a rigorous global certificate.

## Execution

Full software preflight must pass with zero skips. Freeze source, protocol, inputs, runtime and test evidence before one launch. Register freeze in EXPERIMENT_MANIFEST. Serial CUDA jobs, at least2048MiB free; no cloud rental or OS shutdown. Training/worker audit deadline is6900seconds from controller start, leaving300seconds within7200seconds for terminal verification/reporting. No new job in the last60seconds of training allocation. Worker checks between epochs; controller enforces the deadline on its own child process tree. Preserve a partial worker if stopped; no automatic scientific retry/resume/extension. First numerical/software/resource failure stops the queue.

Reports and plots summarize Recall@2 only. Completion requires all16 accepted identities and artifact hashes, source/input freeze verification, pairing checks and report-to-result agreement. A read-only completion monitor may report completion or failure once. Do not modify frozen evidence after launch.
