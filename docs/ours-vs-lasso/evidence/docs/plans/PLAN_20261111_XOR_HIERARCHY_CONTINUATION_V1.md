# XOR512 hierarchy: budget repair and two-fit continuation

Registered November 11, 2026, before the two new outcomes. The user explicitly
requested fixing budget enforcement, finishing the two M=1 runs, preserving the
six completed results, and comparing Recall@2 across all arms.

## Preserved parent and exact scope

Parent: `results/studies/xor_hierarchy_20261110_v1/`, freeze
`abc4257073a8b5d83bf9479a1749ce2c4a3343d33219ba911341ae992d6c3101`.
It stopped at six accepted fits; both M=1 fits were never started. Its original
sources, status, failure record, outputs, report and plot remain unchanged.
The final controller elapsed time was 7,912.14 seconds (131.9 minutes), exceeding
the intended two-hour envelope. This is an enforcement failure, not permission
to describe the parent as completed on time.

New root: `results/studies/xor_hierarchy_20261111_continuation_v1/`.
Exactly two new jobs: `xor512_i1_hierarchy_M1`, `xor512_i2_hierarchy_M1`.
Reuse the six accepted current/uncoupled/M10 results by verified reference;
do not rerun them. Freeze the entire parent file inventory, its acceptance
receipts and numerical-source identity. Verify that inventory before and after
the continuation. Copy the original inputs byte for byte. Keep each original
job dictionary unchanged, including its historical study identifier.

The original [scientific protocol](PLAN_20261110_XOR_HIERARCHY_V1.md) applies:
two XOR512 K=2 datasets, 720 fit rows, affine/local-square inputs, 2,400 epochs,
batch72, 24,000 Adam updates, C=.01, rho=1, lr=.001, continuous weights/moments/z/u.
Keep the same seeds, initialization, all minibatch orders, Euclidean hierarchy
projection, signed RatioNorm and final nonzero-only Top-K readout. Package and
numerical worker files must match the parent byte for byte. Controller,
budget supervision and reporting code have new, disclosed source identities.

## Budget defect and repair

The previous report rebuilt expensive numerical audits for every accepted fit,
repeated those replays after subsequent jobs, and launched another full report
after detecting the budget stop. Those controller operations were outside the
worker timeout. The final six-fit report and failure report caused the overrun.

The new supervisor owns the entire controller/worker/audit/report process tree.
On Windows a non-inheritable kill-on-close Job Object is assigned to a gated
native Python bootstrap before the bootstrap starts the virtual-environment
launcher. All its descendants inherit ownership. This avoids reliance on
`taskkill`, which failed in the local timeout software tests. See the
[Windows Job Object documentation](https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects).
Unix uses an owned process group. Unrelated processes are never targeted.

Retain a maximum 7,200-second local continuation envelope under this new user
authorization; the prior parent overrun is not erased or counted as unused time.
The timer begins before child startup and initial evidence auditing. Training
and numerical audits have a 6,900-second deadline. Reporting and final checks
share the remaining 300 seconds, with the final 60 seconds reserved for cleanup.
The supervisor stops the entire tree at 7,140 seconds if still active, and writes
only small lifecycle records. No heavy failure report runs after timeout. A
bounded job may be stopped at the deadline; no extension, automatic retry or
scientific resume is permitted.

Each new worker retains its original numerical audit. The controller independently
replays each newly completed fit once before acceptance and records a receipt
bound to its completion hash. Reports subsequently verify artifact hashes,
identities, saved scores, initialization and minibatch pairing without repeating
numerical replays. The six accepted parent fits are reused under their original
acceptance receipts and unchanged artifact hashes. No audit tolerances change.

Software checks must exercise timeouts during synthetic audit/report/finalization
phases, descendant termination, successful and failed exits, refusal of automatic
relaunch, cached reporting, six-result preservation, two-job-only continuation,
and rejection of tampered artifacts. Small CPU fixtures are software checks,
not new scientific evidence. Full pinned local preflight must pass with zero skips.
Freeze only afterward, verify runtime and parent evidence, then launch once.

## Analysis and completion

Judge Recall@2 only. Produce eight combined rows, four arm means and all twelve
predeclared paired differences. Keep M10 as the original primary transfer and M1
as the predeclared strength check; never choose a new primary after outcomes.
Compare M1 minus M10, current and uncoupled on each dataset and their mean.
Improvement over the disconnected uncoupled selector alone is insufficient to
claim transfer over the current method. All-zero scores select no features;
positive-score ties retain lower/upper Recall bounds. Report incomplete coverage.

The two datasets were fresh in the parent and are reused here. This continuation
adds no independent instances and cannot establish a universal best M. A tighter
constraint helping, failing or tying on these two instances is the conclusion's
scope. Projection activity is only an intervention check. Equal updates/examples
do not equal FLOPs or wall time, and whole-transfer comparisons change the
parameterization/readout. Preserve the original parent reports and plots.

Completion requires unchanged parent inventory, all new frozen files, both new
acceptance/audit receipts and artifact hashes, paired initializations and all
2,400 order hashes, full 24,000 updates, projection and RatioNorm audits, eight
report rows/twelve contrasts, summary/Markdown/figure hashes, and successful
supervisor exit within its recorded budget. First failure or timeout stops work
and retains evidence. No default promotion or additional runs are authorized.
