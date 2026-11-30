# Explicit continuation of the relationship validation

Date: November 1, 2026. After notification of the stopped run, the user asked
"continue?". This authorizes one scoped continuation of the unfinished work.
It does not reopen other studies or authorize additional configurations.

## Preserved parent and exact remaining scope

The original `relationship_20261101_v1` stopped after 44 accepted fits. Its
45th job, `rel_c0_r1_l2_xor_i1`, failed at epoch72/120 because Windows denied
replacement of `run_status.json` (WinError5). This is a recorded file-publication
failure, not a recorded numerical failure. The handle owner is unknown; a
monitoring read is a possible, unconfirmed contributor. The stopped root,
partial checkpoint, failed temporary file, original sources and reports remain
unchanged. Its completion monitor was removed.

The separate root is `results/studies/relationship_20261101_continuation_v1/`.
Reuse all 44 accepted results from their original paths and original freeze.
Restart the failed fit from its original seed, with the original input and
120-epoch recipe, and execute the 51 unstarted jobs in the original order.
There are 52 new complete-fit attempts, of which one repeats a failed partial
attempt. Do not describe the reused results as new training or confirmation.
No partial checkpoint is resumed and no completed fit is rerun.

Keep the full96-job factorial, all eight input files, seeds, split assignments,
feature permutations, parameters, 168 point forecasts, 406 contrast forecasts,
model nominations and assessment rules exactly as frozen before the first run.
No result-dependent model, parameter, epoch or data changes are permitted.
The worker's original study/config identifiers remain as scientific identities;
the continuation envelope and source manifest identify the new execution.

## Narrow software correction

Keep the numerical worker and every numerical package source byte-identical.
The sole allowed package change is the JSON publication routine: on Windows
replacement errors5/32/33, retry replacing the same already-written, flushed
temporary file, at most six attempts with delays0.05/0.1/0.2/0.4/0.8seconds
(1.55seconds total waiting). Do not repeat serialization, training updates or
random draws. Other errors propagate immediately. Exhaustion preserves the
temporary file and stops the scientific job. This is an I/O operation retry,
not permission for automatic scientific retries.

The changed publisher changes the recorded package/source and training hashes.
Disclose that difference; do not claim byte-identical whole-package identity.
Compare all original initialization proof fields with each dataset's first
accepted parent fit. Guard numerical equivalence with source hashes and an
AST check that the runner differs only in its JSON writer and time import.
Use software fault-injection tests and a successful local preflight before
freezing or launching the continuation.

## Budget, provenance and reporting

The original controller consumed1905.4219999997877seconds. Keep the original
7200-second aggregate runtime target, leaving5294.578000000212seconds
(about88.2minutes) for this controller, including its startup evidence audit.
Check this allowance between jobs with the original60-second reserve. One
active bounded120-epoch fit may finish beyond the between-job target.
Preparation/testing time and the user decision interval are not training time.
Expected remaining runtime from accepted job timings is roughly35-45minutes,
but actual runtime and audit overhead govern the stop rule.

Before launch, bind the entire stopped parent's file inventory and hashes,
verify all44 acceptance receipts/payloads and freeze the copied scientific
inputs, new source snapshot, preflight proof and continuation declaration.
Keep reused receipts at the parent root. New receipts belong only to the new
root/freeze. Check both source roots and all96 job identities when reporting;
recheck the complete parent inventory at controller entry and exit. Never
write through links or otherwise change the parent. Register the new freeze
and launch once, checking that no parent/controller worker is still alive.

Report Top-K Recall@2 only, separately for old/fresh cohorts and each task,
with frozen nominee/full3D, product, product+lr, additive/pairwise quadratic,
mean and zero comparisons, paired individual effects, ties and missingness.
All prior interpretation limits remain: two fresh instances per task, no
general law or default promotion. A continuation does not reset prospective
predictions or turn already observed outcomes into fresh forecasts.

Stop on the first new software/numerical/resource failure or exhausted budget.
No further scientific retry, resume, extension or refit is authorized. Use a
completion-only read-only monitor; open active status files with Windows
read/write/delete sharing to avoid obstructing atomic replacement. On verified
completion or confirmed stoppage, notify once and remove that monitor.
