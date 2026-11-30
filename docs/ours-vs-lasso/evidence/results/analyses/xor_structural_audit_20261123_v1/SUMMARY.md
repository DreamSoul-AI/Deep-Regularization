# November 23 structural study: stopped-run audit

The planned 50-fit comparison stopped at **14 accepted fits** on November 23
at 17:31 Asia/Shanghai. The fifteenth fit, `xor512_i1_O_independent`, completed
all 24,000 updates and its worker audit, but failed the controller's
initialization comparison. The other **35 fits never started**. Neither the
L1 diagnostic nor the progressive comparisons have run yet.

The stopped study and all 352 files in its recorded inventory remain unchanged.
This analysis is separate from the frozen study; it does not issue a new
acceptance receipt, resume training, or replace its failure record.

## What failed, and what is fixed

The independent selector is initialized from the native model's effective
gate, `theta = norm(W_j) * s_j`. Training computes this vector on CUDA. The
controller reconstructed it on the CPU and required exact equality. Different
floating-point reduction order changed 196 of 512 entries, with a maximum
absolute difference of **2.9802322387695312e-08**.

Recomputing the same expression from the saved native initialization on the
recorded training device reproduces the saved selector **bit for bit**. The
live validator now uses that device and the recipient's raw/square tensor
layout. It still requires exact equality: no tolerance was widened. The worker,
training updates, models, seeds, data, metrics and frozen sources were not changed.

All **15 targeted software tests passed**, with zero skips. The regression
checks cover both CPU and CUDA, both declared seeds, full 512-feature width,
and every current-method variant's initialization. Deliberately changing one
selector value by one representable float is still rejected. Random-input
short-run artifact tests also passed; these are software tests, not new
scientific fits.

Read-only verification checked all 104 frozen files, all 14 original accepted
identities and job artifacts, and the saved partial report. With only the
corrected initialization function substituted in memory, the fifteenth fit
passes its complete job validation and the prescribed independent prox replay.
It remains **worker-complete, not accepted by the original controller**. It is
eligible for review in a separately registered continuation without retraining.

## Accepted results so far — Recall@2 only

| Direction | Arm | Instance 1 | Instance 2 | Interpretation |
|---|---|---:|---:|---|
| LassoNet control | Native | 100% | 100% | Successful recipient reference |
| LassoNet → ours | Add local square channels | 0% | 0% | Recovery lost in both paired instances |
| LassoNet → ours | Remove predictive skip | 100% | 100% | Skip removal did not reduce recovery here |
| LassoNet → ours | Remove hierarchy | 0–100% | 0–100% | Exact-score ties; recovery is not identified |
| Our control | Native RatioNorm | 0% | 0% | No recovered true features |
| Ours → LassoNet | Remove local square channels | 0% | 0% | Removal alone did not rescue ours |
| Ours → LassoNet | Add predictive skip | 0% | 0% | Addition alone did not rescue ours |

LassoNet uses its predeclared first-removal score; our method uses final
nonzero gate magnitude. These primary readouts remain separate. The nominal
100% value of the no-hierarchy arm is not evidence of recovery: its tie bounds
span the entire 0–100% range. The no-skip numerical guard activated 21,867 and
22,033 times respectively; these counts are implementation diagnostics.

Adding square channels harms this controlled LassoNet configuration, but
removing them alone does not fix our model. This is evidence of a conditional
effect, not a complete explanation of the performance gap. The unfinished
penalty, delivery, coupling and progressive comparisons cannot be inferred
from these results. There are only two previously observed inputs and one new
training seed per input; no general law or default is established.

## Preserved execution boundary

The supervisor exited with code 1 after **6,921.031 seconds (115.4 minutes)**.
The original absolute 12-hour deadline was November 24 at **03:36:04** local.
No automatic retry, new acceptance, extension, or additional scientific fit was
performed. The proposed factorization-only supplement was not launched.

A continuation would preserve the 14 accepted fits and the independently
revalidated fifteenth fit, then train only the 35 unstarted identities with the
same numerical worker and fixed design. It would need a separate execution
record and could not silently reset the original deadline. The stopped study
is not marked complete.

Evidence: [machine-readable audit](audit.json),
[unchanged parent inventory](parent_inventory.json),
[original partial report](../../studies/xor_structural_20261123_v1/SUMMARY.md),
[original protocol](../../../docs/plans/PLAN_20261123_XOR_STRUCTURAL_PROGRESSIVE_V1.md),
[targeted software verification](software_verification.json), and
[validation-only patch](validation_fix.diff).
