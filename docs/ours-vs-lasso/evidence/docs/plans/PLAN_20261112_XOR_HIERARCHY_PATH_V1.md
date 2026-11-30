# XOR512: hierarchy plus an increasing RatioNorm penalty

User request: "can we also try hierarchy + increasing penalty? but don't use L1".
Prepared November12,2026. Retain the established local1-2hour envelope. This
authorizes a separate experiment, not reopening or editing any closed study.
Root: `results/studies/xor_hierarchy_path_20261112_v1/`.

## Question and fixed design

Does a predetermined increasing RatioNorm penalty improve final Recall@2 with
the previously tested M10 hierarchy? Separate increasing penalty from a larger
endpoint by including fixed-endpoint controls. M10 retains its prior primary
status. No M search, M1 extension, standalone L1/group-L1 penalty or LassoNet
rerun is included. RatioNorm remains R(z)=||z||1/||z||2 with R(0)=1; using the L1
norm in this ratio is distinct from adding the standalone L1 penalty excluded
by the user. The canonical signed RatioNorm prox remains unchanged.

Use the same two previously observed XOR512 K2 datasets and exact inputs,
feature permutations,720 fit/80 validation/200 test rows, initialization seeds
and epoch minibatch seeds from the November10 hierarchy parent. Freeze its
entire inventory and verify it unchanged before and after execution. Reuse its
four accepted current/M10 C=.01 controls by hash-bound reference. These are
observed datasets and reused evaluations, not fresh independent confirmation.

| Family | C=.01 throughout | C=1 throughout | Increasing C to1 |
|---|---|---|---|
| Current factorized model, final absolute g |2 reused fits|2 new fits|2 new fits|
| Independent theta/direct A with M10 hierarchy, final absolute theta |2 reused fits|2 new fits|2 new fits|

Eight new fits, four reused controls, twelve total evaluations. All receive
2400epochs,batch72,24,000 Adam updates and1,728,000 example presentations;
rho1,lr.001,ReLU32/32,affine/local-square,restored-default-weight initialization.
The base model initialization and all2400 minibatch hashes must match the
preserved parent. Experimental theta/A initialization matches the original
predictor up to the same float32 arithmetic tolerance. Direct coupling remains
max|A_j|<=10|theta_j| with Euclidean projection after each Adam step.

Predetermined ramp, with one C value per epoch:

1. Epochs1-360: C=0. Consensus and hierarchy remain active; this is not
   supervised-only or unconstrained dense pretraining.
2. Epochs361-2160:1800 geometric values from10^-4 to1 inclusive.
3. Epochs2161-2400: C=1.

The timing fractions extend the prior800epoch schedule to2400epochs. Endpoint1
is one order above the earlier ramp endpoint.1, chosen before new outcomes as
a focused stronger-penalty check, not a fitted optimum, ceiling or guarantee of
sparsification. The fixed1 control shares this endpoint. There is no standalone
L1 penalty, additive skip, proximal replacement, masking, reset of weights/
Adam/z/u, z-to-selector overwrite, learning-rate change or outcome-driven
schedule modification. Penalty changes affect the epoch-end RatioNorm prox;
neural training keeps the same consensus term and projection.

Queue the two hierarchy-ramp jobs first, then hierarchy-fixed1, current-ramp,
current-fixed1, both instances per arm. This priority is frozen before outcomes.
Only final declared scores determine Recall@2. Do not select intermediate
epochs, path points, a new readout or hyperparameters using true support.

## Contrasts and limits

Primary contrast: hierarchy-ramp minus hierarchy-fixed1 within each instance.
Also report current-ramp minus current-fixed1; hierarchy-minus-current under
each schedule; each ramp/fixed1 minus its family C=.01 control; and the
difference between the two within-family schedule effects. These give nine
contrasts per instance, eighteen total, plus six arm means.

The within-hierarchy schedule contrast isolates the tested penalty schedule at
equal updates and endpoint. Comparisons to current also change parameterization
and readout; their difference-in-differences is a whole-transfer-by-schedule
effect, not pure hierarchy attribution. Equal updates are not equal FLOPs/time.
Hierarchy results from a different parameterization do not by themselves
explain original LassoNet. No new LassoNet result is produced here.

Top-K recovery is the sole success metric. Preserve nonzero-only selection:
all-zero scores select none and give zero recovery. Exact positive-score ties
retain lower/upper Recall bounds. Show both instance outcomes and means; do
not treat tie-breaking as learned recovery. Incomplete/tied contrasts block
definitive comparisons. Projection counts are intervention checks only.
Two observed datasets and one schedule cannot establish a general law or best
schedule, and do not authorize default promotion or follow-up tuning.

## Implementation, budget and evidence

New experiment-local scheduled worker subclasses the unchanged current and
hierarchy algorithms, changing only C before each epoch-end RatioNorm prox and
recording the full schedule in initial/final snapshots. The original numerical
files and all closed source snapshots remain unchanged. Small temporary
software tests must prove constant-schedule equivalence of history/model/Adam,
CPU/CUDA schedule application, signed prox and dual recurrence, hierarchy
certificates, initialization/minibatch pairing, final-score recovery, artifact
tamper detection, contrast arithmetic and no standalone L1. Full pinned local
preflight must pass with zero skipped checks; freeze source/input/config/runtime/
protocol/parent evidence before one launch. No scientific pilot.

Measured hierarchy continuation cost about12minutes per fit including worker
and independent controller audits. Eight fits plus final checks plausibly fit
about95-110minutes; this is an estimate, not permission to overrun. Reuse the
tested outer process-tree supervisor. Entire startup, training, audits and
reports share7200seconds:6900seconds work; final300seconds reporting/cleanup,
including60seconds cleanup reserve. The owned tree is stopped at7140seconds
if still active. Stop on first failure or deadline; no automatic retry, resume,
extension or fallback to CPU. No computer shutdown or AutoDL rental.

Each new worker retains a full numerical audit. Independently replay each new
fit once before controller acceptance. Subsequent reports verify bound hashes,
identities and saved outcomes without repeating numerical replays. No interim
reports during training. A budget stop must not start an expensive failure
report. Read actively replaced Windows statuses with promptly disposed shared
FileStreams allowing ReadWrite|Delete.

Completion verifies all frozen files and unchanged parent inventory;8 accepted
new identities/4 reused identities; all job/output/report/figure hashes; twelve
report rows,eighteen contrasts,six means;24000updates and2400 paired orders per
fit; complete C sequence and continuous state audits; projection certificates
and samples. Inspect recall and schedule plots. Read-only completion checks in
the current chat stay quiet during healthy progress and report completion or
stoppage once. Do not create a recurring automation for this run. Preserve all
original reports and plots. Execution was continued November14; the study ID
retains the November12 design date.
