# Fixed square model: broader synthetic evaluation

ID: FIXED-SQUARE-BROAD-20261003-v1. Authorized by the user's request to test
the accepted version beyond 128-dimensional Ring/XOR and compare other methods.
The user's baseline clarification favors reusing published benchmark results.

## Frozen question and scope

Does the October 2 square-selected version transfer to mixed tasks and other
dimensions without further tuning? Evaluate Ring, XOR, Ring+XOR, Ring+XOR+Sum
at p=32,128,512 and n=1000. K=2,2,4,6 respectively. Two fresh instances per
task/dimension, ordinary KFold(6,shuffle=False), fit only the five training
folds: 4*3*2*6=144 selectors. No full-data fit. This is a bounded synthetic
transfer evaluation, not the entire benchmark, real-data evaluation, or a new
hyperparameter search. DAG and other sample sizes are outside this round.

## Fixed method

Use selected trial 8 from square_joint_tuning_20261002_v1/selection.json:
C=0.003171730342473674, rho=0.18857002282120344,
lr=0.0020843627765860726. Use the selected triplet, not the incumbent triplet
still present at the top level of that historical config.json.

Literal float32 [x,x*x], x=2*Xraw-1; no fitted scaling/centering or cross terms.
One signed gate per original feature, g=s*block-Frobenius-norm(W), shared over
the two channels. Ordinary same-seed linear weights, square weights zero, s=1.
32-32 ReLU, batch64, 120 continuous epochs, Adam, warm/WD/dropout0, constant
C/rho/lr. Same frozen canonical signed RatioNorm prox and numeric candidate,
joint-minibatch neural block, no state reset, ES, schedules, z writeback or
adaptive rho. TopK of nonzero |g|, ties by original feature index. No RF refit,
native-network AUC, Top2K, truth-picked checkpoint or test-based choice.
No new baselines are trained or tuned in this round.

## Data and seeds fixed before results

Use the benchmark's original generator formulas, verified against upstream
commit 8bebfde4cf51554393cda904e088e3f64ad3e350. Uniform [0,1] inputs. Mixed
tasks use their own published thresholds; their component distributions are
not identical to the standalone tasks. Each instance is generated independently
at its own p, so dimension comparisons are not a nested-noise intervention.

Task index t=0,1,2,3 follows the order above; dimension index d=0,1,2 follows
32,128,512; instance i=0,1; fold f=0,...,5.
data_seed=103000000+100000*t+10000*d+1000*i;
permutation_seed=403000000+100000*t+10000*d+1000*i+f;
model_seed=303000000+100000*t+10000*d+1000*i+f.
All seeds and input hashes are locked before formal training. Truth is used
only in post-training scoring and passive trace analysis, never passed to
training, initialization, or checkpoint selection. Check no p=128 array overlap
with the preceding HPO development/final arrays. The final epoch is mandatory.

## Published reference comparison

Extract original Git blobs at the pinned upstream commit, not potentially
modified working-tree tables. Include all eleven built-in feature selectors:
RF, LassoNet, mRMR, MI, Relief, FSNet, CAE, TreeSHAP, CancelOut-sigmoid,
CancelOut-softmax and DeepPINK. Use the bestK column for the same task,p,n.
Retain their exact source files, hashes, commit and headers; missing/nonfinite
cells stay missing. Include all chosen cells, not only favorable comparisons.
The ordinary NN has no native selection score and is not substituted by an
arbitrary attribution method in this round.

Paper: https://www.nature.com/articles/s41598-024-82583-5
Its HPO discussion says shared NN settings were chosen across tasks, without
per-task/per-dimension over-tuning; its separate ordinary-NN Optuna study is
not an equal search applied to every selector. RF uses defaults except 500
trees. Our method used 24-trial support-aware synthetic development tuning.
The external methods' exact arrays/seeds and tuning histories are not paired
to ours. Their TopK includes zero/tied scores using NumPy argsort; ours excludes
zeros and has an explicit tie rule. Report number of nonzero gates and boundary
ties. Thus published-reference differences are descriptive, not equal-budget,
paired causal effects, significance tests, or proof of superiority. Do not
claim new independent samples from the six overlapping training folds.

## Predeclared outputs and insight analysis

Report every fold, both instance means, cell mean Recall@K, total true hits,
exact-support count, and instance range. Primary comparison is the complete
12-cell table, not a post-hoc selected aggregate. For mixed tasks also report
hits/2 for each component pair. Save every-epoch gate, z/u, prox center,
certificate, online minibatch BCE, initial/final model and Adam state.

After training, compute initial/final true ranks, first exact epoch, last exact
epoch, ever-exact/final-exact/lost/never-exact and component trajectories.
These measure ranking, not proof that useful information was first learned at
that epoch. Saved checkpoints do not support a causal ADMM claim. Inspect
initial gate magnitudes and lambda/||prox-center||_infinity^2 as a dimension
diagnostic (rescaled prox coefficient, not an isolated causal intervention).
Square-channel energy is a weight statistic, not prediction contribution.
Use historical raw tuning, fixed square and square HPO only with their original
paired identities and limits; no retuning or resurrection of closed failures.

## Execution and audit

Runner and numeric/model sources are snapshotted and hashed. Validate random
non-benchmark fixtures at all three dimensions before formal work: shared
coordinate, zero-square initialization, raw/square initial equivalence,
learnable square channel, deletion identity, finite updates and canonical
certificates. No fixture support scores or seed search. Verify K-general
readout on constructed vectors. One local GPU selector at a time; external
sharing is permitted when at least 2048 MiB is free before launch. Do not
interrupt unrelated jobs. No blanket GPU exclusivity requirement.

Any formal numerical, source, implementation, or infrastructure failure stops
the suite, preserving partial results and failed inputs; no automatic retry,
seed replacement, tolerance relaxation, tuning, budget extension or promotion.
Pause for memory availability is not a performance failure. After all selectors,
independently regenerate inputs, reconstruct Q-based scores and rankings,
validate final epoch, all certificates/center/dual identities/Adam counts and
actual kwargs, verify published-table extraction and unchanged parent payloads.
Completion requires this audit, not only all result.json files.

Output: results/ablation/fixed_square_broad_20261003_v1/.
Runner: experiments/ablation/fixed_square_broad_20261003/run.py.
No changes to main defaults, old locks/results, papers, or historical workbook.
