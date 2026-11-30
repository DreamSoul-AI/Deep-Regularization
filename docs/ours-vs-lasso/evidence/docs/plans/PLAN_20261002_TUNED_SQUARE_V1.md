# Tuned raw + literal square diagnostic, 2026-10-02

User authorization: preserve the completed tuning result and try adding square.
This is a new isolated diagnostic; TOPK-JOINT-TUNING-20261001-v1 stays closed.

## Frozen contrast

Reuse the selected raw arm's 24 final folds as comparator; train only 24 new
square selectors, serially on the same GPU. Ring seeds 20261111/20261211 and
XOR seeds 20261112/20261212, six ordinary unshuffled folds each. Exact arrays,
splits, permutations, model seeds and initial RNG states come from the October 1
input manifest. Each selector fits only its five training folds. These instances
have already been observed: this follow-up is paired diagnostic evidence, not a
new independent confirmation. No development search or additional instances.

For the already rescaled x=2*Xraw-1, add the literal float32 x*x channel for
every feature. No centering, fitted square scaling, cross-products, or separate
polynomial gates. The first-layer block is W[h,j,c], c in {linear,square};
one effective coordinate g_j=s_j*||W[:,j,:]||_F per original feature. Top2 uses
nonzero |g| with original-index tie breaking. This expands the predictor class
and changes block geometry; it is not just a training trick and not the full
legacy polynomial recipe.

Ordinary same-seed linear weights, biases, raw gates s=1 and downstream weights
are copied by the same initialization rule; new square weights start at zero.
Random-number states match raw. Initial function/gates must agree within
float32 tolerance (report differences; block reductions can use different
kernels). Square weights remain trainable. Both hidden activations stay ReLU.

C=0.0030059688285705654, rho=0.29101509506398,
lr=0.0010856976935865845, batch64, 32-32 ReLU, 120 continuous ADMM epochs,
warm=WD=dropout=0. Same RatioNorm, canonical signed prox, z=g, scalar C,
Adam defaults, update order and final readout. No early stopping, schedules,
restarts, gate writeback, RF, native-network AUC, Top4, or retuning.

## Preservation, checks and stopping

Before execution freeze source/config/protocol and all October 1 file hashes
(excluding disposable pyc caches); copy exact inputs and selected-arm artifacts.
Check old hashes again at closeout. Preserve historical outputs and defaults.
Random-data fixture verifies initial state/RNG/function pairing, shared-gate
deletion, learned square gradients, direct forward equivalence and three
canonical ADMM updates before any benchmark training. Frozen runtime sources
are reused with a local ReLU forward override of the parent-block class.

Each selector records initial/final model and optimizer states, every epoch's
g/z/u, prox calls/certificates, input/initialization identity and resolved kwargs.
Audit independent block-column Top2, initial pairing, input transform, all
120 canonical certificates, scalar C/rho, dual updates and Adam step counts.
One failure stops the run, preserving partial outputs, without numeric tolerance
waivers, seed replacement or automatic retry.

Report every fold and instance plus task-level hits/24 and exact folds/12;
paired gains/ties/losses and macro Recall@2. No significance claim from treating
six overlapping folds as independent instances. A gain supports this exact
fixed-parameter square intervention only, not ADMM necessity, global minimum,
optimized-square superiority, or feature recovery on arbitrary distributions.
No automatic expansion, default promotion, paper rewrite or main-xlsx update.
