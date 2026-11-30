# ADMM-L1 stability repair: fixed paired follow-up

User authorization: November30, explicitly diagnose/fix ADMM stability and run
another ADMM-L1 comparison. The November29 pilot remains closed and unchanged.

## Question and evidence

The previous copy-Z first-removal ranking has 0–100% Recall@2 tie bounds on both
observed XOR512 inputs.463/462 features tie highest. Final B-Z residual360.897
is61.8% of the larger parameter norm. The flat-loss scalar Z=0 branch has a
spectral radius1.215389 with momentum.9 and q=lr*rho=1/3. This is an analytic
warning, not unique attribution of the full neural trajectory.

Remove regularized-phase primal SGD momentum, from.9 to0. The same scalar
branch then has radius sqrt(2/3)=.816497. Validate the recurrence using actual
SGD and split updates on a deterministic scalar software fixture, and verify
the three-constraint gradient's descent inequality on random finite tensors.
These checks establish the fix to the identified local instability, not global
neural convergence or recovery. No scientific fitting or search chooses it.

## Frozen comparison

- Exactly two new fits, one per existing XOR512 input. Train anew with original
  seeds261129101/102,sampler261129201/202. Reuse four verified November29 controls:
  two native LassoNet and two original momentum-ADMM-L1 fits. Mark reuse explicitly.
- Keep common300-update dense Adam prefix,24,000total updates,batch72,raw zscore,
  official32–32,two-logit LassoNet,M10,lr.001,rho333.3333333333333,395lambda values
  3.2768*1.02^j with60updates per point. Dense hierarchy projection and optimizer
  switching point unchanged. Keep all three copy/dual recurrences unchanged.
- Only regularized SGD momentum becomes0; optimizer starts fresh at the same
  switch. Do not overwrite actual B/W with auxiliary copies or add hard deletion.
- Primary Recall@2 remains first-removal on Z (ADMM), B (native). Retain exact
  tie bounds. Norm scores and consensus/hierarchy diagnostics remain secondary.
  Never change readout after outcomes or tune on true support. Compare the repaired
  arm to both corresponding saved controls; old ties require difference intervals.
- No PQI,parameter sweep,extra seeds,downstream refit,retry,extension or defaults.
  This is development on observed inputs, not fresh confirmation.

## Execution and audit

Full all-pass zero-skip preflight and random-label full-width timing precede
freeze. New root `results/studies/candidate4_stability_20261130_v1`. Preserve
the entire November29 parent inventory and frozen original sources. Freeze new
source/config,input identities,preflight/timing,control summaries and protocol.
One7200-second outer supervisor covers training,audits and reports;6900work,
7140owned-tree stop,60cleanup. No changes to old numerical sources/package.
Verify exact initialization,dense prefix and minibatches against both saved arms;
check final optimizer has zero momentum and no momentum buffers. Save and replay
129 predetermined full copy/prox/dual updates per new fit,all24,000diagnostics and
2,400epoch norm rows. Independently verify hashes,readouts and parent preservation.

## Delivery

Concise Chinese report: main Recall@2 table first,what changed,paired input results,
diagnostics,limits and next question. Put the research-facing index and portable
evidence under `docs/ours-vs-lasso/`; keep frozen studies at their original paths.
Sync reviewed code and lightweight evidence to current remote dev-derived work,
without importing unrelated local edits or large checkpoints. LassoFlexNet source
audit is a separate baseline-integration task; it does not change this comparison.
