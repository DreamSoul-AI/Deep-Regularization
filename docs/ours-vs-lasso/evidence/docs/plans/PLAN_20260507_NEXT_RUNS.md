# Next Runs Plan

Date: 2026-05-07

Status: executed on 2026-05-07. This file now records both the original plan and
the outcome.

Reference table: `results/main/20260505_comprehensive.xlsx`. Run numbers below
refer to the first column in that workbook.

## Purpose

Run two controlled follow-ups:

1. RatioNorm dimension-coefficient test from the PQ-index formula.
2. WeightNorm `C` grid to see whether the Ring failure changes under different
   sparse-penalty strength.

The rule for both experiments is strict: change only the declared axis. Do not
change datasets, folds, seeds, model family, score/readout, rho, pruning,
adaptive settings, warmup, reweighting, or output interpretation.

## Fixed Global Settings

Unless a row says otherwise, inherit:

- datasets: `xor`, `ring`, `ring+xor`, `ring+xor+sum`
- `n_samples=1000`
- `n_features=128`
- `folds=6`
- `seed=42`
- `rho_init=200.0`
- `adaptive_rho=False`
- `auto_scale_C=False`
- `adaptive_C=False`
- `use_admm=True`
- `use_ratio_norm=True`
- `ratio_norm_update=formula_z_den`
- `prune_mode=none`
- `soft_prune_update=disabled_by_prune_mode_none`
- `reweight=False`
- `warmup_per_phase=True`
- `epochs_per_phase=50`
- `warmup_epochs=20`
- `lr=0.005`
- `dropout=0.043`
- `feat_drop=0.0`

Do not run Ring-only pilots unless the user explicitly approves; that would
change dataset scope and would not be a strict controlled run.

## Experiment A: RatioNorm PQI Coefficient

Question: does adding the dimension coefficient from PQ-index Eq. 1 in front of
the RatioNorm term change the run 8 and run 9/10/11 behavior?

PQ-index source to verify before coding: Diao et al., "Pruning Deep Neural
Networks from a Sparsity Perspective", arXiv:2302.05601. Eq. 1 defines the
coefficient as:

```text
kappa_d = d^(1/q - 1/p)
```

Therefore, for the current RatioNorm choice `p=1`, `q=2`, the coefficient is
`kappa_d = d^(-1/2)`, not raw `d`. Do not implement this as multiplication by
`d` unless the user explicitly changes the instruction.

### Implementation Boundary

Add a narrowly scoped option, default off:

```text
ratio_norm_dim_scale = none | pqi
ratio_norm_p = 1
ratio_norm_q = 2
```

When `ratio_norm_dim_scale=pqi`, multiply the RatioNorm proximal coefficient by
`kappa_d = d_active^(1/q - 1/p)`.

`d_active` must be the dimension of the vector being regularized in that ADMM
constraint:

- run 8 base: expanded poly2 gate/constraint dimension, `d_active=8384`
- runs 9/10/11 base: expanded poly2 `z = A*g` constraint dimension,
  `d_active=8384`

Metadata must record:

- `ratio_norm_dim_scale`
- `ratio_norm_p`
- `ratio_norm_q`
- `ratio_norm_d_active`
- `ratio_norm_coeff`

### Base Runs

| New ID | Base xlsx run | Base result file | Script | Only change |
|---|---:|---|---|---|
| `RND-RUN8-PQI-D` | 8 | `results/ablation/multiphase_fixed_c_rho_poly2_only_m128_full_20260505_140207.json` | `experiments/ablation/run_multiphase_fixed_c_rho_poly2_only_m128.py` | add `ratio_norm_dim_scale=pqi` |
| `RND-RUN9-11-PQI-D` | 9/10/11 | `results/ablation/multiphase_fixed_c_rho_poly2_weightnormA_legacy_m128_full_20260505_165033.json` | `experiments/ablation/run_multiphase_fixed_c_rho_poly2_weightnormA_m128.py` | add `ratio_norm_dim_scale=pqi` |

### Command Templates

These commands assume the CLI flag has been implemented.

```powershell
python experiments/ablation/run_multiphase_fixed_c_rho_poly2_only_m128.py `
  --c-schedule 0.1,0.2,0.5,1.0,2.0 `
  --ratio-norm-dim-scale pqi `
  --ratio-norm-p 1 `
  --ratio-norm-q 2 `
  --tag multiphase_fixed_c_rho_poly2_only_m128_pqi_d_full
```

```powershell
python experiments/ablation/run_multiphase_fixed_c_rho_poly2_weightnormA_m128.py `
  --c-schedule 0.1,0.2,0.5,1.0,2.0 `
  --ratio-norm-dim-scale pqi `
  --ratio-norm-p 1 `
  --ratio-norm-q 2 `
  --tag multiphase_fixed_c_rho_poly2_weightnormA_legacy_m128_pqi_d_full
```

### Expected Xlsx Rows

Append rows after the current table:

- run 20: run 8 + PQI coefficient, same score/readout as run 8
- runs 21/22/23: runs 9/10/11 + PQI coefficient, one row each for `g`,
  `A*g`, and `z`

Use exact output filename(s) in the final `result_file` column.

### Acceptance Checks

- Only the RatioNorm coefficient metadata differs from the base run.
- `C_schedule` remains `[0.1, 0.2, 0.5, 1.0, 2.0]`.
- `rho_init=200.0`, `adaptive_rho=False`, `adaptive_C=False`.
- Run 8 comparison is only against xlsx run 8.
- Runs 21/22/23 comparison is only against xlsx runs 9/10/11.

## Experiment B: WeightNorm C Grid

Question: can changing the `C` schedule/scale alter the Ring result for the WN
variants?

Base Ring issue:

- runs 2/3/4: raw m=128 WN with legacy prediction `A*g`, Ring best-k is
  `0.000+/-0.000`
- runs 9/10/11: full poly2 WN with legacy prediction `A*g`, Ring best-k is
  `0.000+/-0.000` for `g` and `0.167+/-0.236` for `A*g`/`z`

### Base Runs

| New ID family | Base xlsx runs | Base result file | Script | Only change |
|---|---:|---|---|---|
| `WNC-RAW-*` | 2/3/4 | `results/ablation/multiphase_fixed_c_rho_weightnormA_legacy_m128_full_20260505_191958.json` | `experiments/ablation/run_multiphase_fixed_c_rho_weightnormA_m128.py` | `C_schedule` only |
| `WNC-POLY2-*` | 9/10/11 | `results/ablation/multiphase_fixed_c_rho_poly2_weightnormA_legacy_m128_full_20260505_165033.json` | `experiments/ablation/run_multiphase_fixed_c_rho_poly2_weightnormA_m128.py` | `C_schedule` only |

### C Grid

Base schedule:

```text
[0.1, 0.2, 0.5, 1.0, 2.0]
```

Use multiplicative scales:

| Scale | C schedule |
|---:|---|
| `0.25` | `[0.025, 0.05, 0.125, 0.25, 0.5]` |
| `0.5` | `[0.05, 0.1, 0.25, 0.5, 1.0]` |
| `1.0` | existing xlsx baseline; do not rerun unless a sanity duplicate is needed |
| `2.0` | `[0.2, 0.4, 1.0, 2.0, 4.0]` |
| `4.0` | `[0.4, 0.8, 2.0, 4.0, 8.0]` |

If all four new scales are too expensive, run `0.5` and `2.0` first, but record
that as a reduced diagnostic grid before interpreting it.

### Command Templates

Raw WN, no polynomial expansion:

```powershell
python experiments/ablation/run_multiphase_fixed_c_rho_weightnormA_m128.py `
  --legacy-weight-norm `
  --c-schedule <C_SCHEDULE> `
  --tag multiphase_fixed_c_rho_weightnormA_legacy_m128_Cscale<SCALE>_full
```

Poly2 WN:

```powershell
python experiments/ablation/run_multiphase_fixed_c_rho_poly2_weightnormA_m128.py `
  --c-schedule <C_SCHEDULE> `
  --tag multiphase_fixed_c_rho_poly2_weightnormA_legacy_m128_Cscale<SCALE>_full
```

### Expected Xlsx Rows

Each new output file should produce three xlsx rows:

- `score=g`
- `score=A*g`
- `score=z`

Use the same aggregation/readout as the base:

- raw WN runs 2/3/4: `aggregation=none`
- poly2 WN runs 9/10/11: `aggregation=max_g` / parent max over poly2 terms

Do not mix raw WN and poly2 WN rows.

### Acceptance Checks

- `legacy_weight_norm=True` remains true.
- `prediction_uses_A_times_g=True` remains true.
- `admm_weighted_gate=True` remains true.
- `admm_constraint=z = A * g` remains unchanged.
- `rho_init=200.0`, `adaptive_rho=False`, `auto_scale_C=False`,
  `adaptive_C=False`.
- `prune_mode=none`, `reweight=False`.
- Datasets/folds/seeds remain identical to the base runs.
- Compare Ring best-k, Ring AUC, and Ring z-support against the corresponding
  base rows only.

## Execution Order

1. Implement and compile the narrow RatioNorm coefficient option.
2. Run the two RatioNorm coefficient outputs.
3. Add the new result files to the xlsx `result_file` column and manifest.
4. Run the WN C-grid outputs.
5. Add C-grid result files to the xlsx and manifest.
6. Summarize deltas in a small follow-up note; do not rewrite the paper yet.

## Execution Results

Xlsx provenance:

- RatioNorm PQI coefficient results are recorded in
  `results/main/20260505_comprehensive.xlsx` as runs 20-23.
- WN C-grid results are recorded in the same workbook as runs 24-47.
- All appended rows have a non-empty `result_file` column, and all referenced
  JSON files exist on disk.

RatioNorm PQI coefficient:

- Implemented `ratio_norm_dim_scale=pqi`, with
  `ratio_norm_coeff=8384^-1/2=0.010921300708262974` for these poly2 runs.
- Run 20 (`run 8 + PQI`) makes the effective penalty much weaker; poly2-only
  z-support is near full (`~8376/8384`) and Ring `max_g` remains 0.
- Runs 21-23 (`runs 9/10/11 + PQI`) also become very dense
  (`overall z_support_mean=5878.8`), and Ring remains 0 for all three readouts.
- Conclusion: this coefficient is useful as a diagnostic, but it is not a
  replacement for the May 5 fixed-C/rho baseline.

WN C-grid:

- Raw WN best Ring result is C scale 0.5 with `A*g=0.250+/-0.250`, but its Ring
  z-support is `99.0+/-2.7`, so the improvement comes with very dense support.
- Raw WN C scales 2 and 4 recover sparse z-support but Ring stays at
  `0.083+/-0.186`.
- Poly2 WN does not improve Ring: best observed Ring is `0.083+/-0.186`, below
  the May 5 baseline `A*g/z` value of `0.167+/-0.236`.
- Conclusion: changing C alone does not repair the Ring failure for the WN
  fixed-C/fixed-rho family.

WN full-poly2 mid-C follow-up:

- After the first C-grid, full poly2 WN had a large z-support jump between
  C scale 0.5 and 2.0. We therefore ran intermediate scales 0.75, 1.25, 1.5,
  and 1.75, still changing only `C_schedule`.
- These are recorded in `results/main/20260505_comprehensive.xlsx` as runs
  48-59 and summarized in `20260507_summary`.
- Ring z-support is now smoothly bracketed: scale 0.75 gives `80.0+/-35.8`,
  scale 1.25 gives `5.5+/-4.3`, scale 1.5 gives `3.3+/-2.6`, and scale 1.75
  gives `2.5+/-1.3`.
- Ring best-k remains `0.000+/-0.000` for `g`, `A*g`, and `z` at all four
  intermediate scales. This weakens the explanation that full-poly2 WN failed
  only because the original C grid skipped a suitable z-support region.

## Do Not Do

- Do not use xlsx-deleted May 5 outputs as bases.
- Do not revive run 12.
- Do not use run 19 as a base for the RatioNorm `d` test.
- Do not change parent-gate code for these two experiments.
- Do not change score/readout definitions.
- Do not change the dataset list or run Ring-only pilots without approval.
- Do not treat smoke runs as evidence.
- Do not update paper tables until the xlsx and manifest are updated.
