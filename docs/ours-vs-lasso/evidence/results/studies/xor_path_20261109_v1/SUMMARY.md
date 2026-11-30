# XOR512: training duration and predetermined C schedule

Status: **complete**; accepted 10/10 jobs.

Two fresh independent datasets, shared720/80/200 train/validation/test rows. Recall@2 only. Current arms: rho1,lr.001,square32/32,restored-default-weight initialization.
The C ramp has120 zero-ratio epochs,600 log-spaced proximal weights C=.0001 to.1,then80 epochs at.1. Adam/z/u are continuous. The zero-ratio warmup retains neural consensus; it is not BCE-only pretraining.

| Arm | Instance1 | Instance2 | Mean Recall@2 |
|---|---:|---:|---:|
| baseline_120 | 0.0% | 0.0% | 0.0% |
| fixed_01_800 | 0.0% | 0.0% | 0.0% |
| fixed_10_800 | 0.0% | 0.0% | 0.0% |
| ramp_800 | 0.0% | 0.0% | 0.0% |
| lassonet | 100.0% | 100.0% | 100.0% |

| Contrast (first minus second) | Instance | Recall difference (pp) |
|---|---:|---:|
| duration | 1 | +0.0 |
| duration | 2 | +0.0 |
| strength | 1 | +0.0 |
| strength | 2 | +0.0 |
| schedule | 1 | +0.0 |
| schedule | 2 | +0.0 |
| combined_recipe | 1 | +0.0 |
| combined_recipe | 2 | +0.0 |
| whole_pipeline_reference | 1 | +100.0 |
| whole_pipeline_reference | 2 | +100.0 |

All long current arms receive9600 updates; the short baseline receives1440. The long C=.01 run must exactly reproduce the short baseline prefix.
LassoNet is a whole-pipeline positive reference with train-only z-scoring, official0.0.20 plus the same zero-norm radial adapter, hierarchy, full path and first-removal readout. Its actual update budget differs; it is not a matched-compute component comparison.
Two instances support limited replication only. No epoch selection by true support, no default promotion, no incomplete/tied definitive rankings. Original studies and plots remain closed.

| Job | Updates | Adapter activations |
|---|---:|---:|
| xor512_i1_baseline_120 | 1440 | 0 |
| xor512_i2_baseline_120 | 1440 | 0 |
| xor512_i1_lassonet | 74503 | 0 |
| xor512_i2_lassonet | 73282 | 0 |
| xor512_i1_fixed_01_800 | 9600 | 0 |
| xor512_i2_fixed_01_800 | 9600 | 0 |
| xor512_i1_fixed_10_800 | 9600 | 0 |
| xor512_i2_fixed_10_800 | 9600 | 0 |
| xor512_i1_ramp_800 | 9600 | 0 |
| xor512_i2_ramp_800 | 9600 | 0 |

![Recall@2](figures/recall.png)

![Predetermined schedules](figures/schedules.png)
