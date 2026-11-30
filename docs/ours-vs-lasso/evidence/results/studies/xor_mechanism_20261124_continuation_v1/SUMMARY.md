# XOR512 mechanism study

Status: **complete_development**. 28 unique fits: one preserved training and 27 additional fits; no older-study outcomes.

Development: two previously observed datasets. Conditional confirmation: five new datasets, two paired training seeds each.
Current-family primary: final nonzero norm. LassoNet-family primary: first removal. Secondary norms remain separate.

## Primary recovery

| Phase | Instance | Arm | Recall@2 [tie bounds] | Final norm | Last nonempty |
|---|---:|---|---:|---:|---:|
| development | 1 | L_native | 100% [100%, 100%] | 0% [0%, 0%] | 100% [100%, 100%] |
| development | 2 | L_native | 100% [100%, 100%] | 0% [0%, 0%] | 100% [100%, 100%] |
| development | 1 | O_native | 0% [0%, 0%] | 0% [0%, 0%] | 0% [0%, 0%] |
| development | 2 | O_native | 0% [0%, 0%] | 0% [0%, 0%] | 0% [0%, 0%] |
| development | 1 | O_absolute | 0% [0%, 0%] | 0% [0%, 0%] | 0% [0%, 0%] |
| development | 2 | O_absolute | 0% [0%, 0%] | 0% [0%, 0%] | 0% [0%, 0%] |
| development | 1 | O_scalar_direct | 0% [0%, 0%] | 0% [0%, 0%] | 0% [0%, 0%] |
| development | 2 | O_scalar_direct | 0% [0%, 0%] | 0% [0%, 0%] | 0% [0%, 0%] |
| development | 1 | L_ratio_center | 100% [50%, 100%] | 50% [50%, 50%] | 50% [50%, 50%] |
| development | 2 | L_ratio_center | 100% [50%, 100%] | 50% [50%, 50%] | 50% [50%, 50%] |
| development | 1 | L_ratio_small | 100% [0%, 100%] | 50% [50%, 50%] | 50% [50%, 50%] |
| development | 2 | L_ratio_small | 100% [50%, 100%] | 50% [50%, 50%] | 50% [50%, 50%] |
| development | 1 | L_ratio_large | 50% [50%, 50%] | 0% [0%, 0%] | 0% [0%, 0%] |
| development | 2 | L_ratio_large | 50% [50%, 50%] | 0% [0%, 0%] | 0% [0%, 0%] |
| development | 1 | O_absolute_raw | 0% [0%, 0%] | 0% [0%, 0%] | 0% [0%, 0%] |
| development | 2 | O_absolute_raw | 0% [0%, 0%] | 0% [0%, 0%] | 0% [0%, 0%] |
| development | 1 | O_scalar_direct_raw | 0% [0%, 0%] | 0% [0%, 0%] | 0% [0%, 0%] |
| development | 2 | O_scalar_direct_raw | 0% [0%, 0%] | 0% [0%, 0%] | 0% [0%, 0%] |
| development | 1 | L_ratio_one | 50% [50%, 50%] | 0% [0%, 0%] | 0% [0%, 0%] |
| development | 2 | L_ratio_one | 50% [50%, 50%] | 0% [0%, 0%] | 0% [0%, 0%] |
| development | 1 | L_ratio_affine | 50% [50%, 50%] | 0% [0%, 0%] | 0% [0%, 0%] |
| development | 2 | L_ratio_affine | 0% [0%, 0%] | 0% [0%, 0%] | 0% [0%, 0%] |
| development | 1 | L_ratio_one_affine | 50% [50%, 50%] | 0% [0%, 0%] | 0% [0%, 0%] |
| development | 2 | L_ratio_one_affine | 50% [50%, 50%] | 0% [0%, 0%] | 0% [0%, 0%] |
| development | 1 | L_ratio_one_affine_adam | 50% [50%, 50%] | 0% [0%, 0%] | 0% [0%, 0%] |
| development | 2 | L_ratio_one_affine_adam | 50% [50%, 50%] | 0% [0%, 0%] | 0% [0%, 0%] |
| development | 1 | L_ratio_one_affine_adam_square | 0% [0%, 0%] | 0% [0%, 0%] | 0% [0%, 0%] |
| development | 2 | L_ratio_one_affine_adam_square | 0% [0%, 0%] | 0% [0%, 0%] | 0% [0%, 0%] |

## Frozen branch decisions

```json
{
  "stage1": {
    "branch": "lassonet",
    "candidate": "L_ratio_large"
  },
  "selection": {
    "candidate": null,
    "withdrawal": null,
    "branch": "lassonet"
  },
  "confirmation": {
    "admitted": false,
    "reason": "No qualifying development candidate"
  }
}
```

All branch rules preceded outcomes. No confirmation support was used to choose a candidate. A stage not admitted is untested, not a negative result.

## Paired differences

| Contrast | Instance | Arm minus control | Recall@2 difference [bounds], pp |
|---|---:|---|---:|
| signed-coordinate bridge | 1 | O_absolute - O_native | +0 [+0, +0] |
| signed-coordinate bridge | 2 | O_absolute - O_native | +0 [+0, +0] |
| parameterization | 1 | O_scalar_direct - O_absolute | +0 [+0, +0] |
| parameterization | 2 | O_scalar_direct - O_absolute | +0 [+0, +0] |
| parameterization raw | 1 | O_scalar_direct_raw - O_absolute_raw | +0 [+0, +0] |
| parameterization raw | 2 | O_scalar_direct_raw - O_absolute_raw | +0 [+0, +0] |
| penalty within common projected update | 1 | L_ratio_center - L_native | +0 [-50, +0] |
| penalty within common projected update | 2 | L_ratio_center - L_native | +0 [-50, +0] |
| penalty within common projected update | 1 | L_ratio_small - L_native | +0 [-100, +0] |
| penalty within common projected update | 2 | L_ratio_small - L_native | +0 [-50, +0] |
| penalty within common projected update | 1 | L_ratio_large - L_native | -50 [-50, -50] |
| penalty within common projected update | 2 | L_ratio_large - L_native | -50 [-50, -50] |
| progressive | 1 | L_ratio_one - L_ratio_large | +0 [+0, +0] |
| progressive | 2 | L_ratio_one - L_ratio_large | +0 [+0, +0] |
| progressive | 1 | L_ratio_one_affine - L_ratio_one | +0 [+0, +0] |
| progressive | 2 | L_ratio_one_affine - L_ratio_one | +0 [+0, +0] |
| progressive | 1 | L_ratio_one_affine_adam - L_ratio_one_affine | +0 [+0, +0] |
| progressive | 2 | L_ratio_one_affine_adam - L_ratio_one_affine | +0 [+0, +0] |
| progressive | 1 | L_ratio_one_affine_adam_square - L_ratio_one_affine_adam | -50 [-50, -50] |
| progressive | 2 | L_ratio_one_affine_adam_square - L_ratio_one_affine_adam | -50 [-50, -50] |

RatioNorm joint updates are finite majorization-tested descent, not exact/global proximal solves. L1 is a diagnostic/reference; no standalone L1 is added to the RatioNorm objective.
The magnitude/direct comparison isolates parameterization within a common norm-coordinate scalar split; the signed-coordinate bridge is separate.
Equal supervised updates/examples do not imply equal proximal work, FLOPs or wall time. Tied first-removal scores do not establish recovery.
A successful multi-component LassoNet-family RatioNorm hybrid is not automatically the smallest modification of the original current method.
No default promotion or general law follows from development inputs or five confirmation datasets.

![Primary recovery](figures/recall.png)
