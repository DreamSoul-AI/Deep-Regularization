# Candidate 4: ADMM-LassoNet pilot

Status: **complete_stage1**; 4 new accepted fits, zero reused outcomes.

Primary Recall@2 uses actual-B first removal for native and sparse-copy-Z first removal for ADMM.
ADMM copy selection is not actual model deletion. Brackets are exact-score tie bounds.

| Arm | Input | Primary Recall@2 [bounds] | Final actual norm (secondary) | Final selector norm (secondary) |
|---|---:|---:|---:|---:|
| native | 1 | 100% [100%, 100%] | 0% [0%, 0%] | 0% [0%, 0%] |
| native | 2 | 0% [0%, 0%] | 0% [0%, 0%] | 0% [0%, 0%] |
| admm_l1 | 1 | 100% [0%, 100%] | 0% [0%, 0%] | 0% [0%, 0%] |
| admm_l1 | 2 | 100% [0%, 100%] | 0% [0%, 0%] | 0% [0%, 0%] |

## Frozen stage decision

```json
{
  "scientific_gate": false,
  "reason": "Stage-1 exact two-instance recovery gate not met; RatioNorm remains untested",
  "runtime_admitted": true,
  "admitted": false
}
```

Two previously observed inputs, one paired training seed each: development evidence only.
Finite neural steps do not establish converged ADMM. Actual/copy residuals are retained in every update's diagnostics.
An unadmitted RatioNorm stage is untested, not a negative RatioNorm result. No retries, extra fits or default changes.

![Primary recovery](figures/recall.png)
