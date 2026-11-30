# Harder-task adaptive alpha comparison

Status: **complete**; accepted 40/40 fits.

Fixed rho=1, learning rate=0.001,120epochs. Controls: fixed C=0.01 and explicit alpha=0 with the same neural consensus term. Adaptive targets m=K,2K,4K.

Two fresh independent datasets per task/dimension, one split and initialization each. All five arms are paired within each dataset. Only final Recall@K defines success.

| Task | p | K | Instance | Fixed C | alpha=0 | m=K | m=2K | m=4K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| xor | 512 | 2 | 1 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| xor | 512 | 2 | 2 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| ring+xor | 512 | 4 | 1 | 50.0% | 25.0% | 25.0% | 25.0% | 25.0% |
| ring+xor | 512 | 4 | 2 | 50.0% | 50.0% | 50.0% | 50.0% | 50.0% |
| ring+xor+sum | 512 | 6 | 1 | 66.7% | 66.7% | 66.7% | 66.7% | 66.7% |
| ring+xor+sum | 512 | 6 | 2 | 66.7% | 50.0% | 50.0% | 50.0% | 50.0% |
| ring+xor+sum | 1024 | 6 | 1 | 50.0% | 50.0% | 50.0% | 50.0% | 50.0% |
| ring+xor+sum | 1024 | 6 | 2 | 50.0% | 50.0% | 50.0% | 50.0% | 50.0% |

Exact target attainment and trajectory equality below are intervention-validity diagnostics, not research objectives. Do not infer that a skipped target was attained merely because Recall@K is high.

| Job | Exact-target epochs /120 | alpha-zero epochs /120 | Final auxiliary support |
|---|---:|---:|---:|
| xor_p512_i1_m_K | 0 | 120 | 512 |
| xor_p512_i1_m_2K | 0 | 120 | 512 |
| xor_p512_i1_m_4K | 0 | 120 | 512 |
| ring+xor_p512_i1_m_K | 0 | 120 | 512 |
| ring+xor_p512_i1_m_2K | 0 | 120 | 512 |
| ring+xor_p512_i1_m_4K | 0 | 120 | 512 |
| ring+xor+sum_p512_i1_m_K | 0 | 120 | 512 |
| ring+xor+sum_p512_i1_m_2K | 0 | 120 | 512 |
| ring+xor+sum_p512_i1_m_4K | 0 | 120 | 512 |
| ring+xor+sum_p1024_i1_m_K | 0 | 120 | 1024 |
| ring+xor+sum_p1024_i1_m_2K | 0 | 120 | 1024 |
| ring+xor+sum_p1024_i1_m_4K | 0 | 120 | 1024 |
| xor_p512_i2_m_K | 0 | 120 | 512 |
| xor_p512_i2_m_2K | 0 | 120 | 512 |
| xor_p512_i2_m_4K | 0 | 120 | 512 |
| ring+xor_p512_i2_m_K | 0 | 120 | 512 |
| ring+xor_p512_i2_m_2K | 0 | 120 | 512 |
| ring+xor_p512_i2_m_4K | 0 | 120 | 512 |
| ring+xor+sum_p512_i2_m_K | 0 | 120 | 512 |
| ring+xor+sum_p512_i2_m_2K | 0 | 120 | 512 |
| ring+xor+sum_p512_i2_m_4K | 0 | 120 | 512 |
| ring+xor+sum_p1024_i2_m_K | 0 | 120 | 1024 |
| ring+xor+sum_p1024_i2_m_2K | 0 | 120 | 1024 |
| ring+xor+sum_p1024_i2_m_4K | 0 | 120 | 1024 |

Per-cell means and paired differences against both controls are in summary.json. Incomplete pairs and ambiguous ties do not establish superiority. A two-instance result is limited replication; no default promotion or global best-alpha claim.

![xor p512 Recall@2](figures/xor_p512_recall.png)

![ring+xor p512 Recall@4](figures/ring+xor_p512_recall.png)

![ring+xor+sum p512 Recall@6](figures/ring+xor+sum_p512_recall.png)

![ring+xor+sum p1024 Recall@6](figures/ring+xor+sum_p1024_recall.png)

