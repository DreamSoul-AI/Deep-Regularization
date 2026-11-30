# Fixed-rho adaptive alpha comparison

Status: **complete**; accepted 16/16 fits.

rho=1, learning rate=0.001; fixed-C baseline C=0.01. All arms use 120 epochs, square inputs, ReLU, p128 and K=2.

Four fresh independent datasets: two per task, one initialization and split each. All four arms are paired within each dataset.

| Task | Instance | Fixed C | m=K | m=2K | m=4K |
|---|---:|---:|---:|---:|---:|
| ring | 1 | 100% | 100% | 100% | 100% |
| ring | 2 | 100% | 100% | 100% | 100% |
| xor | 1 | 100% | 100% | 100% | 100% |
| xor | 2 | 100% | 100% | 100% | 100% |

Only final Recall@2 defines success. Paired differences and tie bounds are in summary.json. No best-arm promotion or general recovery law follows from two instances per task.

Numerical support counts, alpha choices and supervised loss are implementation diagnostics in job histories, not selection criteria.

![Ring Recall@2](figures/ring_recall.png)

![XOR Recall@2](figures/xor_recall.png)
