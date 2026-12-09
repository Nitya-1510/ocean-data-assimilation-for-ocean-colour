## Gain rank, cloud cover 10%

| Gain | RMSE | Bias | ACC | Cov 1σ | Cov 2σ | Params | Gain params | Gain MB | Peak MB | ms / cycle |
|---|---|---|---|---|---|---|---|---|---|---|
| Low-rank gain, r' = 1 | 0.241 | -0.011 | 0.957 | 0.580 | - | 435,710 | 77,953 | 0.31 | 70 | 24.2 |
| Low-rank gain, r' = 4 | 0.230 | -0.008 | 0.961 | 0.577 | - | 448,385 | 90,628 | 0.36 | 70 | 13.3 |
| Low-rank gain, r' = 8 | 0.240 | -0.011 | 0.957 | 0.565 | - | 465,285 | 107,528 | 0.43 | 70 | 31.1 |

## Gain rank, cloud cover 30%

| Gain | RMSE | Bias | ACC | Cov 1σ | Cov 2σ | Params | Gain params | Gain MB | Peak MB | ms / cycle |
|---|---|---|---|---|---|---|---|---|---|---|
| Low-rank gain, r' = 1 | 0.262 | -0.012 | 0.948 | 0.561 | - | 435,710 | 77,953 | 0.31 | 70 | 24.2 |
| Low-rank gain, r' = 4 | 0.256 | -0.009 | 0.951 | 0.556 | - | 448,385 | 90,628 | 0.36 | 70 | 13.3 |
| Low-rank gain, r' = 8 | 0.265 | -0.011 | 0.947 | 0.546 | - | 465,285 | 107,528 | 0.43 | 70 | 31.1 |

## Gain rank, cloud cover 50%

| Gain | RMSE | Bias | ACC | Cov 1σ | Cov 2σ | Params | Gain params | Gain MB | Peak MB | ms / cycle |
|---|---|---|---|---|---|---|---|---|---|---|
| Low-rank gain, r' = 1 | 0.344 | -0.017 | 0.911 | 0.522 | - | 435,710 | 77,953 | 0.31 | 70 | 24.2 |
| Low-rank gain, r' = 4 | 0.342 | -0.020 | 0.912 | 0.516 | - | 448,385 | 90,628 | 0.36 | 70 | 13.3 |
| Low-rank gain, r' = 8 | 0.350 | -0.019 | 0.909 | 0.504 | - | 465,285 | 107,528 | 0.43 | 70 | 31.1 |

## Gain rank, cloud cover 80%

| Gain | RMSE | Bias | ACC | Cov 1σ | Cov 2σ | Params | Gain params | Gain MB | Peak MB | ms / cycle |
|---|---|---|---|---|---|---|---|---|---|---|
| Low-rank gain, r' = 1 | 0.502 | -0.033 | 0.803 | 0.425 | - | 435,710 | 77,953 | 0.31 | 70 | 24.2 |
| Low-rank gain, r' = 4 | 0.495 | -0.050 | 0.805 | 0.415 | - | 448,385 | 90,628 | 0.36 | 70 | 13.3 |
| Low-rank gain, r' = 8 | 0.509 | -0.050 | 0.798 | 0.409 | - | 465,285 | 107,528 | 0.43 | 70 | 31.1 |

If a small rank (r' = 8 or 16) gives nearly the same RMSE as the dense gain with far less memory and time, the low-rank correction is a sound design choice. Coverage should be near 0.683 (1σ) and 0.954 (2σ). Peak MB on a CPU is coarse.