## Analysis scores, cloud cover 10%

| Latent size r | RMSE | Bias | ACC | Cov 1σ | Cov 2σ |
|---|---|---|---|---|---|
| 16 | 0.175 | 0.009 | 0.975 | 0.689 | - |
| 32 | 0.248 | -0.007 | 0.972 | 0.662 | - |
| 64 | 0.196 | -0.004 | 0.970 | 0.730 | - |
| 128 | 0.184 | -0.018 | 0.974 | 0.728 | - |

## Analysis scores, cloud cover 30%

| Latent size r | RMSE | Bias | ACC | Cov 1σ | Cov 2σ |
|---|---|---|---|---|---|
| 16 | 0.196 | 0.009 | 0.969 | 0.665 | - |
| 32 | 0.348 | -0.012 | 0.963 | 0.639 | - |
| 64 | 0.218 | -0.003 | 0.963 | 0.709 | - |
| 128 | 0.201 | -0.016 | 0.969 | 0.712 | - |

## Analysis scores, cloud cover 50%

| Latent size r | RMSE | Bias | ACC | Cov 1σ | Cov 2σ |
|---|---|---|---|---|---|
| 16 | 0.269 | 0.007 | 0.943 | 0.633 | - |
| 32 | 0.379 | -0.020 | 0.944 | 0.620 | - |
| 64 | 0.286 | -0.004 | 0.936 | 0.682 | - |
| 128 | 0.263 | -0.018 | 0.946 | 0.691 | - |

## Analysis scores, cloud cover 80%

| Latent size r | RMSE | Bias | ACC | Cov 1σ | Cov 2σ |
|---|---|---|---|---|---|
| 16 | 0.418 | 0.005 | 0.856 | 0.540 | - |
| 32 | 0.399 | -0.009 | 0.878 | 0.537 | - |
| 64 | 0.438 | -0.013 | 0.841 | 0.562 | - |
| 128 | 0.411 | -0.037 | 0.863 | 0.574 | - |

## Forecast-only RMSE by lead time (days), starting from the true field

| Latent size r | day 1 | day 3 | day 5 | day 10 |
|---|---|---|---|---|
| 16 | 0.373 | 0.596 | 0.654 | 0.664 |
| 32 | 0.524 | 0.599 | 0.620 | 0.620 |
| 64 | 0.368 | 0.575 | 0.619 | 0.667 |
| 128 | 0.429 | 0.579 | 0.614 | 0.622 |

## Cost

| Method | Latent size | Gain rank | Params | ms / cycle | Peak MB |
|---|---|---|---|---|---|
| LKLG | 16 | 16 | 240,989 | 11.0 | 67 |
| LKLG | 32 | 32 | 360,317 | 9.7 | 68 |
| LKLG | 64 | 32 | 566,685 | 8.8 | 69 |
| LKLG | 128 | 32 | 991,709 | 9.1 | 73 |
| EnOI, explicit B | - | - | 0 | 8.7 | 90 |

Expected pattern: error falls as r grows with diminishing returns, while LKLG stays far cheaper than the explicit-B EnOI because the gain stays low-rank. Coverage should be near 0.683 (1σ) and 0.954 (2σ). Peak MB on a CPU is coarse.