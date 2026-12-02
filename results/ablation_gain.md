## Cloud cover 10%

| Variant | RMSE | Bias | ACC | Cov 1σ | Cov 2σ | Params | Gain params | Gain buffers (KB) | ms/field | Peak MB |
|---|---|---|---|---|---|---|---|---|---|---|
| Full LKLG (attention, low-rank) | 0.249 | -0.007 | 0.950 | 0.804 | 0.965 | 566,685 | 208,928 | 0 | 8.3 | 73 |
| No gain (analysis = background) | 0.789 | 0.123 | 0.566 | 0.362 | 0.713 | 340,547 | 0 | 0 | 3.1 | 69 |
| Identity / linear projection of innovation | 0.243 | -0.005 | 0.953 | 0.801 | 0.969 | 359,293 | 1,536 | 0 | 6.3 | 71 |
| Dense learned gain (full r x N map) | 0.245 | -0.007 | 0.952 | 0.805 | 0.971 | 423,293 | 65,536 | 0 | 5.8 | 71 |
| Latent Kalman gain (classical) | 0.259 | -0.008 | 0.946 | 0.859 | 0.984 | 357,757 | 0 | 272 | 6.8 | 71 |
| No attention memory | 0.268 | -0.006 | 0.942 | 0.764 | 0.930 | 515,421 | 157,664 | 0 | 7.4 | 72 |

## Cloud cover 30%

| Variant | RMSE | Bias | ACC | Cov 1σ | Cov 2σ | Params | Gain params | Gain buffers (KB) | ms/field | Peak MB |
|---|---|---|---|---|---|---|---|---|---|---|
| Full LKLG (attention, low-rank) | 0.256 | -0.005 | 0.948 | 0.794 | 0.958 | 566,685 | 208,928 | 0 | 8.3 | 73 |
| No gain (analysis = background) | 0.789 | 0.123 | 0.566 | 0.362 | 0.713 | 340,547 | 0 | 0 | 3.1 | 69 |
| Identity / linear projection of innovation | 0.249 | -0.006 | 0.951 | 0.797 | 0.967 | 359,293 | 1,536 | 0 | 6.3 | 71 |
| Dense learned gain (full r x N map) | 0.252 | -0.007 | 0.950 | 0.802 | 0.969 | 423,293 | 65,536 | 0 | 5.8 | 71 |
| Latent Kalman gain (classical) | 0.268 | -0.010 | 0.943 | 0.846 | 0.981 | 357,757 | 0 | 272 | 6.8 | 71 |
| No attention memory | 0.281 | -0.003 | 0.938 | 0.756 | 0.921 | 515,421 | 157,664 | 0 | 7.4 | 72 |

## Cloud cover 50%

| Variant | RMSE | Bias | ACC | Cov 1σ | Cov 2σ | Params | Gain params | Gain buffers (KB) | ms/field | Peak MB |
|---|---|---|---|---|---|---|---|---|---|---|
| Full LKLG (attention, low-rank) | 0.294 | -0.002 | 0.930 | 0.781 | 0.955 | 566,685 | 208,928 | 0 | 8.3 | 73 |
| No gain (analysis = background) | 0.789 | 0.123 | 0.566 | 0.362 | 0.713 | 340,547 | 0 | 0 | 3.1 | 69 |
| Identity / linear projection of innovation | 0.287 | -0.002 | 0.934 | 0.782 | 0.960 | 359,293 | 1,536 | 0 | 6.3 | 71 |
| Dense learned gain (full r x N map) | 0.289 | -0.002 | 0.933 | 0.782 | 0.961 | 423,293 | 65,536 | 0 | 5.8 | 71 |
| Latent Kalman gain (classical) | 0.305 | 0.003 | 0.924 | 0.816 | 0.973 | 357,757 | 0 | 272 | 6.8 | 71 |
| No attention memory | 0.313 | -0.002 | 0.921 | 0.742 | 0.923 | 515,421 | 157,664 | 0 | 7.4 | 72 |

## Cloud cover 80%

| Variant | RMSE | Bias | ACC | Cov 1σ | Cov 2σ | Params | Gain params | Gain buffers (KB) | ms/field | Peak MB |
|---|---|---|---|---|---|---|---|---|---|---|
| Full LKLG (attention, low-rank) | 0.410 | 0.018 | 0.859 | 0.668 | 0.907 | 566,685 | 208,928 | 0 | 8.3 | 73 |
| No gain (analysis = background) | 0.789 | 0.123 | 0.566 | 0.362 | 0.713 | 340,547 | 0 | 0 | 3.1 | 69 |
| Identity / linear projection of innovation | 0.401 | 0.015 | 0.866 | 0.679 | 0.914 | 359,293 | 1,536 | 0 | 6.3 | 71 |
| Dense learned gain (full r x N map) | 0.402 | 0.016 | 0.865 | 0.672 | 0.911 | 423,293 | 65,536 | 0 | 5.8 | 71 |
| Latent Kalman gain (classical) | 0.411 | 0.031 | 0.859 | 0.693 | 0.927 | 357,757 | 0 | 272 | 6.8 | 71 |
| No attention memory | 0.420 | 0.010 | 0.853 | 0.640 | 0.877 | 515,421 | 157,664 | 0 | 7.4 | 72 |

Coverage should be near 0.683 (1σ) and 0.954 (2σ). Bias near 0 is best.

## Gain cost versus grid size

| Grid | Variant | Gain params | Gain buffers (KB) | ms per step |
|---|---|---|---|---|
| 16x16 | full | 208,928 | 0 | 8.3 |
| 16x16 | none | 0 | 0 | 3.1 |
| 16x16 | identity | 1,536 | 0 | 7.0 |
| 16x16 | dense | 16,384 | 0 | 8.2 |
| 16x16 | kalman | 0 | 80 | 7.0 |
| 16x16 | no_memory | 157,664 | 0 | 7.2 |
| 32x32 | full | 208,928 | 0 | 8.4 |
| 32x32 | none | 0 | 0 | 3.1 |
| 32x32 | identity | 1,536 | 0 | 6.3 |
| 32x32 | dense | 65,536 | 0 | 5.9 |
| 32x32 | kalman | 0 | 272 | 7.1 |
| 32x32 | no_memory | 157,664 | 0 | 6.6 |
| 48x48 | full | 208,928 | 0 | 9.0 |
| 48x48 | none | 0 | 0 | 3.5 |
| 48x48 | identity | 1,536 | 0 | 6.6 |
| 48x48 | dense | 147,456 | 0 | 7.7 |
| 48x48 | kalman | 0 | 592 | 10.0 |
| 48x48 | no_memory | 157,664 | 0 | 7.5 |