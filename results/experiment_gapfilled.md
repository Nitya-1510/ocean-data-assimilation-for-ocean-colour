## LKLG RMSE with each kind of observation (lower is better)

| Observations | 10% cloud | 30% cloud | 50% cloud | 80% cloud |
|---|---|---|---|---|
| Cloudy (raw clear-sky pixels) | 0.200 | 0.221 | 0.290 | 0.456 |
| Gap-filled: spatial | 0.269 | 0.339 | 0.461 | 0.645 |
| Gap-filled: EOF (DINEOF-style) | 0.151 | 0.190 | 0.303 | 0.577 |
| Cloud-free (best case) | 0.120 | 0.120 | 0.120 | 0.120 |

## The gap-filled products on their own (no model), RMSE against the truth

| Product | 10% cloud | 30% cloud | 50% cloud | 80% cloud |
|---|---|---|---|---|
| Gap-filled: spatial | 0.316 | 0.390 | 0.524 | 0.712 |
| Gap-filled: EOF (DINEOF-style) | 0.153 | 0.224 | 0.364 | 0.650 |

## All scores, cloud cover 10%

| Observations | RMSE | Bias | ACC | Cov 1σ | Cov 2σ |
|---|---|---|---|---|---|
| Cloudy (raw clear-sky pixels) | 0.200 | 0.009 | 0.969 | 0.738 | 0.927 |
| Gap-filled: spatial | 0.269 | 0.008 | 0.945 | 0.574 | 0.813 |
| Gap-filled: EOF (DINEOF-style) | 0.151 | 0.009 | 0.983 | 0.678 | 0.915 |
| Cloud-free (best case) | 0.120 | 0.010 | 0.989 | 0.717 | 0.942 |

## All scores, cloud cover 30%

| Observations | RMSE | Bias | ACC | Cov 1σ | Cov 2σ |
|---|---|---|---|---|---|
| Cloudy (raw clear-sky pixels) | 0.221 | 0.009 | 0.963 | 0.720 | 0.920 |
| Gap-filled: spatial | 0.339 | 0.014 | 0.912 | 0.547 | 0.775 |
| Gap-filled: EOF (DINEOF-style) | 0.190 | 0.007 | 0.973 | 0.660 | 0.899 |
| Cloud-free (best case) | 0.120 | 0.010 | 0.989 | 0.717 | 0.942 |

## All scores, cloud cover 50%

| Observations | RMSE | Bias | ACC | Cov 1σ | Cov 2σ |
|---|---|---|---|---|---|
| Cloudy (raw clear-sky pixels) | 0.290 | 0.002 | 0.935 | 0.691 | 0.901 |
| Gap-filled: spatial | 0.461 | -0.004 | 0.829 | 0.438 | 0.654 |
| Gap-filled: EOF (DINEOF-style) | 0.303 | -0.002 | 0.931 | 0.567 | 0.810 |
| Cloud-free (best case) | 0.120 | 0.010 | 0.989 | 0.717 | 0.942 |

## All scores, cloud cover 80%

| Observations | RMSE | Bias | ACC | Cov 1σ | Cov 2σ |
|---|---|---|---|---|---|
| Cloudy (raw clear-sky pixels) | 0.456 | -0.019 | 0.831 | 0.567 | 0.821 |
| Gap-filled: spatial | 0.645 | -0.002 | 0.643 | 0.263 | 0.441 |
| Gap-filled: EOF (DINEOF-style) | 0.577 | -0.004 | 0.729 | 0.303 | 0.501 |
| Cloud-free (best case) | 0.120 | 0.010 | 0.989 | 0.717 | 0.942 |

How to read it: cloud-free is the best case and cloudy is the normal setting. If a filled version lands between them, the model gains from the filled pixels; if it is worse than cloudy, the filling errors are hurting (the model trusts the filled pixels as much as real ones). Coverage should be near 0.683 (1σ) and 0.954 (2σ): a drop means the model became overconfident.