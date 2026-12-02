## RMSE
| method | gap 30% | gap 70% |
|---|---|---|
| climatology | 0.9999 | 0.9999 |
| persistence | 0.1755 | 0.3418 |
| linear_kf | 0.1869 | 0.2304 |
| enoi | 0.1371 | 0.2609 |
| enoi_lklg | 0.2280 | 0.3629 |
| lklg | 0.4323 | 0.4524 |

## Coverage (1 sigma)
| method | gap 30% | gap 70% |
|---|---|---|
| climatology | nan | nan |
| persistence | nan | nan |
| linear_kf | 0.1867 | 0.1672 |
| enoi | 0.7488 | 0.8417 |
| enoi_lklg | 0.4178 | 0.6311 |
| lklg | 0.6486 | 0.6270 |

## Cost
| method | params | ms / field | peak MB |
|---|---|---|---|
| climatology | 0 | 0.05 | 429 |
| persistence | 0 | 0.06 | 407 |
| linear_kf | 0 | 2.26 | 407 |
| enoi | 0 | 18.31 | 422 |
| enoi_lklg | 0 | 27.96 | 329 |
| lklg | 621597 | 15.54 | 329 |