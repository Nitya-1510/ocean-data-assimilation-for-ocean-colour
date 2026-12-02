## RMSE
| method | gap 30% | gap 70% |
|---|---|---|
| climatology | 0.9999 | 0.9999 |
| persistence | 0.1755 | 0.3418 |
| linear_kf | 0.1869 | 0.2304 |
| enoi | 0.1371 | 0.2609 |
| enoi_lklg | 0.1485 | 0.2646 |
| lklg | 0.3767 | 0.4027 |

## Coverage (1 sigma)
| method | gap 30% | gap 70% |
|---|---|---|
| climatology | nan | nan |
| persistence | nan | nan |
| linear_kf | 0.1867 | 0.1672 |
| enoi | 0.7488 | 0.8417 |
| enoi_lklg | 0.6175 | 0.7714 |
| lklg | 0.7017 | 0.6702 |

## Cost
| method | params | ms / field | peak MB |
|---|---|---|---|
| climatology | 0 | 0.05 | 333 |
| persistence | 0 | 0.06 | 310 |
| linear_kf | 0 | 0.92 | 309 |
| enoi | 0 | 18.99 | 324 |
| enoi_lklg | 0 | 27.43 | 326 |
| lklg | 431213 | 14.87 | 328 |