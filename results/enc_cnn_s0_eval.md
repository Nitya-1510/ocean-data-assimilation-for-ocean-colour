## RMSE
| method | gap 30% | gap 70% |
|---|---|---|
| climatology | 0.9999 | 0.9999 |
| persistence | 0.1755 | 0.3418 |
| linear_kf | 0.1869 | 0.2304 |
| enoi | 0.1371 | 0.2609 |
| enoi_lklg | 0.1618 | 0.2819 |
| lklg | 0.4110 | 0.4326 |

## Coverage (1 sigma)
| method | gap 30% | gap 70% |
|---|---|---|
| climatology | nan | nan |
| persistence | nan | nan |
| linear_kf | 0.1867 | 0.1672 |
| enoi | 0.7488 | 0.8417 |
| enoi_lklg | 0.5647 | 0.7369 |
| lklg | 0.7639 | 0.7344 |

## Cost
| method | params | ms / field | peak MB |
|---|---|---|---|
| climatology | 0 | 0.05 | 334 |
| persistence | 0 | 0.06 | 311 |
| linear_kf | 0 | 2.48 | 311 |
| enoi | 0 | 26.28 | 326 |
| enoi_lklg | 0 | 36.22 | 326 |
| lklg | 565533 | 14.11 | 326 |