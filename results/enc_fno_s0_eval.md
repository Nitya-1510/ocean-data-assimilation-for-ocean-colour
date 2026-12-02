## RMSE
| method | gap 30% | gap 70% |
|---|---|---|
| climatology | 0.9999 | 0.9999 |
| persistence | 0.1755 | 0.3418 |
| linear_kf | 0.1869 | 0.2304 |
| enoi | 0.1371 | 0.2609 |
| enoi_lklg | 0.1540 | 0.2764 |
| lklg | 0.5226 | 0.5306 |

## Coverage (1 sigma)
| method | gap 30% | gap 70% |
|---|---|---|
| climatology | nan | nan |
| persistence | nan | nan |
| linear_kf | 0.1867 | 0.1672 |
| enoi | 0.7488 | 0.8417 |
| enoi_lklg | 0.5987 | 0.7523 |
| lklg | 0.6533 | 0.6531 |

## Cost
| method | params | ms / field | peak MB |
|---|---|---|---|
| climatology | 0 | 0.01 | 334 |
| persistence | 0 | 0.05 | 317 |
| linear_kf | 0 | 2.46 | 316 |
| enoi | 0 | 30.80 | 329 |
| enoi_lklg | 0 | 46.69 | 331 |
| lklg | 950413 | 20.88 | 330 |