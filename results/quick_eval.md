## RMSE
| method | gap 30% | gap 70% |
|---|---|---|
| climatology | 0.9999 | 0.9999 |
| persistence | 0.1776 | 0.3465 |
| linear_kf | 0.1880 | 0.2266 |
| enoi | 0.1358 | 0.2650 |
| enoi_lklg | 0.1615 | 0.2781 |
| lklg | 0.4218 | 0.4471 |

## Coverage (1 sigma)
| method | gap 30% | gap 70% |
|---|---|---|
| climatology | nan | nan |
| persistence | nan | nan |
| linear_kf | 0.1866 | 0.1684 |
| enoi | 0.7455 | 0.8341 |
| enoi_lklg | 0.5756 | 0.7476 |
| lklg | 0.7581 | 0.7262 |

## Cost
| method | params | ms / field | peak MB |
|---|---|---|---|
| climatology | 0 | 0.24 | 47 |
| persistence | 0 | 0.22 | 47 |
| linear_kf | 0 | 8.74 | 47 |
| enoi | 0 | 12.55 | 60 |
| enoi_lklg | 0 | 25.46 | 60 |
| lklg | 565533 | 27.19 | 48 |