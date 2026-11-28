## RMSE
| method | gap 10% | gap 30% | gap 50% | gap 80% |
|---|---|---|---|---|
| climatology | 0.9806 | 0.9806 | 0.9806 | 0.9806 |
| persistence | 0.1623 | 0.1652 | 0.1812 | 0.4454 |
| linear_kf | 0.0766 | 0.0790 | 0.0833 | 0.1045 |
| enoi | 0.0750 | 0.1123 | 0.1446 | 0.2011 |
| enoi_lklg | 0.0798 | 0.1195 | 0.1605 | 0.2403 |
| lklg | 0.0733 | 0.0766 | 0.0849 | 0.1214 |

## Coverage (1 sigma)
| method | gap 10% | gap 30% | gap 50% | gap 80% |
|---|---|---|---|---|
| climatology | nan | nan | nan | nan |
| persistence | nan | nan | nan | nan |
| linear_kf | 0.6226 | 0.6193 | 0.6082 | 0.5558 |
| enoi | 0.7412 | 0.7720 | 0.8122 | 0.9093 |
| enoi_lklg | 0.7228 | 0.7557 | 0.7993 | 0.8972 |
| lklg | 0.7734 | 0.7572 | 0.7144 | 0.6149 |

## Cost
| method | params | ms / field | peak MB |
|---|---|---|---|
| climatology | 0 | 0.00 | 1204 |
| persistence | 0 | 0.01 | 1204 |
| linear_kf | 0 | 0.43 | 1205 |
| enoi | 0 | 11.38 | 1205 |
| enoi_lklg | 0 | 15.46 | 1205 |
| lklg | 565533 | 6.77 | 1205 |