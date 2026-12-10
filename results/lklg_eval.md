## RMSE
| method | gap 10% | gap 30% | gap 50% | gap 80% |
|---|---|---|---|---|
| climatology | 0.9430 | 0.9430 | 0.9430 | 0.9430 |
| persistence | 0.1620 | 0.1623 | 0.1733 | 0.4528 |
| linear_kf | 0.0844 | 0.0871 | 0.0915 | 0.1105 |
| enoi | 0.0760 | 0.1135 | 0.1503 | 0.2036 |
| enoi_lklg | 0.0819 | 0.1333 | 0.1872 | 0.2792 |
| lklg | 0.0717 | 0.0782 | 0.0885 | 0.1462 |

## Coverage (1 sigma)
| method | gap 10% | gap 30% | gap 50% | gap 80% |
|---|---|---|---|---|
| climatology | nan | nan | nan | nan |
| persistence | nan | nan | nan | nan |
| linear_kf | 0.6183 | 0.6101 | 0.6034 | 0.5536 |
| enoi | 0.7386 | 0.7703 | 0.8106 | 0.9083 |
| enoi_lklg | 0.7241 | 0.7519 | 0.7905 | 0.8870 |
| lklg | 0.7181 | 0.6958 | 0.6503 | 0.4676 |

## Bloom detection (pixel above threshold): F1
| method | gap 10% | gap 30% | gap 50% | gap 80% |
|---|---|---|---|---|
| climatology | nan | nan | nan | nan |
| persistence | 0.9244 | 0.9261 | 0.9204 | 0.7861 |
| linear_kf | 0.9637 | 0.9625 | 0.9611 | 0.9532 |
| enoi | 0.9700 | 0.9598 | 0.9452 | 0.9158 |
| enoi_lklg | 0.9691 | 0.9535 | 0.9361 | 0.8885 |
| lklg | 0.9736 | 0.9701 | 0.9659 | 0.9351 |

## Bloom detection: precision
| method | gap 10% | gap 30% | gap 50% | gap 80% |
|---|---|---|---|---|
| climatology | nan | nan | nan | nan |
| persistence | 0.9252 | 0.9264 | 0.9145 | 0.8174 |
| linear_kf | 0.9684 | 0.9672 | 0.9663 | 0.9580 |
| enoi | 0.9694 | 0.9578 | 0.9437 | 0.9022 |
| enoi_lklg | 0.9695 | 0.9543 | 0.9355 | 0.8859 |
| lklg | 0.9763 | 0.9741 | 0.9709 | 0.9464 |

## Bloom detection: recall
| method | gap 10% | gap 30% | gap 50% | gap 80% |
|---|---|---|---|---|
| climatology | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| persistence | 0.9236 | 0.9258 | 0.9263 | 0.7571 |
| linear_kf | 0.9590 | 0.9578 | 0.9560 | 0.9483 |
| enoi | 0.9705 | 0.9618 | 0.9467 | 0.9300 |
| enoi_lklg | 0.9687 | 0.9528 | 0.9367 | 0.8910 |
| lklg | 0.9709 | 0.9661 | 0.9609 | 0.9240 |

## Cost
| method | params | ms / field | peak MB |
|---|---|---|---|
| climatology | 0 | 0.09 | 88 |
| persistence | 0 | 0.16 | 88 |
| linear_kf | 0 | 10.20 | 89 |
| enoi | 0 | 12.75 | 102 |
| enoi_lklg | 0 | 22.69 | 102 |
| lklg | 565533 | 30.69 | 89 |