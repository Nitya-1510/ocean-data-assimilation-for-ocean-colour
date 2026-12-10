## RMSE
| method | gap 10% | gap 30% | gap 50% | gap 80% |
|---|---|---|---|---|
| climatology | 0.9220 | 0.9220 | 0.9220 | 0.9220 |
| persistence | 0.1630 | 0.1730 | 0.2433 | 0.4682 |
| linear_kf | 0.4247 | 0.4460 | 0.4722 | 0.5315 |
| enoi | 0.2049 | 0.2674 | 0.3473 | 0.4626 |
| enoi_lklg | 0.1604 | 0.2018 | 0.2811 | 0.4480 |
| lklg | 0.2014 | 0.2207 | 0.2937 | 0.4486 |

## Coverage (1 sigma)
| method | gap 10% | gap 30% | gap 50% | gap 80% |
|---|---|---|---|---|
| climatology | nan | nan | nan | nan |
| persistence | nan | nan | nan | nan |
| linear_kf | 0.5568 | 0.5454 | 0.5334 | 0.4959 |
| enoi | 0.6770 | 0.6873 | 0.7197 | 0.7775 |
| enoi_lklg | 0.7193 | 0.7370 | 0.7646 | 0.7907 |
| lklg | 0.7171 | 0.6913 | 0.6684 | 0.5572 |

## Bloom detection (pixel above threshold): F1
| method | gap 10% | gap 30% | gap 50% | gap 80% |
|---|---|---|---|---|
| climatology | nan | nan | nan | nan |
| persistence | 0.9128 | 0.9087 | 0.8640 | 0.7245 |
| linear_kf | 0.6782 | 0.6664 | 0.6547 | 0.6309 |
| enoi | 0.8921 | 0.8692 | 0.8143 | 0.7094 |
| enoi_lklg | 0.9194 | 0.9032 | 0.8565 | 0.7309 |
| lklg | 0.8950 | 0.8890 | 0.8340 | 0.6898 |

## Bloom detection: precision
| method | gap 10% | gap 30% | gap 50% | gap 80% |
|---|---|---|---|---|
| climatology | nan | nan | nan | nan |
| persistence | 0.9108 | 0.9060 | 0.8598 | 0.7446 |
| linear_kf | 0.7733 | 0.7502 | 0.7420 | 0.6752 |
| enoi | 0.9095 | 0.8848 | 0.8378 | 0.7286 |
| enoi_lklg | 0.9312 | 0.9141 | 0.8838 | 0.7850 |
| lklg | 0.9345 | 0.9283 | 0.8915 | 0.8114 |

## Bloom detection: recall
| method | gap 10% | gap 30% | gap 50% | gap 80% |
|---|---|---|---|---|
| climatology | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| persistence | 0.9147 | 0.9113 | 0.8682 | 0.7055 |
| linear_kf | 0.6040 | 0.5994 | 0.5858 | 0.5921 |
| enoi | 0.8754 | 0.8541 | 0.7921 | 0.6911 |
| enoi_lklg | 0.9079 | 0.8926 | 0.8309 | 0.6838 |
| lklg | 0.8587 | 0.8529 | 0.7834 | 0.5999 |

## Cost
| method | params | ms / field | peak MB |
|---|---|---|---|
| climatology | 0 | 0.04 | 80 |
| persistence | 0 | 0.05 | 80 |
| linear_kf | 0 | 2.89 | 80 |
| enoi | 0 | 8.13 | 94 |
| enoi_lklg | 0 | 11.24 | 94 |
| lklg | 566685 | 10.81 | 81 |