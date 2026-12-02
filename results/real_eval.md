## RMSE
| method | gap 10% | gap 30% | gap 50% | gap 80% |
|---|---|---|---|---|
| climatology | 0.9220 | 0.9220 | 0.9220 | 0.9220 |
| persistence | 0.1630 | 0.1730 | 0.2433 | 0.4682 |
| linear_kf | 0.4247 | 0.4460 | 0.4722 | 0.5315 |
| enoi | 0.2049 | 0.2674 | 0.3473 | 0.4626 |
| enoi_lklg | 0.1605 | 0.2034 | 0.2839 | 0.4442 |
| lklg | 0.2002 | 0.2207 | 0.2902 | 0.4558 |

## Coverage (1 sigma)
| method | gap 10% | gap 30% | gap 50% | gap 80% |
|---|---|---|---|---|
| climatology | nan | nan | nan | nan |
| persistence | nan | nan | nan | nan |
| linear_kf | 0.5568 | 0.5454 | 0.5334 | 0.4959 |
| enoi | 0.6770 | 0.6873 | 0.7197 | 0.7775 |
| enoi_lklg | 0.7188 | 0.7354 | 0.7641 | 0.7927 |
| lklg | 0.7377 | 0.7203 | 0.6913 | 0.5668 |

## Bloom detection (pixel above threshold): F1
| method | gap 10% | gap 30% | gap 50% | gap 80% |
|---|---|---|---|---|
| climatology | nan | nan | nan | nan |
| persistence | 0.9128 | 0.9087 | 0.8640 | 0.7245 |
| linear_kf | 0.6782 | 0.6664 | 0.6547 | 0.6309 |
| enoi | 0.8921 | 0.8692 | 0.8143 | 0.7094 |
| enoi_lklg | 0.9184 | 0.9030 | 0.8532 | 0.7290 |
| lklg | 0.8947 | 0.8902 | 0.8367 | 0.6949 |

## Bloom detection: precision
| method | gap 10% | gap 30% | gap 50% | gap 80% |
|---|---|---|---|---|
| climatology | nan | nan | nan | nan |
| persistence | 0.9108 | 0.9060 | 0.8598 | 0.7446 |
| linear_kf | 0.7733 | 0.7502 | 0.7420 | 0.6752 |
| enoi | 0.9095 | 0.8848 | 0.8378 | 0.7286 |
| enoi_lklg | 0.9312 | 0.9133 | 0.8818 | 0.7824 |
| lklg | 0.9140 | 0.9054 | 0.8728 | 0.7804 |

## Bloom detection: recall
| method | gap 10% | gap 30% | gap 50% | gap 80% |
|---|---|---|---|---|
| climatology | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| persistence | 0.9147 | 0.9113 | 0.8682 | 0.7055 |
| linear_kf | 0.6040 | 0.5994 | 0.5858 | 0.5921 |
| enoi | 0.8754 | 0.8541 | 0.7921 | 0.6911 |
| enoi_lklg | 0.9060 | 0.8931 | 0.8264 | 0.6825 |
| lklg | 0.8763 | 0.8754 | 0.8036 | 0.6263 |

## Cost
| method | params | ms / field | peak MB |
|---|---|---|---|
| climatology | 0 | 0.10 | 72 |
| persistence | 0 | 0.05 | 72 |
| linear_kf | 0 | 2.65 | 72 |
| enoi | 0 | 6.25 | 87 |
| enoi_lklg | 0 | 12.32 | 87 |
| lklg | 566685 | 13.43 | 73 |