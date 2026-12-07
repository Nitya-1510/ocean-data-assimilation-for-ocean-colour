## RMSE
| method | gap 10% | gap 30% | gap 50% | gap 80% |
|---|---|---|---|---|
| climatology | 0.9220 | 0.9220 | 0.9220 | 0.9220 |
| persistence | 0.1630 | 0.1730 | 0.2433 | 0.4682 |
| linear_kf | 0.4247 | 0.4460 | 0.4722 | 0.5315 |
| enoi | 0.2049 | 0.2674 | 0.3473 | 0.4626 |
| enoi_lklg | 0.1622 | 0.2064 | 0.2874 | 0.4491 |
| lklg | 0.2006 | 0.2271 | 0.2986 | 0.4615 |

## Coverage (1 sigma)
| method | gap 10% | gap 30% | gap 50% | gap 80% |
|---|---|---|---|---|
| climatology | nan | nan | nan | nan |
| persistence | nan | nan | nan | nan |
| linear_kf | 0.5568 | 0.5454 | 0.5334 | 0.4959 |
| enoi | 0.6770 | 0.6873 | 0.7197 | 0.7775 |
| enoi_lklg | 0.7166 | 0.7333 | 0.7630 | 0.7920 |
| lklg | 0.6800 | 0.6598 | 0.6331 | 0.5262 |

## Bloom detection (pixel above threshold): F1
| method | gap 10% | gap 30% | gap 50% | gap 80% |
|---|---|---|---|---|
| climatology | nan | nan | nan | nan |
| persistence | 0.9128 | 0.9087 | 0.8640 | 0.7245 |
| linear_kf | 0.6782 | 0.6664 | 0.6547 | 0.6309 |
| enoi | 0.8921 | 0.8692 | 0.8143 | 0.7094 |
| enoi_lklg | 0.9174 | 0.9019 | 0.8536 | 0.7299 |
| lklg | 0.8975 | 0.8895 | 0.8286 | 0.6841 |

## Bloom detection: precision
| method | gap 10% | gap 30% | gap 50% | gap 80% |
|---|---|---|---|---|
| climatology | nan | nan | nan | nan |
| persistence | 0.9108 | 0.9060 | 0.8598 | 0.7446 |
| linear_kf | 0.7733 | 0.7502 | 0.7420 | 0.6752 |
| enoi | 0.9095 | 0.8848 | 0.8378 | 0.7286 |
| enoi_lklg | 0.9306 | 0.9142 | 0.8766 | 0.7811 |
| lklg | 0.9149 | 0.9031 | 0.8633 | 0.7861 |

## Bloom detection: recall
| method | gap 10% | gap 30% | gap 50% | gap 80% |
|---|---|---|---|---|
| climatology | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| persistence | 0.9147 | 0.9113 | 0.8682 | 0.7055 |
| linear_kf | 0.6040 | 0.5994 | 0.5858 | 0.5921 |
| enoi | 0.8754 | 0.8541 | 0.7921 | 0.6911 |
| enoi_lklg | 0.9046 | 0.8900 | 0.8318 | 0.6851 |
| lklg | 0.8808 | 0.8764 | 0.7966 | 0.6055 |

## Cost
| method | params | ms / field | peak MB |
|---|---|---|---|
| climatology | 0 | 0.04 | 72 |
| persistence | 0 | 0.05 | 72 |
| linear_kf | 0 | 2.29 | 72 |
| enoi | 0 | 7.22 | 87 |
| enoi_lklg | 0 | 11.32 | 87 |
| lklg | 566685 | 7.77 | 73 |