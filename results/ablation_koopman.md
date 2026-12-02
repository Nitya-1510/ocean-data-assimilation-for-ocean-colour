## Assimilation scores, cloud cover 10%

| Variant | RMSE | Bias | ACC | Cov 1σ | Cov 2σ | Bloom F1 | Params | ms/field |
|---|---|---|---|---|---|---|---|---|
| Full Koopman LKLG (stable, exact) | 0.196 | -0.020 | 0.970 | 0.715 | 0.919 | 0.896 | 566,685 | 8.8 |
| Unstable Koopman (unconstrained K) | 0.954 | -0.042 | 0.755 | 0.393 | 0.574 | 0.691 | 562,589 | 8.4 |
| Unconstrained MLP latent update | 0.206 | 0.020 | 0.966 | 0.735 | 0.926 | 0.891 | 576,093 | 7.0 |

## Assimilation scores, cloud cover 30%

| Variant | RMSE | Bias | ACC | Cov 1σ | Cov 2σ | Bloom F1 | Params | ms/field |
|---|---|---|---|---|---|---|---|---|
| Full Koopman LKLG (stable, exact) | 0.216 | -0.021 | 0.964 | 0.694 | 0.907 | 0.888 | 566,685 | 8.8 |
| Unstable Koopman (unconstrained K) | 1.012 | -0.040 | 0.733 | 0.380 | 0.562 | 0.672 | 562,589 | 8.4 |
| Unconstrained MLP latent update | 0.231 | 0.022 | 0.956 | 0.722 | 0.916 | 0.885 | 576,093 | 7.0 |

## Assimilation scores, cloud cover 50%

| Variant | RMSE | Bias | ACC | Cov 1σ | Cov 2σ | Bloom F1 | Params | ms/field |
|---|---|---|---|---|---|---|---|---|
| Full Koopman LKLG (stable, exact) | 0.286 | -0.013 | 0.935 | 0.672 | 0.890 | 0.836 | 566,685 | 8.8 |
| Unstable Koopman (unconstrained K) | 1.205 | 0.001 | 0.656 | 0.349 | 0.518 | 0.583 | 562,589 | 8.4 |
| Unconstrained MLP latent update | 0.317 | 0.010 | 0.917 | 0.679 | 0.884 | 0.822 | 576,093 | 7.0 |

## Assimilation scores, cloud cover 80%

| Variant | RMSE | Bias | ACC | Cov 1σ | Cov 2σ | Bloom F1 | Params | ms/field |
|---|---|---|---|---|---|---|---|---|
| Full Koopman LKLG (stable, exact) | 0.437 | -0.005 | 0.842 | 0.551 | 0.810 | 0.709 | 566,685 | 8.8 |
| Unstable Koopman (unconstrained K) | 1.439 | 0.100 | 0.519 | 0.272 | 0.437 | 0.448 | 562,589 | 8.4 |
| Unconstrained MLP latent update | 0.492 | -0.023 | 0.800 | 0.544 | 0.795 | 0.685 | 576,093 | 7.0 |

## Forecast-only RMSE by lead time (days), starting from the true field

| Variant | day 1 | day 3 | day 5 | day 10 | day 20 | day 30 | max Re(λ) of K | max abs(z) |
|---|---|---|---|---|---|---|---|---|
| Full Koopman LKLG (stable, exact) | 0.382 | 0.565 | 0.654 | 0.721 | 0.699 | 0.742 | -0.077 | 15.478 |
| Unstable Koopman (unconstrained K) | 0.399 | 0.589 | 0.664 | 0.873 | 2.899 | 5.081 | 0.186 | 6173.637 |
| Unconstrained MLP latent update | 0.351 | 0.580 | 0.675 | 0.753 | 0.793 | 2.564 | - | 278086944.000 |

A stable Koopman model has max Re(λ) below 0 (at most -eps). Positive values, or a huge max abs(z), mean the latent can blow up. Coverage should be near 0.683 (1σ) and 0.954 (2σ).