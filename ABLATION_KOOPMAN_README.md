# Branch `ablation/koopman-dynamics`: Ablation 2, are stable, exactly solved linear latent dynamics needed?

LKLG forecasts in a 64-number latent space with a stable linear Koopman model, solved exactly by a matrix exponential. This branch tests that design by swapping the dynamics for generic or unconstrained alternatives, and by removing the pieces around them (regulariser, forcing, drivers, bloom head, refiner).

This branch starts from `ablation/learned-gain`, so it includes the changes of Ablation 1.

## Variants

| Variant | What changes | Question answered |
|---|---|---|
| `full` | stable `K = S − Sᵀ − LLᵀ − εI`, matrix exponential | Reference |
| `no_reg` | Koopman regulariser (`train.lam_koopman`) set to 0 | Does the regulariser help long unrolls? |
| `unstable` | unconstrained matrix `K` | Does the stability constraint prevent blow-up in long forecasts? |
| `mlp` | `z' = z + MLP([z, u])` | Is structured linear dynamics necessary? |
| `gru` | `z' = GRUCell(u, z)` | Same question with a recurrent update |
| `no_forcing` | the driver term `Γu` is removed from the latent dynamics | Does the forcing term matter inside the dynamics? |
| `no_drivers` | all driver channels set to zero everywhere (encoder, forcing, decoder, bloom head) | Do temperature, salinity, height and currents help predict chlorophyll at all? |
| `no_bloom` | nonlinear bloom head off | Does the nonlinear head recover what linear dynamics miss? |
| `no_bloom_refiner` | bloom head and refiner both off | Do the bloom head and refiner together compensate for the linear limit? |

`no_forcing` and `no_drivers` are separate on purpose. The drivers also reach the model through the encoder, decoder and bloom head, so removing only `Γu` does not remove the drivers.

## Code changes

| File | Change |
|---|---|
| `config.py` | New `model.dynamics` (`koopman`, `unstable`, `mlp`, `gru`), `model.use_forcing`, `model.dyn_hidden` |
| `ocean_da/models/koopman.py` | Shared matrix-exponential step. New `UnstableKoopman`, `MLPDynamics`, `GRUDynamics`, `build_dynamics()`. `KoopmanDynamics` accepts `use_forcing`. |
| `ocean_da/models/lklg.py` | Builds the dynamics through `build_dynamics()`. New `latent_forcing()` (returns `None` when the forcing term is off). |
| `ocean_da/da/losses.py` | The Koopman regulariser is skipped for dynamics that have no `K` |
| `ocean_da/training/fit_kalman.py` | Uses `latent_forcing()` |
| `scripts/run_ablation_koopman.py` | New runner |
| `tests/test_dynamics_variants.py` | New, 6 tests |

## How to run

```powershell
python -m pytest -q tests                      # expect: 21 passed

# one or two variants at a time (recommended)
python scripts/run_ablation_koopman.py --config configs/real.yaml --variants full unstable

# quick pipeline check
python scripts/run_ablation_koopman.py --config configs/real.yaml --variants full no_reg --set train.steps_forecast=300 train.steps_assim=300 train.steps_finetune=100

# everything (long: every variant trains from scratch through all three stages)
python scripts/run_ablation_koopman.py --config configs/real.yaml
```

Results of earlier runs are kept and merged, so you can run the variants in several sessions. Use `--fresh` to start over. The files are saved after every variant, so stopping early is safe.

## Outputs

`results/ablation_koopman.md`, `.csv` and `.json`:
- Assimilation scores per cloud level: RMSE, bias, ACC, 1σ and 2σ coverage, bloom-detection F1, parameters, time.
- Forecast-only RMSE at several lead times, starting from the true field with no observations. This is where stability matters.
- Stability numbers: the largest real part of the eigenvalues of `K` (stable models are below 0), and the largest latent magnitude during the forecast. A huge value means blow-up.

## How to read the results

- The key comparison is `full` against `unstable`, `mlp` and `gru`: both the assimilation scores and the long-lead forecast RMSE.
- `no_bloom` and `no_bloom_refiner` against `full` show whether the nonlinear parts compensate for the linear dynamics during strong blooms. Look at bloom F1 and recall.
- `no_drivers` against `full` shows whether the physical drivers improve the chlorophyll forecast.

## Limits

- The quick test in the sandbox used 8 training steps, so its numbers mean nothing. Real conclusions need the full training.
- One training seed. Several seeds would give error bars.
- Bloom F1 can be empty (`-`) if no pixel exceeds the bloom threshold in the test period.
- Forecast lead times beyond the length of your test block are skipped automatically.
