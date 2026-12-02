# Branch `ablation/learned-gain`: Ablation 1, is the learned gain needed?

The learned gain is the central novelty of LKLG. It replaces the Kalman gain (and its N×N covariance matrix) with a small attention network that turns the observation innovations into a latent correction. This branch adds the code to test that claim: the same model is trained and tested with the gain swapped for simpler or classical alternatives.

## The question each variant answers

| Variant | Correction `Δz` | Question it answers |
|---|---|---|
| `full` | attention network with memory tokens, low-rank `U(z_b)(Vᵀd)` | Reference LKLG |
| `none` | `0`, so analysis = background | Does correcting with observations matter at all? |
| `identity` | `W · Σᵢ φ(xᵢ) dᵢ / √n` (fixed Fourier basis of pixel position, one learned linear map) | Is attention needed, or does a simple linear correction suffice? |
| `dense` | `K · d_grid`, with `K` a full learned `r × N` matrix | Does low rank cost accuracy, and what does it save in memory and time? |
| `kalman` | classical reduced-order Kalman gain in the same latent space (no learned parameters) | Does the learned gain beat a classical gain under cloud gaps? |
| `no_memory` | attention gain, but the memory tokens are removed (the observation tokens are pooled directly) | Is the memory mechanism needed? |

How the latent Kalman gain is built: `Δz = (P⁻¹ + HzᵀR⁻¹Hz)⁻¹ HzᵀR⁻¹ d`, which equals `P Hzᵀ(Hz P Hzᵀ + R)⁻¹ d`.
- `Hz` comes from a linear observation operator `D` (field ≈ `D z`), fitted by ridge regression on training data.
- `P` is the latent forecast-error covariance, estimated from `z_b − z_true` on training days.
- `R = σ²I`, with σ the observation noise from the config.

## What changed in the code

| File | Change |
|---|---|
| `config.py` | New `model.gain_type` (`attention`, `none`, `identity`, `dense`, `kalman`) and `model.use_memory`. Existing configs behave as before. |
| `ocean_da/models/gain.py` | `GainNetwork` accepts `use_memory`. New `IdentityGain`, `DenseGain`, `KalmanGain` and a `build_gain()` factory. |
| `ocean_da/models/lklg.py` | Builds the gain through `build_gain()`. The refiner is built only when a gain exists. |
| `ocean_da/training/fit_kalman.py` | New. Fits `D` and `P` for the Kalman variant. |
| `ocean_da/evaluation/evaluate.py` | Adds 2σ coverage (`coverage2`) next to the existing 1σ coverage. |
| `scripts/run_ablation_gain.py` | New. Trains and tests every variant, writes the reports. |
| `tests/test_gain_variants.py` | New. 5 tests (see below). |

## How to run

From the project folder, with the environment active:

```powershell
python -m pytest -q tests                     # expect: 15 passed

# quick check that the pipeline works (numbers are not final)
python scripts/run_ablation_gain.py --config configs/real.yaml --set train.steps_forecast=300 train.steps_assim=300 train.steps_finetune=100 --scaling

# the real run
python scripts/run_ablation_gain.py --config configs/real.yaml --scaling
```

Options:
- `--variants full none kalman` runs only some variants.
- `--isolate` switches the refiner off in every variant, so only the gain differs. The refiner also uses the observations, so by default it can soften the differences between gains.
- `--retrain-stage1` retrains the shared forecast model instead of reusing the saved one.
- `--scaling` also measures the gain's parameters, memory and time at several grid sizes.

## How the experiment is run

- Stage 1 (forecast only) does not involve the gain, so it is trained once and shared by every variant. It is saved as `checkpoints/abl_gain_stage1_<run name>.pt`.
- Each variant then runs the same stage 2 (assimilation) and stage 3 (fine-tune) training and the same evaluation on identical test sequences and cloud masks.
- `none` is not trained after stage 1, because it applies no correction.
- For `kalman`, the statistics `D` and `P` are fitted before each training phase and again after the best checkpoint is loaded, so they match the weights being tested.

## Outputs

Written to `results/`:
- `ablation_gain.md`: one table per cloud level, plus the grid-size table with `--scaling`.
- `ablation_gain.csv`: the same data in long form.
- `ablation_gain.json`: everything, including all metrics.

For every variant and cloud level: RMSE, bias, anomaly correlation (ACC), 1σ and 2σ coverage. Also the total parameters, gain parameters, gain buffer memory, milliseconds per field and peak memory.

How to read them:
- Coverage should be near 0.683 (1σ) and 0.954 (2σ). Far below means over-confident.
- Bias near 0 is best.
- The target result: the learned gain improves accuracy and coverage, while its memory stays roughly constant as the grid grows. `dense` and `kalman` grow with the number of grid points N.

## Tests (`tests/test_gain_variants.py`)

1. Every gain returns the right shape, does not depend on the order of the observations, and does not depend on padding.
2. The Kalman gain matches the textbook formula `P Hᵀ (H P Hᵀ + R)⁻¹ d`.
3. An unfitted Kalman gain returns 0.
4. The model builds for every `gain_type`, and `use_memory=False` removes the memory tokens.
5. With `gain_type=none`, the analysis equals the background.

## Limits to keep in mind

- The Kalman variant uses a linear surrogate of the decoder, so it is an approximation of a classical filter, not an exact one.
- Peak memory is coarse on CPU. Use a GPU run for meaningful numbers.
- Results come from one training seed. Repeating with several seeds would give error bars.

## Results (fill in after the run)

| Variant | RMSE | Bias | ACC | Cov 1σ | Cov 2σ | Gain params | ms/field |
|---|---|---|---|---|---|---|---|
| full | | | | | | | |
| none | | | | | | | |
| identity | | | | | | | |
| dense | | | | | | | |
| kalman | | | | | | | |
| no_memory | | | | | | | |
