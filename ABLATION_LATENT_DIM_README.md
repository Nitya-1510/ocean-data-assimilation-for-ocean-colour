# Ablation 3: latent dimension (capacity vs cost)

**Question:** how big must the latent state r be? Accuracy should improve with r but with diminishing returns,
while LKLG stays far cheaper than EnOI with an explicit N x N covariance because the gain is low-rank.

Only `r` changes (16, 32, 64 = default, 128, optional 256). Each size is trained from scratch through all three
stages. The gain rank r' is capped at r (so r = 16 uses r' = 16). Same data, seeds, cloud masks and noise for every size.

## Reported for each r
- Analysis RMSE, bias, ACC, coverage at 1σ and 2σ (every cloud level)
- Forecast-only RMSE at 1, 3, 5 and 10 days (from the true field, no observations)
- Parameters, latent size, inference time per cycle (ms), peak memory (MB)
- Reference row: EnOI with the explicit N x N covariance B, measured the same way

## Run (from the project folder, branch `ablation/latent-dim-sweep`)
```powershell
python -m pytest -q tests/test_latent_dim.py
python scripts/run_ablation_latent_dim.py --config configs/real.yaml
python scripts/run_ablation_latent_dim.py --config configs/real.yaml --dims 256     # optional extra point
```
Shorter test run: add `--set train.steps_forecast=300 train.steps_assim=300 train.steps_finetune=100`.
One size at a time also works (`--dims 16`), and earlier results are merged, not overwritten.

## Results
`results/ablation_latent_dim.md`, `.csv`, `.json` (the file is saved after every size, so it is safe to stop early).

```powershell
start results\ablation_latent_dim.md
```
