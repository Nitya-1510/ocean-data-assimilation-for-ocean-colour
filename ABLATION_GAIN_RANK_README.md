# Ablation 4: gain rank (is the low-rank correction a real design choice?)

The attention gain corrects the latent state with `dz = U(z_b) (V^T d)`, where `U` is r x r'. Here the rank r' is varied
and compared with a dense gain (a full r x N linear map from the innovation to the latent state).

| Variant | Gain |
|---|---|
| `rank_1`, `rank_4`, `rank_8`, `rank_16`, `rank_32` (default), `rank_64` (r' = r) | attention gain with that rank |
| `dense` | full r x N gain, no low-rank structure |

Forecast pre-training (stage 1) never uses the gain, so it is trained once and shared; each variant then trains stages 2 and 3
from the same start. Same data, seeds, cloud masks and noise.

Reported: RMSE, bias, ACC, coverage 1σ / 2σ for every cloud level; total and gain parameters; gain memory (MB); peak memory; ms per cycle.
The results file also has a table of how the gain size scales with the grid: the dense gain grows with the number of pixels,
the attention gain does not. At your 32 x 32 grid the dense gain is actually the smaller one, so the cost argument for low rank
shows at larger grids; the accuracy comparison at your grid size is still valid.

## Run (branch `ablation/gain-rank-sweep`)
```powershell
python -m pytest -q tests/test_gain_rank.py
python scripts/run_ablation_gain_rank.py --config configs/real.yaml
start results\ablation_gain_rank.md
```
Faster first look: add `--set train.steps_forecast=300 train.steps_assim=300 train.steps_finetune=100`.
A few variants only: `--variants rank_4 rank_16 dense`. Earlier results are merged, not overwritten; the file is saved after each variant.
