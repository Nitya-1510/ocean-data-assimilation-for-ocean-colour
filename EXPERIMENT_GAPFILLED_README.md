# Experiment 2: cloud-removed (gap-filled) satellite data

**Question:** many ocean-colour products are already "cloud-free" because an algorithm filled the cloudy pixels before anyone assimilates them.
How does the trained model behave when its observations are such a product instead of raw clear-sky pixels?

**No retraining.** The script loads `checkpoints/<run.name>_best.pt` and runs the same test sequences, truth and cloud masks as the evaluation stage
with four kinds of observations:

| Observations | What the model is given |
|---|---|
| `cloudy` | raw clear-sky pixels only (reproduces the normal LKLG evaluation) |
| `filled_spatial` | the cloudy field gap-filled day by day (Gaussian-weighted neighbours); every ocean pixel observed |
| `filled_eof` | gap-filled with a low-rank EOF fit over the window (DINEOF-style); every ocean pixel observed |
| `clean` | no clouds: truth + noise at every ocean pixel (the best case) |

The model is not told which pixels were filled, so the filled values are trusted like real ones. That is the test: filling errors are smooth and
structured, not the white noise the gain was trained on. The gap-filled products are also scored on their own (no model), so you can separate
"how good is the cloud removal" from "what the model does with it".

## Run (branch `experiment/gapfilled-obs`)
```powershell
python -m pytest -q tests/test_gapfill.py
python scripts/run_gapfilled_experiment.py --config configs/real.yaml
start results\experiment_gapfilled.md
```
Same number of pixels as in training: add `--n_max 512`. Outputs: `results/experiment_gapfilled.json`, `.csv`, `.md`.

## How to read it
- Cloud-free is the best case; cloudy is the normal setting. A filled version that lands between them means the model gains from the filled pixels.
- A filled version that is worse than cloudy means the filling errors hurt: the model trusts the filled pixels as much as real ones.
- Coverage should be near 0.683 (1σ) and 0.954 (2σ). A drop means the model became overconfident.
- The EOF fill uses days before and after inside the window (like a real product); the spatial fill uses one day only.
