# LKLG on Bay of Bengal chlorophyll: how to run everything

This guide takes you from a fresh checkout to the full results dashboard running in your browser. Commands are for Windows PowerShell, run from the project folder (the one that contains `run.py`).

## 0. One-time setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

For a CUDA GPU, install the matching PyTorch build from pytorch.org first, then the rest of the requirements. CPU also works, just slower.

## 1. Pick a config

| Config | Data | Run name (results file prefix) |
|---|---|---|
| `configs/lklg_medium.yaml` | synthetic | `medium` |
| `configs/real.yaml` | real Bay of Bengal | `real` |

**Use the same `--config` in every command.** Each config writes its own checkpoint and results files. Mixing configs is the most common reason the dashboard shows no metrics.

## 2. Real data (skip for the synthetic demo)

```powershell
copernicusmarine login
python scripts/download_phy.py
python scripts/download_bgc.py
python scripts/build_dataset.py --out data/processed/real_dataset.npz
python scripts/view_dataset.py        # optional: prints a summary and saves dataset_view.png
```

VIIRS is optional. If its download fails, skip it; the pipeline still works.

## 3. Train, evaluate, build the page

Stages are `data`, `train`, `eval`, `scaling`, `demo`, `all`.

Everything in one go:

```powershell
python run.py --config configs/real.yaml --stage all
```

Or one stage at a time:

```powershell
python run.py --config configs/real.yaml --stage train     # the trainer: forecast, assimilation, fine-tune
python run.py --config configs/real.yaml --stage eval      # writes results/real_eval.json (all metrics)
python run.py --config configs/real.yaml --stage scaling   # memory and time vs grid size
python run.py --config configs/real.yaml --stage demo      # builds the web page
```

Quick test with fewer steps:

```powershell
python run.py --config configs/real.yaml --stage train --set train.steps_assim=100
```

## 4. View the result as a locally hosted web page

**Option A: static page (no server)**

Open `demo\site\LKLG_demo.html` in your browser. It is a single file with both pages (main dashboard and "How it works"). Refresh with Ctrl+F5 after rebuilding.

**Option B: live local server (runs the model on request)**

```powershell
$env:DEMO_CONFIG="configs/real.yaml"
python demo/server.py
```

Then open http://localhost:8000. To use another port, set `$env:PORT=8080` first. Stop the server with Ctrl+C.

## 5. What you should see

- Map panels: truth, satellite, LKLG reconstruction, error, uncertainty.
- Error-over-time chart and the "Average error after warm-up" table (RMSE, ACC, F1).
- **ALL METRICS** table for every method at 10 / 30 / 50 / 80% cloud: RMSE, bias, ACC, coverage, precision, recall, F1, accuracy.

## 6. Troubleshooting

| Problem | Fix |
|---|---|
| "No evaluation results were found" | Run `--stage eval` with the same `--config`, then `--stage demo` again. The terminal shows a `[metrics]` line saying which file it read. |
| `invalid choice: 'evaluate'` | The stage is called `eval`. |
| Page says synthetic data | You ran `--stage demo` without `--config configs/real.yaml`. |
| Page looks old | Hard refresh with Ctrl+F5. |
| `CANNOT REACH MODEL SERVER` | Use the static file, or start `demo/server.py`. |
| Copernicus "Invalid credentials" | Activate the account on the Copernicus Marine site, then `copernicusmarine login` again. |

## 7. Output files

| File | Contents |
|---|---|
| `checkpoints/` | trained model weights |
| `results/real_eval.json` | all metrics per method and cloud level |
| `results/real_eval.md` | the same as a readable report |
| `results/real_scaling.csv` | memory and time vs grid size |
| `demo/site/LKLG_demo.html` | the finished dashboard |
