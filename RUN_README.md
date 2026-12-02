# Run everything: copy and paste, in order

Open PowerShell in the project folder (the one containing `run.py`). Run each block top to bottom.

## 0. Setup (first time only)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Every later session, just activate the environment again:

```powershell
.venv\Scripts\Activate.ps1
```

## 1. Data setup

```powershell
copernicusmarine login
python scripts/download_phy.py
python scripts/download_bgc.py
python scripts/build_dataset.py --out data/processed/real_dataset.npz
```

Check the data (optional, saves `dataset_view.png`):

```powershell
python scripts/view_dataset.py
```

VIIRS is optional. If its download fails, skip it.

## 2. Training

```powershell
python run.py --config configs/real.yaml --stage train
```

This runs three phases (forecast, assimilation, fine-tune) and saves the best model to `checkpoints/`. It takes a while on GPU.

Quick test run with fewer steps:

```powershell
python run.py --config configs/real.yaml --stage train --set train.steps_forecast=100 train.steps_assim=100 train.steps_finetune=50
```

## 3. Metrics evaluation

```powershell
python run.py --config configs/real.yaml --stage eval
```

This writes `results/real_eval.json` and `results/real_eval.md`. The metrics are RMSE, bias, ACC, coverage, precision, recall, F1 and accuracy.

Optional, for the memory and time chart:

```powershell
python run.py --config configs/real.yaml --stage scaling
```

## 4. Show the dashboard

Build the page:

```powershell
python run.py --config configs/real.yaml --stage demo
```

Then open it:

```powershell
start demo\site\LKLG_demo.html
```

Or run it as a live local web server (open http://localhost:8000):

```powershell
$env:DEMO_CONFIG="configs/real.yaml"
python demo/server.py
```

Stop the server with Ctrl+C.

## Everything in one command (steps 2 to 4)

```powershell
python run.py --config configs/real.yaml --stage all
```

## If something goes wrong

- Always use the same `--config configs/real.yaml`. A different config writes different files.
- "No evaluation results were found": run step 3, then step 4 again.
- Stage names are exactly `data`, `train`, `eval`, `scaling`, `demo`, `all`.
- Page looks old: hard refresh with Ctrl+F5.
- Copernicus "Invalid credentials": activate your account on the Copernicus Marine website, then run `copernicusmarine login` again.
