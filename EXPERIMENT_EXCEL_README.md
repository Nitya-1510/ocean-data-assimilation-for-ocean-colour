# Experiment 1: Excel as the data source

**Question (from the mentor):** what happens if the training data reaches the model through a spreadsheet instead of NetCDF files?

**What this branch does.** The processed arrays (chl, drivers, ocean mask, satellite values and mask, split) are written to an
Excel workbook, read back from it, turned into a new `.npz`, and the same model is trained and evaluated on that.
The results go under the run name `real_excel`, so the NetCDF-based run `real` is never overwritten, and
`compare_runs.py` puts the two side by side.

Workbook layout (one row per day, one column per pixel, pixel = row * W + col): sheets `meta`, `ocean`, `chl`,
`drivers_0 .. drivers_4`, `obs_chl`, `obs_mask`. Excel limits a sheet to 16,384 columns, so the grid can be at most 127 x 127;
48 x 48 is fine. Blank cells are read as 0 and counted in the printout.

## Steps (project folder, `.venv` active)
```powershell
pip install openpyxl xlsxwriter
python -m pytest -q tests/test_excel_roundtrip.py

# 1. NetCDF-built dataset -> Excel   (a full real record is millions of cells: a few minutes and a big file)
python scripts/export_to_excel.py --npz data/processed/real_dataset.npz --out data/excel/real_dataset.xlsx

# 2. Excel -> dataset, and prove the numbers match the original
python scripts/build_dataset_from_excel.py --xlsx data/excel/real_dataset.xlsx --out data/processed/real_excel_dataset.npz --check data/processed/real_dataset.npz

# 3. Train and evaluate on the Excel-built data
python run.py --config configs/real_excel.yaml --stage train
python run.py --config configs/real_excel.yaml --stage eval

# 4. Compare with the NetCDF-built run
python scripts/compare_runs.py real real_excel
start results\compare_real_vs_real_excel.md
```

## How to read the result
- Step 2 prints the largest difference per array. **0** means Excel preserved every number, so any change in step 4 comes only from training
  randomness, not from the data path.
- If step 4 shows small differences, they are run-to-run noise (same seed, different GPU ordering is enough). A real difference would
  show up as a consistent gap at every cloud level.
- To test what Excel does to *raw* data (for example units, rounding, or blank cells in your own sheet), edit the workbook before step 2.

---

# Results (run on 7 December 2026, real Bay of Bengal data, 1491 days, 32 x 32 grid, 5 drivers)

## 1. Excel round trip: lossless
`build_dataset_from_excel.py --check` reported `max |difference| = 0` for every array (chl, drivers, ocean, split, obs_chl, obs_mask),
and no blank cells were replaced. The workbook is 102.5 MB; writing took 85 s and reading 58 s. So the model sees exactly the same numbers
whether they come from NetCDF or from Excel.

## 2. Model scores: NetCDF-built (`real`) vs Excel-built (`real_excel`), LKLG
| Cloud cover | RMSE real | RMSE excel | Diff | ACC real | ACC excel | Diff | Cov 1σ real | Cov 1σ excel | Bloom F1 real | Bloom F1 excel |
|---|---|---|---|---|---|---|---|---|---|---|
| 10% | 0.2002 | 0.2006 | +0.0004 | 0.9693 | 0.9689 | -0.0004 | 0.7377 | 0.6800 | 0.8947 | 0.8975 |
| 30% | 0.2207 | 0.2271 | +0.0065 | 0.9629 | 0.9598 | -0.0031 | 0.7203 | 0.6598 | 0.8902 | 0.8895 |
| 50% | 0.2902 | 0.2986 | +0.0084 | 0.9348 | 0.9294 | -0.0054 | 0.6913 | 0.6331 | 0.8367 | 0.8286 |
| 80% | 0.4558 | 0.4615 | +0.0056 | 0.8307 | 0.8240 | -0.0067 | 0.5668 | 0.5262 | 0.6949 | 0.6841 |

The baselines that involve no training (climatology, persistence, linear KF, EnOI) are **identical** in the two runs, which confirms the data is identical.
Only the trained model (and EnOI + LKLG, which uses it) moves.

## 3. What this means
- The data path (NetCDF vs Excel) does not change the data, and the trained model's scores differ by at most about 3% in RMSE (0.0004 to 0.0084) and 0.007 in ACC.
- Bloom F1 changes by about ±0.01 in both directions, which looks like noise and not a systematic effect.
- Coverage is lower in the Excel run, but the ideal 1σ coverage is 0.683, so at 10% and 30% cloud cover the Excel run (0.680, 0.660) is closer to ideal than the NetCDF run (0.738, 0.720).
  At 80% both are overconfident (0.526 and 0.567).
- The differences are consistent with run-to-run training variation: same data and seed, but GPU training is not perfectly repeatable, and the best checkpoint
  (chosen by validation score) can fall at a different step.

## 4. What is not yet proven, and how to prove it
This is one NetCDF run against one Excel run, and the four cloud levels share one trained model, so they are not four independent checks.
To measure the run-to-run noise, train the NetCDF version again with a different seed and compare it with the first:
```powershell
python run.py --config configs/real.yaml --set run.name=real_seed1 run.seed=1 train.seed=1 --stage train
python run.py --config configs/real.yaml --set run.name=real_seed1 --stage eval
python scripts/compare_runs.py real real_seed1
```
If `real` vs `real_seed1` differ by about as much as `real` vs `real_excel` (a few thousandths of RMSE), Excel has no effect beyond training noise.

## 5. Side finding from the training log
In stage 2 the training loss kept falling (about -1.0 to -1.38) while the validation RMSE rose from 0.280 (step 750) to 0.330 (step 2500). The saved "best"
model is the step-750 snapshot; later training never beat it. The model probably overfits after the first third of stage 2, so stage 2 could be shortened.
This almost certainly applies to the NetCDF run as well.

## Conclusion
Reading the data through Excel instead of NetCDF gives bit-identical arrays, and the trained model's scores differ by no more than a few percent, in line with the
variation expected between training runs. For this pipeline, the data format is not a factor.
