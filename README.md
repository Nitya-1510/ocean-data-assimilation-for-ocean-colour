# ocean_latent_da — LKLG: a covariance-free neural data-assimilation system for ocean colour

**LKLG = Latent Koopman Learned-Gain assimilator.** It forecasts chlorophyll-a in a short latent vector
with *linear, exactly-solved, stable* dynamics, and replaces the Kalman gain (which needs an N×N
covariance matrix) with a small attention network that outputs a low-rank correction. No N×N matrix is
ever built. Target region: Bay of Bengal. Intended use: research prototype (motivation: maritime
awareness for the Indian Navy; **open data only, no operational claim**).

> **Read this first — what is and is not verified**
> * The whole pipeline runs end-to-end on **synthetic** data and the 10 unit tests pass.
> * Real-data scripts (`scripts/download_*.py`, `build_dataset.py`) were written from the product
>   documentation but **never run against the live servers** (the authoring sandbox had no access).
>   Expect small fixes (dataset ids, dimension order). Each script says where to look.
> * Results in `results/` come from one short CPU run on synthetic data (single seed). They show the
>   code works; they are **not** publication numbers. Run the full config on your GPU, use several seeds.
> * Novelty is **not established**. Closest prior work: KalmanNet, Data Assimilation Networks, learned
>   ensemble filters (McCabe et al.), 4DVarNet, Neural-Koopman priors for DA (Frion et al.), hybrid ML
>   DA for marine BGC (Higgs et al.). Write "to our knowledge" and cite them.
> * The quantum layer is a **classical simulation** (2ⁿ amplitudes). It is slower, not faster. Report
>   accuracy / parameters / qubits / depth only; make **no** speed claim.

---------------------------------------------------------------------------------------------------

## 1. Install and quick run

```powershell
python -m venv .venv ; .venv\Scripts\activate
pip install -r requirements.txt            # torch: use the command from pytorch.org for your CUDA version
python -m pytest -q tests                  # 10 tests, ~2 s
python run.py --config configs/lklg_quick.yaml --stage all     # ~1-2 min smoke test (numbers will be poor)
python run.py --config configs/lklg.yaml --stage all           # full synthetic run (GPU recommended)
```
Device is chosen automatically (`run.device: auto` → CUDA if present). Override anything with
`--set section.key=value`, e.g. `--set train.steps_assim=4000 model.use_quantum=true`.

## 2. Order in which things run

```
 (optional, real data only)
 scripts/download_phy.py ─┐
 scripts/download_bgc.py ─┼─> scripts/build_dataset.py ─> data/processed/dataset.npz
 scripts/download_viirs.py┘                                   │   (synthetic mode makes this file itself)
                                                              ▼
 run.py --stage data  →  --stage train  →  --stage eval  →  --stage scaling      (or --stage all)
        │                    │                 │                 │
   dataset.npz      stage 1 forecast       LKLG + 5 baselines   cost vs grid size
                    stage 2 assimilation   same masks & noise    (explicit-B vs
                    stage 3 long unroll    + calibration + cost   localised vs LKLG)
                    → checkpoints/<name>_best.pt
                                           → results/<name>_eval.{json,md}   → results/<name>_scaling.{csv,md}
```

## 3. One cycle, in words
1. **Forecast** – encode yesterday's analysis to latent `z` (r=64); `z_b = Φ z + Γ u` where Φ, Γ come from
   one matrix exponential of the stable matrix `K = S − Sᵀ − LLᵀ − εI`; decode to the background field.
2. **Innovation** – `d = observation − background` at the observed pixels.
3. **Learned gain** – observation tokens → memory tokens (attention) → `Δz = U(z_b)(Vᵀd)`; no covariance.
4. **Analysis** – `z_a = z_b + Δz`, decode, then the **Refiner** (dilated convs on the observation grid)
   fixes pixel-level detail that a 64-number latent cannot hold.
5. Outputs: analysis field, background field, per-pixel log-variance (uncertainty).

## 4. File-by-file

| file | what it does |
|---|---|
| `run.py` | Entry point: stages `data / train / eval / scaling / all`; reads a yaml config. |
| `config.py` | All settings as dataclasses (`DataCfg, ModelCfg, TrainCfg, EvalCfg, RunCfg`); yaml loading and `--set` overrides; typos in keys raise errors. |
| `configs/lklg.yaml`, `lklg_quick.yaml`, `lklg_medium.yaml` | Full, smoke-test and medium run settings. |
| `ocean_da/utils.py` | Seeding, device choice, Gaussian blur, `softclamp`, timer, peak memory, flushed printing. |
| **data/** | |
| `data/synthetic.py` | Synthetic ocean: travelling waves + driver-forced nonlinear blooms + AR(1) noise; makes the train/val/test blocks with gaps. |
| `data/masks.py` | Blob-shaped cloud masks with a chosen gap rate; land never observed. |
| `data/observations.py` | `ObsBatch` (list view for attention + grid view for convs/baselines), `build_obs`, `split_obs` (held-out observations). |
| `data/dataset.py` | Loads the `.npz` onto the device; window sampling by pure tensor indexing. |
| **models/** | |
| `models/encoder.py` | CNN encoders: field+drivers → latent `z`; drivers → forcing vector. |
| `models/koopman.py` | Stable linear latent dynamics solved with one `matrix_exp` (any lead time, no stepping). |
| `models/decoder.py` | Latent → field (mean, log-variance) with a skip from the previous analysis; optional nonlinear bloom head. |
| `models/heads.py` | Mean/log-variance head and the zero-initialised bloom head. |
| `models/gain.py` | **The learned gain** (Fourier-feature tokens, memory tokens, rank-r′ factors, optional quantum mixer). |
| `models/quantum_layer.py` | Optional simulated RY+CNOT circuit in pure PyTorch (differentiable). |
| `models/refiner.py` | Full-field dilated-conv correction; starts as identity. |
| `models/lklg.py` | Assembles everything; implements `init_state / step / forecast_step / reencode`. |
| `models/registry.py` | Name → model constructor. |
| **da/** | |
| `da/cycle.py` | `make_obs_seq` (one ObsBatch per day) and `run_cycle` (forecast → analyse, repeated). |
| `da/losses.py` | Gaussian NLL, MSE, Koopman regulariser, optional advection–diffusion penalty. |
| **baselines/** | |
| `baselines/persistence.py` | Persistence (carry latest observation forward) and climatology. |
| `baselines/linear_kf.py` | Reduced-order linear Kalman filter in EOF space (k×k covariance) — the classical reference. |
| `baselines/enoi.py` | Localised EnOI; `explicit_B=True` builds the full N×N matrix; `EnOILKLG` = EnOI analysis on the neural forecast. |
| **training/** | |
| `training/train_forecast.py` | Stage 1: forecast only (no observations). |
| `training/train_assimilation.py` | Stages 2–3: unrolled cycles with bad first guesses, random cloud gaps, validation, best checkpoint. |
| **evaluation/** | |
| `evaluation/metrics.py` | RMSE, bias, anomaly correlation, 1σ/2σ coverage. |
| `evaluation/evaluate.py` | Same sequences/masks/noise for all methods; OSSE and OSE (withheld pixels) modes. |
| `evaluation/calibration.py` | Coverage at 1σ/2σ and mean z² (is the uncertainty honest?). |
| `evaluation/cost.py` | Parameters, ms per field-cycle, peak memory. |
| `evaluation/scaling.py` | **Headline experiment**: cost vs grid size for explicit-B, localised EnOI and LKLG. |
| `reports/tables.py` | Markdown/CSV tables. |
| **scripts/** (real data) | |
| `scripts/download_phy.py` | Copernicus physics drivers (thetao, so, zos, uo, vo) via `copernicusmarine.subset`. |
| `scripts/download_bgc.py` | Copernicus BGC chlorophyll (`cmems_mod_glo_bgc-pft_anfc_0.25deg_P1D-m`, from 2021-11-01). |
| `scripts/download_viirs.py` | NOAA CoastWatch VIIRS chlorophyll (ERDDAP), yearly files. |
| `scripts/build_dataset.py` | Regrid to H×W, log10 + train-statistics normalisation, masks, chronological split → `dataset.npz`. |
| **tests/** | data/mask/obs consistency; Koopman stability and step consistency; quantum analytic checks; gain permutation + padding invariance; EnOI explicit-B = localised; cycle smoke / land zero / finite gradients. |

## 5. Real-data workflow (Bay of Bengal, Nov 2021 →)
```powershell
copernicusmarine login
python scripts/download_phy.py ; python scripts/download_bgc.py ; python scripts/download_viirs.py
python scripts/build_dataset.py --H 32 --W 32
python run.py --config configs/lklg.yaml --stage all --set data.source=real model.use_quantum=false
```
Two protocols: **OSSE** (truth = BGC model chlorophyll, observations = truth + synthetic clouds; fully
controlled) and **OSE** (observations = real VIIRS pixels, score on 20 % withheld pixels:
`--set eval.mode=ose`). Real dataset has 5 driver channels; set `data.n_drivers=5` and
`train.u_idx/v_idx` to the `uo/vo` channel indices (3, 4) if using the physics term. DINEOF-filled products are
reference only — never use them as observations or truth for scoring. The BGC chlorophyll dataset begins
2021-11-01, so "2019–2026" is not available for that product; VIIRS alone goes back further.

## 6. Experiments to run for a paper
1. Accuracy vs gap rate (RMSE, ACC, coverage) vs all baselines — 5+ seeds, report mean ± std.
2. **Scaling study** (`--stage scaling`) — memory/time vs N; the central claim.
3. Ablations: `model.use_refiner=false`, `use_bloom=false`, `use_gain=false`, `r` ∈ {16,32,64,128}, `rank_gain`, `heldout_frac`.
4. Optional: `model.use_quantum=true` (accuracy/params only).
5. Missing baselines you should add before submission: a ConvLSTM / U-Net forecast-only baseline and a
   published learned filter (e.g. KalmanNet-style) if the reviewers will expect them.

## 7. Known limitations
* Linear latent dynamics cap forecast skill for strongly nonlinear blooms (the bloom head and the
  refiner mitigate, not remove, this).
* The learned gain is trained on a specific noise level and observation operator (point values).
* Synthetic results say nothing about real-ocean performance.
* The linear-KF baseline is over-confident (coverage far below 68 %) — a property of the truncated model, reported as-is.

## 8. Measured results (synthetic data, ONE seed, CPU, 600+1500+400 steps) — `results/medium_eval.md`
RMSE of the analysis (lower is better), 16 test sequences × 15 scored cycles:

| method | gap 10% | gap 30% | gap 50% | gap 80% |
|---|---|---|---|---|
| persistence | 0.162 | 0.165 | 0.181 | 0.445 |
| linear KF (EOF, k=32) | 0.077 | 0.079 | **0.083** | **0.105** |
| EnOI (localised) | 0.075 | 0.112 | 0.145 | 0.201 |
| **LKLG (ours)** | **0.073** | **0.077** | 0.085 | 0.121 |

Honest reading: LKLG matches the strongest baseline at low/medium gaps and clearly beats EnOI as gaps
grow, but the reduced-order linear KF is better at 80 % gaps. The synthetic world is largely
linear-wave driven, which favours the linear KF; real ocean colour may differ. Cost scaling
(`results/medium_scaling.md`): explicit B grows as N² (20 MB at 48×48; 4 bytes × N²), the LKLG gain memory stays ~0.06 MB and its step time stays ~6.5 ms. Single seed, no
error bars: treat as a working prototype, not a result.
