# LKLG demo (front end)

Shows the trained model working on test days it never saw: truth, satellite view with clouds, the model's
reconstruction, error map, uncertainty map, and a live error comparison against the baselines.

## Option A: live (the page talks to your trained model)
From the project root (the folder that contains run.py), with your venv active:
    python run.py --config configs/lklg_medium.yaml --stage train     # once, if checkpoints/medium_best.pt is missing
    python demo/server.py
Open http://localhost:8000 in a browser. Move the cloud slider, press "Run model" or "New clouds".
Nothing extra to install (the server uses only the Python standard library).
Use another config:  set DEMO_CONFIG=configs/lklg.yaml   (PowerShell: $env:DEMO_CONFIG="configs/lklg.yaml")
Use another port:    $env:PORT=8123

## Option B: offline file for the presentation
    python demo/export_static.py
creates demo/static_demo.html. Double-click it: works with no Python, no internet, on any laptop.
(It holds precomputed results for 10/30/50/80/90 % clouds.)

## How the pieces connect
browser (index.html)  --HTTP/JSON-->  server.py  -->  core.py  -->  your project:
  load_best (checkpoint) + OceanData (dataset) + build_methods (LKLG + baselines) + run_cycle (the same loop as evaluation)
Endpoints: GET /api/info, GET /api/run?start=<day>&gap=<0..0.9>&seed=<n>
To use REAL data later: build data/processed/dataset.npz with scripts/build_dataset.py, set data.source: real in the config.
The page needs no change.

## Two pages
- `index.html` — dashboard: maps, simulation, error chart, comparison, metrics.
- `how-it-works.html` — the model flow, results tabs, run/deploy notes.
Live: `python demo/server.py` (serves both). Offline: `python demo/export_static.py` writes `demo/site/` (open `site/index.html`; keep both files together).
