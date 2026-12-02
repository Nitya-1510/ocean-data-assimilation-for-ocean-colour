"""metrics_data.py -- read results/<name>_eval.json and give the dashboard a clean version (NaN -> null)."""
import json
import math
import os


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def load_metrics(cfg):
    p = os.path.join(cfg.run.out_dir, f"{cfg.run.name}_eval.json")
    if not os.path.exists(p):
        import glob
        alt = sorted(glob.glob(os.path.join(cfg.run.out_dir, "*_eval.json")), key=os.path.getmtime)
        print(f"[metrics] {p} NOT FOUND. Found instead: {[os.path.basename(a) for a in alt] or 'nothing'}."
              " Run the evaluate stage with the SAME --config you pass to the demo stage.")
        return None
    print(f"[metrics] using {p}")
    d = json.load(open(p))
    return {"scores": _clean(d["scores"]), "thr": cfg.eval.bloom_thr}
