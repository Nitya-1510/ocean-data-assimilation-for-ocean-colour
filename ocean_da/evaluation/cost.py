"""
cost.py -- how expensive is each method? Reported next to accuracy, because the project's claim is
"comparable accuracy at much lower cost".

  params    : trainable parameters (0 for non-learned baselines)
  ms_field  : milliseconds per FIELD per cycle, measured with batch size 1 over several cycles
  peak_mb   : peak memory during that run (CUDA peak, or process size on CPU -- coarse on CPU)
"""
import torch

from ..da.cycle import make_obs_seq
from ..utils import Timer, peak_memory_mb


@torch.no_grad()
def measure_cost(method, data, cfg, gap=0.5, L=6, reps=3):
    st = torch.as_tensor(data.starts("test", L, 1), device=data.device)
    x, u, _ = data.gather(st, L)
    g = torch.Generator(device=data.device).manual_seed(3)
    obs = make_obs_seq(x, data.ocean, cfg.data.obs_noise, cfg.data.n_max, gap, g)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        state = method.init_state(x[:, 0] * 0, u[:, 0])
        with Timer() as t:
            for k in range(L):
                _, state = method.step(state, u[:, k], obs[k])
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        ts.append(t.ms / L)
    params = sum(p.numel() for p in method.parameters()) if hasattr(method, "parameters") else 0
    return {"params": params, "ms_field": min(ts), "peak_mb": peak_memory_mb()}
