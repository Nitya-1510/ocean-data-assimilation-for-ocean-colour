"""
config.py -- every setting of the project in one place.

A config is a tree of small dataclasses (data / model / train / eval / run).
Priority, lowest to highest:
    1. the defaults written in this file
    2. a yaml file in configs/ (only the keys it mentions)
    3. --set section.key=value on the command line

    python run.py --config configs/lklg.yaml --set train.steps_assim=500 --set model.r=32

Rule of the project: no magic numbers inside other modules. If a number matters, it is a field here.
"""
from dataclasses import dataclass, field, is_dataclass
from typing import List

import yaml


@dataclass
class DataCfg:
    source: str = "synthetic"          # 'synthetic' (demo, no download) or 'real' (built by scripts/build_dataset.py)
    path: str = "data/processed/dataset.npz"   # where the processed dataset lives (same format for both sources)
    H: int = 32                        # synthetic grid height (real data: read from the file). Must be divisible by 4.
    W: int = 32                        # synthetic grid width.  Must be divisible by 4.
    T: int = 2500                      # synthetic days to generate (a long record prevents memorising)
    n_drivers: int = 3                 # synthetic driver channels (real data: thetao, so, zos, uo, vo -> 5)
    obs_noise: float = 0.1             # std of observation noise, in normalised units
    n_max: int = 512                   # max observations per cycle; if more pixels are visible, a random subset is used
    obs_source: str = "synthetic_cloud"  # 'synthetic_cloud' = random blob masks | 'real_cloud' = masks from the data file
    gap: int = 7                       # days left empty between train/val/test blocks (no leakage)


@dataclass
class ModelCfg:
    r: int = 64                        # latent size (the "64 numbers" a field is compressed to)
    r_u: int = 16                      # size of the latent forcing vector produced from the drivers
    c1: int = 16                       # conv channels, first level
    c2: int = 32                       # conv channels, second level
    d_tok: int = 64                    # token width inside the gain network
    mem_tokens: int = 16               # memory tokens (the learned stand-in for a covariance matrix)
    rank_gain: int = 32                # r': rank of the learned gain (how many numbers summarise all innovations)
    n_freq: int = 6                    # Fourier frequencies used to encode pixel coordinates
    heads: int = 4                     # attention heads
    stable_eps: float = 0.01           # extra damping in K; guarantees every latent mode decays at least this fast
    use_gain: bool = True              # ablation switch: False = forecast only (no assimilation at all)
    gain_type: str = "attention"       # learned-gain ablation: attention (full LKLG) | none | identity | dense | kalman
    use_memory: bool = True            # learned-gain ablation: False = no memory tokens (pool the observation tokens only)
    dynamics: str = "koopman"          # Koopman ablation: koopman (stable, exact) | unstable (unconstrained K) | mlp | gru
    use_forcing: bool = True           # Koopman ablation: False = no driver forcing term (Gamma u) in the latent dynamics
    dyn_hidden: int = 128              # hidden width of the 'mlp' latent update
    use_bloom: bool = True             # ablation switch: nonlinear bloom head
    use_refiner: bool = True           # ablation switch: full-field refiner (escapes the latent floor)
    c_ref: int = 24                    # refiner channels
    use_quantum: bool = False          # optional simulated quantum layer inside the gain network
    n_qubits: int = 6
    q_layers: int = 2


@dataclass
class TrainCfg:
    steps_forecast: int = 1500         # stage 1: forecast-only pretraining
    steps_assim: int = 2500            # stage 2: assimilation training
    steps_finetune: int = 800          # stage 3: longer unrolls, smaller learning rate
    batch: int = 16
    lr: float = 2e-3                   # stage 1 (forecast) learning rate
    lr_assim: float = 5e-4             # stage 2: lower, because back-propagating through cycles is touchy
    lr_finetune: float = 2e-4          # stage 3
    unroll: int = 4                    # cycles per training window in stages 1 and 2
    unroll_finetune: int = 8           # cycles per window in stage 3
    gap_min: float = 0.1               # random gap rate range during training
    gap_max: float = 0.9
    lam_forecast: float = 0.5          # weight of the background (forecast) loss
    lam_koopman: float = 1e-4          # weight of the K regulariser
    lam_phys: float = 0.0              # weight of the advection-diffusion penalty (meaningful for real data only)
    heldout_frac: float = 0.0          # >0: score on withheld observations instead of the full field (OSE-style training)
    u_idx: int = 0                     # driver channel holding eastward velocity (physics term)
    v_idx: int = 1                     # driver channel holding northward velocity (physics term)
    clip: float = 1.0                  # gradient-norm clipping
    val_every: int = 250
    log_every: int = 100
    seed: int = 0


@dataclass
class EvalCfg:
    mode: str = "osse"                 # osse (truth known) | ose (score on withheld real satellite pixels)
    gap_rates: List[float] = field(default_factory=lambda: [0.1, 0.3, 0.5, 0.8])
    bloom_thr: float = 1.0             # bloom-detection metrics: a pixel is a "bloom" if its normalised anomaly exceeds this
    seq_len: int = 20                  # cycles per test sequence
    spin_up: int = 5                   # first cycles ignored (cold start from climatology)
    n_seq: int = 24                    # number of test sequences
    baselines: List[str] = field(default_factory=lambda: [
        "climatology", "persistence", "linear_kf", "enoi", "enoi_lklg"])
    enoi_members: int = 200            # ensemble size m for EnOI
    enoi_radius: float = 4.0           # localisation radius in grid cells
    kf_modes: int = 32                 # EOF modes for the linear Kalman filter
    scaling_grids: List[int] = field(default_factory=lambda: [16, 32, 48, 64])


@dataclass
class RunCfg:
    name: str = "lklg"                 # used in file names: checkpoints/<name>.pt, results/<name>.json
    out_dir: str = "results"
    ckpt_dir: str = "checkpoints"
    device: str = "auto"
    seed: int = 0


@dataclass
class Config:
    data: DataCfg = field(default_factory=DataCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)
    run: RunCfg = field(default_factory=RunCfg)


def _merge(obj, d: dict) -> None:
    """Recursively copy values from a dict (parsed yaml) into a dataclass instance.
    Unknown keys raise an error, so a typo in a yaml file never fails silently."""
    for k, v in d.items():
        if not hasattr(obj, k):
            raise KeyError(f"unknown config key: {k}")
        cur = getattr(obj, k)
        if is_dataclass(cur):
            _merge(cur, v)
        else:
            setattr(obj, k, v)


def set_by_path(cfg: Config, path: str, value: str) -> None:
    """Apply one 'section.key=value' override. The value is parsed as yaml, so 5, 0.1, true and
    [0.1,0.5] all work as expected."""
    *sections, key = path.split(".")
    obj = cfg
    for s in sections:
        obj = getattr(obj, s)
    if not hasattr(obj, key):
        raise KeyError(f"unknown config key: {path}")
    setattr(obj, key, yaml.safe_load(value))


def load_config(path: str = None, overrides: list = None) -> Config:
    """Build a Config: defaults, then the yaml file, then command-line overrides."""
    cfg = Config()
    if path:
        with open(path, "r") as f:
            _merge(cfg, yaml.safe_load(f) or {})
    for o in overrides or []:
        k, v = o.split("=", 1)
        set_by_path(cfg, k.strip(), v.strip())
    return cfg
