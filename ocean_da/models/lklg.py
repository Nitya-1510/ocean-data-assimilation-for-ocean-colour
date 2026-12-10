"""
lklg.py -- LKLG: Latent Koopman Learned-Gain assimilator. Assembles the parts into one cycle step.

One cycle (day t):
    FORECAST  z_b = Koopman(z_a(t-1), forcing from drivers u_t)      linear, exact, cheap
              x_b = Decoder(z_b)                                      background field (+ uncertainty)
    ANALYSIS  innovation d = obs - x_b at the observed pixels
              dz  = GainNetwork(z_b, obs, d)                          learned gain, no covariance matrix
              z_a = z_b + dz ;  x_a = Decoder(z_a)                    analysis field (+ uncertainty)
              x_a = Refiner(x_a, obs grid)                            full-field finish (escapes the latent floor)

The model follows the common METHOD INTERFACE (contract 2), shared with every baseline:
    init_state(x0, u0)       -> state
    step(state, u_t, obs_t)  -> (StepOut, new_state)        obs_t may be None (pure forecast)
"""
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from .decoder import LatentDecoder
from .encoder import DriverEncoder, StateEncoder
from .gain import DenseGain, GainNetwork
from .koopman import KoopmanDynamics
from .refiner import Refiner


@dataclass
class StepOut:
    """What one cycle returns."""
    analysis: torch.Tensor                 # [B,1,H,W] best estimate after using the observations
    background: torch.Tensor               # [B,1,H,W] forecast before using the observations
    logvar: Optional[torch.Tensor] = None  # [B,1,H,W] predicted log-variance of the analysis (the uncertainty)


@dataclass
class State:
    """What is carried from one cycle to the next."""
    z: torch.Tensor                        # latent vector [B,r]
    x_prev: torch.Tensor                   # previous analysis field [B,1,H,W] (the decoder's skip connection)


class LKLG(nn.Module):
    name = "lklg"

    def __init__(self, cfg, H, W, C, ocean):
        super().__init__()
        m = cfg.model
        self.cfg = cfg
        self.register_buffer("ocean", ocean.clone().float())          # land mask travels with the model
        self.encoder = StateEncoder(C, m.c1, m.c2, H, W, m.r, kind=m.encoder)
        self.driver_enc = DriverEncoder(C, m.c1, m.c2, H, W, m.r_u, kind=m.encoder)
        self.koopman = KoopmanDynamics(m.r, m.r_u, m.stable_eps)
        self.decoder = LatentDecoder(C, m.c1, m.c2, H, W, m.r, use_bloom=m.use_bloom)
        if not m.use_gain:
            self.gain = None
        elif m.gain_type == "dense":                                  # Ablation 4: full r x N gain, no low-rank structure
            self.gain = DenseGain(m.r, H * W)
        else:
            self.gain = GainNetwork(m.r, m.d_tok, m.mem_tokens, m.rank_gain, m.n_freq, m.heads,
                                    m.use_quantum, m.n_qubits, m.q_layers)
        self.refiner = Refiner(m.c_ref) if (m.use_refiner and m.use_gain) else None

    # ---- method interface ---------------------------------------------------------------------
    def init_state(self, x0, u0) -> State:
        """Start a sequence from a first-guess field x0 (zeros = climatology on a cold start)."""
        return State(z=self.encoder(x0, u0), x_prev=x0)

    def forecast_step(self, state: State, u_t):
        """Background only: returns (z_b, x_b, logvar_b)."""
        z_b = self.koopman.propagate(state.z, self.driver_enc(u_t))   # one matrix exponential
        x_b, lv_b = self.decoder(z_b, state.x_prev, u_t, self.ocean)
        return z_b, x_b, lv_b

    def step(self, state: State, u_t, obs):
        """One forecast + analysis cycle. obs=None (or use_gain=False) means: no data, analysis = forecast."""
        z_b, x_b, lv_b = self.forecast_step(state, u_t)
        if obs is None or self.gain is None:
            return StepOut(x_b, x_b, lv_b), State(z_b, x_b)
        # innovation: what the observation says minus what the forecast said at that pixel
        fb = x_b.flatten(1).gather(1, obs.idx)                    # forecast sampled at the observed pixels [B,n]
        innov = (obs.values - fb) * obs.valid.float()
        z_a = z_b + self.gain(z_b, obs, innov)                    # <- the learned gain replaces K d
        x_a, lv_a = self.decoder(z_a, state.x_prev, u_t, self.ocean)
        if self.refiner is not None:                              # finish in the full field using the obs grid
            x_a, lv_a = self.refiner(x_a, lv_a, obs, self.ocean)
        return StepOut(x_a, x_b, lv_a), State(z_a, x_a)

    def reencode(self, x_a, u_t) -> State:
        """Used by the 'EnOI with the neural forecast' baseline: build a state from an externally made analysis."""
        return State(z=self.encoder(x_a, u_t), x_prev=x_a)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
