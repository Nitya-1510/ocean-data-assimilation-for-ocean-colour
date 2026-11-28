"""
persistence.py -- two trivial baselines every method must beat.

Persistence : "carry the latest observation forward": where today's satellite saw the pixel use that
              value, elsewhere keep yesterday's estimate. Hard to beat when gaps are small.
Climatology : always predict the long-term mean. In this project the fields are normalised anomalies,
              so climatology is the zero field.
Neither has an uncertainty estimate (logvar = None), so they get no coverage score.
"""
import torch

from ..models.lklg import StepOut


class Persistence:
    name = "persistence"

    def init_state(self, x0, u0):
        return x0

    def step(self, state, u_t, obs):
        bg = state
        an = bg if obs is None else torch.where(obs.mask > 0, obs.y_grid, bg)
        return StepOut(an, bg, None), an


class Climatology:
    name = "climatology"

    def __init__(self, ocean):
        self.ocean = ocean.view(1, 1, *ocean.shape)

    def init_state(self, x0, u0):
        return x0 * 0

    def step(self, state, u_t, obs):
        z = state * 0 * self.ocean
        return StepOut(z, z, None), z
