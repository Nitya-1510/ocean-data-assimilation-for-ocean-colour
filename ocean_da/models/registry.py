"""
registry.py -- name -> constructor, so configs and run.py can pick methods by string.
Adding a new model = one new file in models/ + one line here.
"""
from .lklg import LKLG


def build_model(name: str, cfg, data):
    if name == "lklg":
        return LKLG(cfg, data.H, data.W, data.C, data.ocean)
    raise KeyError(f"unknown model: {name}")
