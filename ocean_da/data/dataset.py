"""
dataset.py -- the processed dataset as torch tensors, plus batch / sequence sampling.

File format (data/processed/dataset.npz), identical for synthetic and real data:
  chl      [T,H,W]    target field (log-chlorophyll anomaly, normalised)        <- the truth in an OSSE
  drivers  [T,C,H,W]  physical drivers (normalised)
  ocean    [H,W]      1 ocean / 0 land
  obs_chl  [T,H,W]    satellite chlorophyll on the same scale (0 where missing)  (optional)
  obs_mask [T,H,W]    1 where the satellite saw the pixel                         (optional)
  split    [6]        train_start, train_end, val_start, val_end, test_start, test_end   (day indices)

Everything is small enough to live on the GPU, so batches are pure indexing (no slow data loader).
"""
import numpy as np
import torch

# which entries of the `split` array bound each block
SPLITS = {"train": (0, 1), "val": (2, 3), "test": (4, 5)}


class OceanData:
    def __init__(self, path: str, device):
        z = np.load(path)
        self.device = device
        self.chl = torch.tensor(z["chl"], device=device)                 # [T,H,W]
        self.drivers = torch.tensor(z["drivers"], device=device)         # [T,C,H,W]
        self.ocean = torch.tensor(z["ocean"], device=device)             # [H,W]
        self.split = z["split"].tolist()
        self.has_obs = "obs_chl" in z.files
        if self.has_obs:
            self.obs_chl = torch.tensor(z["obs_chl"], device=device)
            self.obs_mask = torch.tensor(z["obs_mask"], device=device)
        self.T, self.H, self.W = self.chl.shape
        self.C = self.drivers.shape[1]

    def range(self, split: str):
        """(first_day, last_day_exclusive) of a split block."""
        i, j = SPLITS[split]
        return self.split[i], self.split[j]

    def starts(self, split: str, length: int, n: int = None, rng=None):
        """Valid start days for windows of `length` days that lie fully inside the split.
        n=None: all of them. n given and rng=None: n evenly spaced starts (deterministic, for testing).
        n given and rng given: n random starts (for training)."""
        a, b = self.range(split)
        last = b - length
        allst = np.arange(a, last + 1)
        if n is None:
            return allst
        if rng is None:
            return allst[np.linspace(0, len(allst) - 1, n).astype(int)]
        return rng.choice(allst, size=n, replace=len(allst) < n)

    def batch(self, split: str, B: int, length: int, rng):
        """Random windows -> x [B,L,1,H,W], u [B,L,C,H,W], start days [B]."""
        st = torch.as_tensor(self.starts(split, length, B, rng), device=self.device)
        return self.gather(st, length)

    def gather(self, st: torch.Tensor, length: int):
        """Pick windows beginning at the given start days. Pure tensor indexing: fast on the GPU."""
        ar = torch.arange(length, device=self.device)
        ti = st[:, None] + ar[None, :]                    # [B,L] day indices
        return self.chl[ti].unsqueeze(2), self.drivers[ti], st
