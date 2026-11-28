"""
utils.py -- small helpers used everywhere.

Nothing scientific lives here. It holds seeding, device choice, a Gaussian blur, a soft clamp,
parameter counting, a timer and a memory probe. Keeping them in one place avoids copy-pasting the
same few lines into every module.
"""
import random
import time

import numpy as np
import torch
import torch.nn.functional as F


def seed_all(seed: int) -> None:
    """Make runs repeatable: seeds python, numpy and torch (CPU and GPU)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name: str = "auto") -> torch.device:
    """'auto' picks the GPU if PyTorch can see one, otherwise the CPU. Pass 'cpu' or 'cuda' to force."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def gauss_kernel1d(sigma: float, device=None) -> torch.Tensor:
    """1-D Gaussian kernel truncated at 3 sigma and normalised to sum to 1."""
    r = max(1, int(3 * sigma))                                   # half-width in pixels
    t = torch.arange(-r, r + 1, dtype=torch.float32, device=device)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    return k / k.sum()


def blur2d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of a [B,1,H,W] tensor (zero padding at the edges).

    Separable means: blur along x with a 1-D kernel, then along y. That is 2*(2r+1) multiplications per
    pixel instead of (2r+1)^2, so it is cheap even for large sigma. Used to make smooth random fields
    (cloud shapes, smooth initial-state errors) and the smoothed-innovation channels in the refiner."""
    k = gauss_kernel1d(sigma, x.device)
    r = k.numel() // 2
    x = F.conv2d(x, k.view(1, 1, 1, -1), padding=(0, r))          # blur along x (width)
    return F.conv2d(x, k.view(1, 1, -1, 1), padding=(r, 0))       # blur along y (height)


def softclamp(x: torch.Tensor, c: float = 6.0) -> torch.Tensor:
    """Smoothly bound values to (-c, c): c * tanh(x / c).

    Fields are normalised anomalies (std about 1), so |value| > 6 is not physical. Bounding stops an
    under-trained model from blowing up when it is cycled for many steps, without a hard cut-off that
    would kill gradients. For small |x| it is almost the identity."""
    return c * torch.tanh(x / c)


def count_params(module: torch.nn.Module) -> int:
    """Number of trainable + non-trainable parameters."""
    return sum(p.numel() for p in module.parameters())


class Timer:
    """Context manager: `with Timer() as t: ...` then `t.ms` is the elapsed milliseconds."""

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.ms = (time.perf_counter() - self.t0) * 1000.0


def peak_memory_mb():
    """Peak memory in MB. On a GPU: the CUDA allocator's peak. On a CPU: the process resident size via
    psutil (None if psutil is not installed). Works on Windows, Linux and macOS."""
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 2 ** 20
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2 ** 20
    except Exception:
        return None


def say(msg: str) -> None:
    """print() with flushing, so progress appears immediately in PowerShell / PyCharm / log files."""
    print(msg, flush=True)
