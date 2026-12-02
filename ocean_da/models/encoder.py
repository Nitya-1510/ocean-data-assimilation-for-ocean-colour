import torch
import torch.nn as nn


# ---------- 1. CNN (your original) ----------
class _CNNTrunk(nn.Module):
    def __init__(self, cin, c1, c2, H, W, out_dim):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(cin, c1, 3, padding=1), nn.GELU(),
            nn.Conv2d(c1, c1, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(c1, c2, 3, stride=2, padding=1), nn.GELU(),
        )
        self.fc = nn.Linear(c2 * (H // 4) * (W // 4), out_dim)

    def forward(self, x):
        return self.fc(self.conv(x).flatten(1))


# ---------- 2. ResNet ----------
class _ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1), nn.GroupNorm(4, c), nn.GELU(),
            nn.Conv2d(c, c, 3, padding=1), nn.GroupNorm(4, c),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.f(x))          # the "skip": input is added back


class _ResTrunk(nn.Module):
    def __init__(self, cin, c1, c2, H, W, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, c1, 3, padding=1), nn.GELU(), _ResBlock(c1),
            nn.Conv2d(c1, c1, 3, stride=2, padding=1), nn.GELU(), _ResBlock(c1),
            nn.Conv2d(c1, c2, 3, stride=2, padding=1), nn.GELU(), _ResBlock(c2),
        )
        self.fc = nn.Linear(c2 * (H // 4) * (W // 4), out_dim)

    def forward(self, x):
        return self.fc(self.net(x).flatten(1))


# ---------- 3. Vision Transformer ----------
class _ViTTrunk(nn.Module):
    def __init__(self, cin, c1, c2, H, W, out_dim, patch=4, depth=2, heads=4):
        super().__init__()
        d = c2                                              # token size; must be divisible by heads
        self.embed = nn.Conv2d(cin, d, patch, stride=patch) # each patch -> one token
        n_tok = (H // patch) * (W // patch)
        self.pos = nn.Parameter(torch.zeros(1, n_tok, d))   # learned position info
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, batch_first=True,
                                           norm_first=True, activation="gelu", dropout=0.0)
        self.tf = nn.TransformerEncoder(layer, depth)
        self.fc = nn.Linear(d, out_dim)

    def forward(self, x):
        t = self.embed(x).flatten(2).transpose(1, 2) + self.pos   # [B, tokens, d]
        return self.fc(self.tf(t).mean(1))                        # average tokens -> vector


# ---------- 4. FNO-style ----------
class _SpectralConv(nn.Module):
    def __init__(self, c, modes):
        super().__init__()
        self.m = modes
        self.w = nn.Parameter(torch.randn(c, c, modes, modes, dtype=torch.cfloat) / c)

    def forward(self, x):
        B, C, H, W = x.shape
        xf = torch.fft.rfft2(x)                                   # to frequency space
        out = torch.zeros(B, C, H, W // 2 + 1, dtype=torch.cfloat, device=x.device)
        out[:, :, :self.m, :self.m] = torch.einsum(
            "bixy,ioxy->boxy", xf[:, :, :self.m, :self.m], self.w)  # mix low frequencies
        return torch.fft.irfft2(out, s=(H, W))


class _FNOTrunk(nn.Module):
    def __init__(self, cin, c1, c2, H, W, out_dim, modes=8, layers=3):
        super().__init__()
        self.lift = nn.Conv2d(cin, c2, 1)
        self.spec = nn.ModuleList([_SpectralConv(c2, modes) for _ in range(layers)])
        self.pw = nn.ModuleList([nn.Conv2d(c2, c2, 1) for _ in range(layers)])
        self.pool = nn.AdaptiveAvgPool2d((H // 4, W // 4))
        self.fc = nn.Linear(c2 * (H // 4) * (W // 4), out_dim)

    def forward(self, x):
        x = self.lift(x)
        for s, p in zip(self.spec, self.pw):
            x = nn.functional.gelu(s(x) + p(x))
        return self.fc(self.pool(x).flatten(1))


TRUNKS = {"cnn": _CNNTrunk, "resnet": _ResTrunk, "vit": _ViTTrunk, "fno": _FNOTrunk}


def _make(kind, cin, c1, c2, H, W, out_dim):
    assert H % 4 == 0 and W % 4 == 0, "H and W must be divisible by 4"
    return TRUNKS[kind](cin, c1, c2, H, W, out_dim)


class StateEncoder(nn.Module):
    def __init__(self, C, c1, c2, H, W, r, kind="cnn"):
        super().__init__()
        trunk = _make(kind, 1 + C, c1, c2, H, W, r)
        self.kind = kind
        if kind == "cnn":
            # Keep the original state-dict paths for existing CNN checkpoints.
            self.conv, self.fc = trunk.conv, trunk.fc
        else:
            self.trunk = trunk

    def forward(self, x, u):
        x = torch.cat([x, u], dim=1)
        if self.kind == "cnn":
            return self.fc(self.conv(x).flatten(1))
        return self.trunk(x)


class DriverEncoder(nn.Module):
    def __init__(self, C, c1, c2, H, W, r_u, kind="cnn"):
        super().__init__()
        trunk = _make(kind, C, c1, c2, H, W, r_u)
        self.kind = kind
        if kind == "cnn":
            # Keep the original state-dict paths for existing CNN checkpoints.
            self.conv, self.fc = trunk.conv, trunk.fc
        else:
            self.trunk = trunk

    def forward(self, u):
        if self.kind == "cnn":
            return self.fc(self.conv(u).flatten(1))
        return self.trunk(u)
