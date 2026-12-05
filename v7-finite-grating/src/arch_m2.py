"""Architecture zoo for the M2 spectral correction.

Every model consumes a *set* tensor ``x`` of shape ``(B, T, F)`` (T wavelengths
of one geometry/polarisation/angle) plus a conditioning vector ``cond`` of
shape ``(B, 3)`` = ``(sin θ, cos θ, pol_p)``, and returns ``(B, T, 2)``
increments to add to the RCWA ``(R, T)``.

Having one interface for pointwise MLPs, convolutional and attention models
means one training loop, one loss and one metric — the comparison is about the
architecture, not about the harness.
"""

from __future__ import annotations

import torch
import torch.nn as nn

COND_DIM = 3


class Siren(nn.Module):
    """Periodic activation; the target is a smooth function of wavelength."""

    def __init__(self, w: float = 1.0):
        super().__init__()
        self.w = w

    def forward(self, x):
        return torch.sin(self.w * x)


def make_act(name: str) -> nn.Module:
    return {
        "tanh": nn.Tanh(),
        "silu": nn.SiLU(),
        "gelu": nn.GELU(),
        "mish": nn.Mish(),
        "relu": nn.ReLU(),
        "sin": Siren(1.0),
    }[name]


class PointMLP(nn.Module):
    """Per-wavelength MLP on the concatenated features (the current baseline)."""

    def __init__(self, in_dim: int, hidden: int = 128, depth: int = 4,
                 act: str = "silu", out_dim: int = 2, dropout: float = 0.0):
        super().__init__()
        layers = [nn.Linear(in_dim, hidden), make_act(act)]
        for _ in range(depth - 2):
            layers += [nn.Linear(hidden, hidden), make_act(act)]
            if dropout:
                layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x, cond=None):
        b, t, f = x.shape
        return self.net(x.reshape(b * t, f)).reshape(b, t, -1)


class FiLMMLP(nn.Module):
    """MLP whose hidden layers are modulated by the illumination embedding."""

    def __init__(self, in_dim: int, hidden: int = 128, depth: int = 4,
                 act: str = "tanh", emb: int = 32, out_dim: int = 2):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.body = nn.ModuleList([nn.Linear(hidden, hidden)
                                   for _ in range(depth - 2)])
        self.films = nn.ModuleList([nn.Linear(emb, 2 * hidden)
                                    for _ in range(depth - 1)])
        self.out = nn.Linear(hidden, out_dim)
        self.act = make_act(act)
        self.cond = nn.Sequential(nn.Linear(COND_DIM, emb), nn.SiLU(),
                                  nn.Linear(emb, emb))

    def forward(self, x, cond):
        c = self.cond(cond)
        h = self.act(self.inp(x))
        for i, film in enumerate(self.films):
            g, b = film(c).chunk(2, dim=-1)
            h = self.act(h * (1.0 + g[:, None, :]) + b[:, None, :])
            if i < len(self.body):
                h = self.body[i](h)
        return self.out(h)


class SpectralCNN(nn.Module):
    """1-D convolution along the wavelength axis; illumination enters by FiLM."""

    def __init__(self, in_dim: int, hidden: int = 64, n_conv: int = 3,
                 kernel: int = 3, act: str = "tanh", out_dim: int = 2,
                 emb: int = 32):
        super().__init__()
        self.convs = nn.ModuleList(
            [nn.Conv1d(in_dim if i == 0 else hidden, hidden, kernel,
                       padding=kernel // 2) for i in range(n_conv)])
        self.films = nn.ModuleList([nn.Linear(emb, 2 * hidden)
                                    for _ in range(n_conv)])
        self.out = nn.Conv1d(hidden, out_dim, 1)
        self.act = make_act(act)
        self.cond = nn.Sequential(nn.Linear(COND_DIM, emb), nn.SiLU(),
                                  nn.Linear(emb, emb))

    def forward(self, x, cond):
        c = self.cond(cond)
        h = x.transpose(1, 2)
        for i, conv in enumerate(self.convs):
            h = conv(h)
            g, b = self.films[i](c).chunk(2, dim=-1)
            h = self.act(h * (1.0 + g[:, :, None]) + b[:, :, None])
        return self.out(h).transpose(1, 2)


class TinyAttn(nn.Module):
    """Small transformer over the wavelengths, with one conditioning token."""

    def __init__(self, in_dim: int, d: int = 48, heads: int = 2, layers: int = 2,
                 n_wl: int = 16, out_dim: int = 2, dropout: float = 0.0,
                 ffn: int = 96):
        super().__init__()
        self.proj = nn.Linear(in_dim, d)
        self.pos = nn.Parameter(torch.zeros(1, n_wl, d))
        self.cond = nn.Linear(COND_DIM, d)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=heads, dim_feedforward=ffn, dropout=dropout,
            batch_first=True, activation="gelu", norm_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=layers)
        self.out = nn.Linear(d, out_dim)

    def forward(self, x, cond):
        h = self.proj(x) + self.pos
        c = self.cond(cond).unsqueeze(1)
        h = self.enc(torch.cat([c, h], dim=1))
        return self.out(h[:, 1:])


# name -> (class, kwargs, needs_cond)
REGISTRY = {
    "mlp_silu":      (PointMLP, dict(hidden=128, depth=4, act="silu"), False),
    "mlp_tanh":      (PointMLP, dict(hidden=128, depth=4, act="tanh"), False),
    "mlp_gelu":      (PointMLP, dict(hidden=128, depth=4, act="gelu"), False),
    "mlp_mish":      (PointMLP, dict(hidden=128, depth=4, act="mish"), False),
    "mlp_sin":       (PointMLP, dict(hidden=128, depth=4, act="sin"), False),
    "mlp_relu":      (PointMLP, dict(hidden=128, depth=4, act="relu"), False),
    "mlp_tanh_w256": (PointMLP, dict(hidden=256, depth=4, act="tanh"), False),
    "mlp_tanh_d6":   (PointMLP, dict(hidden=128, depth=6, act="tanh"), False),
    "mlp_tanh_h64":  (PointMLP, dict(hidden=64, depth=4, act="tanh"), False),
    "film_tanh":     (FiLMMLP, dict(hidden=128, depth=4, act="tanh"), True),
    "film_silu":     (FiLMMLP, dict(hidden=128, depth=4, act="silu"), True),
    "film_gelu":     (FiLMMLP, dict(hidden=128, depth=4, act="gelu"), True),
    "cnn_tanh":      (SpectralCNN, dict(hidden=64, n_conv=3, act="tanh"), True),
    "cnn_silu":      (SpectralCNN, dict(hidden=64, n_conv=3, act="silu"), True),
    "cnn_tanh_wide": (SpectralCNN, dict(hidden=96, n_conv=4, act="tanh"), True),
    "attn_d48":      (TinyAttn, dict(d=48, heads=2, layers=2), True),
    "attn_d32":      (TinyAttn, dict(d=32, heads=2, layers=2), True),
    "attn_d48_l3":   (TinyAttn, dict(d=48, heads=2, layers=3), True),
    # winners of the E9 search, kept as named configs for later certification
    "cnn_best":      (SpectralCNN, dict(hidden=96, n_conv=4, kernel=3,
                                        act="silu"), True),
    "cnn_top":       (SpectralCNN, dict(hidden=128, n_conv=3, kernel=5,
                                        act="tanh"), True),
}


def build_model(name: str, in_dim: int, n_wl: int = 16):
    cls, kwargs, needs_cond = REGISTRY[name]
    if cls is TinyAttn:
        kwargs = dict(kwargs, n_wl=n_wl)
    return cls(in_dim=in_dim, **kwargs), needs_cond


def build_generic(kind: str, params: dict, in_dim: int, n_wl: int = 16):
    """Build a model from a sampled architecture description."""
    params = dict(params)
    if kind == "mlp":
        return PointMLP(in_dim=in_dim, **params), False
    if kind == "film":
        return FiLMMLP(in_dim=in_dim, **params), True
    if kind == "cnn":
        return SpectralCNN(in_dim=in_dim, **params), True
    if kind == "attn":
        return TinyAttn(in_dim=in_dim, n_wl=n_wl, **params), True
    raise ValueError(f"unknown kind {kind}")


def sample_config(rng):
    """Draw one architecture description for the random search."""
    kind = str(rng.choice(["mlp", "film", "cnn", "attn"],
                          p=[0.35, 0.2, 0.25, 0.2]))
    params = {}
    if kind != "attn":
        params["act"] = str(rng.choice(["tanh", "silu", "gelu", "mish", "relu",
                                        "sin"]))
    if kind in ("mlp", "film"):
        params["hidden"] = int(rng.choice([32, 48, 64, 96, 128, 192, 256]))
        params["depth"] = int(rng.choice([2, 3, 4, 5, 6]))
        if kind == "film":
            params["emb"] = int(rng.choice([16, 32, 64]))
    elif kind == "cnn":
        params["hidden"] = int(rng.choice([32, 48, 64, 96, 128]))
        params["n_conv"] = int(rng.choice([2, 3, 4]))
        params["kernel"] = int(rng.choice([3, 5]))
    else:
        params["d"] = int(rng.choice([16, 24, 32, 48, 64, 96]))
        params["heads"] = int(rng.choice([2, 4]))
        params["layers"] = int(rng.choice([1, 2, 3]))
    return {"kind": kind, "params": params}
