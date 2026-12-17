"""Shared budget-conditioned restoration model R_theta(x_t, m_t, c(K)) -> x0_hat.

Shapes / units
--------------
x_t : float32 [B, N]  zero-filled degraded waveform in NORMALIZED units
      (train-only global affine normalization, see data.AffineNorm)
m_t : bool or float [B, N]  active mask (1 = observed). Always given to the model,
      so a measured 0 and a missing sample are distinguishable.
c   : float32 [B]  deterministic budget code c(K) (forward.budget_code)
out : float32 [B, N]  full-rate estimate x0_hat in normalized units. The model
      does NOT apply data consistency itself; reverse.py does (hard DC).

Models (registry MODELS[name](n=..., **cfg); add new architectures there)
------
mlp                    : x0_hat = MLP([x_t*m_t, m_t], c)                       (v0.1, input 2N)
interpolation_residual : p = Interp(x_t, m_t) (linear | pchip, active mask only)
                         x0_hat = p + MLP(inputs, c), inputs = [x_t*m_t, m_t, p] (3N, 'xmp')
                         or [m_t, p] (2N, 'mp'); output layer zero-initialized so the
                         untrained model equals the interpolation baseline.
                         v0.4 option model.input_encoding (SPD, see spd.py): inputs =
                         [q, m_t, p] with q = where(m, u(v), fill) -- ONLY the first channel
                         changes; p, target, output units unchanged. Legacy (default) keeps
                         the exact P0 code path (no encoder module, identical state dict).
Every model exposes `input_spec` (recorded in checkpoints).
"""
from __future__ import annotations

import math

import torch
from torch import nn

from .spd import SPDEncoder, resolve_encoding_cfg


class BudgetEmbedding(nn.Module):
    """Fourier features of a scalar c, followed by a small MLP -> [B, dim]."""

    def __init__(self, dim: int, n_freq: int = 6):
        super().__init__()
        self.register_buffer("freqs", (2.0 ** torch.arange(n_freq)) * math.pi, persistent=False)
        self.net = nn.Sequential(nn.Linear(1 + 2 * n_freq, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        c = c.reshape(-1, 1).float()
        ang = c * self.freqs
        return self.net(torch.cat([c, torch.sin(ang), torch.cos(ang)], dim=1))


class ResidualBlock(nn.Module):
    def __init__(self, hidden: int, cond_dim: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.cond = nn.Linear(cond_dim, hidden) if cond_dim > 0 else None
        self.fc1 = nn.Linear(hidden, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, e: torch.Tensor | None) -> torch.Tensor:
        u = self.norm(h)
        if self.cond is not None and e is not None:
            u = u + self.cond(e)
        return h + self.fc2(self.drop(nn.functional.gelu(self.fc1(u))))


class ResidualMLP(nn.Module):
    """Small residual MLP: [x_t, m_t] (2N) -> hidden -> depth blocks -> N."""

    input_spec = "mlp-v1: concat[x_t*m_t, m_t] (2N) + Fourier(c(K)) embedding -> x0_hat"

    def __init__(self, n: int, hidden: int = 128, depth: int = 3, cond: str = "log_budget",
                 cond_dim: int = 32, n_freq: int = 6, dropout: float = 0.0):
        super().__init__()
        self.n = n
        self.use_cond = cond != "none"
        cdim = cond_dim if self.use_cond else 0
        self.embed = BudgetEmbedding(cond_dim, n_freq) if self.use_cond else None
        self.inp = nn.Linear(2 * n, hidden)
        self.blocks = nn.ModuleList([ResidualBlock(hidden, cdim, dropout) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(hidden)
        self.out = nn.Linear(hidden, n)

    def forward(self, x_t: torch.Tensor, m_t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        m = m_t.to(x_t.dtype)
        # Defensive: guarantee missing entries carry no value information.
        h = self.inp(torch.cat([x_t * m, m], dim=1))
        e = self.embed(c) if self.embed is not None else None
        for blk in self.blocks:
            h = blk(h, e)
        return self.out(self.out_norm(h))


# ---------------------------------------------------------------------------
# Interpolation (same definition as evaluation.interp_linear / interp_pchip:
# interpolate between active samples, hold the nearest active value outside)
# ---------------------------------------------------------------------------
def linear_interp_torch(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Batched piecewise-linear interpolation with per-row masks. x, m: [B, N] -> [B, N].

    Exact at active samples; nearest-value hold before the first / after the last
    active sample. Rows need >= 1 active sample (>= 2 for a non-constant result).
    """
    m = m.to(torch.bool)
    if not bool(m.any(dim=1).all()):
        raise ValueError("every row needs at least one active sample")
    b, n = x.shape
    pos = torch.arange(n, device=x.device).expand(b, n)
    prev = torch.cummax(torch.where(m, pos, torch.full_like(pos, -1)), dim=1).values
    nxt = torch.flip(torch.cummin(torch.flip(torch.where(m, pos, torch.full_like(pos, n)), [1]), dim=1).values, [1])
    has_p, has_n = prev >= 0, nxt < n
    vp = x.gather(1, prev.clamp(0, n - 1))
    vn = x.gather(1, nxt.clamp(0, n - 1))
    w = (pos - prev).to(x.dtype) / (nxt - prev).clamp_min(1).to(x.dtype)
    lin = vp + w * (vn - vp)
    return torch.where(has_p & has_n, lin, torch.where(has_p, vp, vn))


def pchip_interp_torch(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """PCHIP via scipy on CPU (rows grouped by identical mask), returned on x's device/dtype.

    Not differentiable w.r.t. x (inputs only). Device transfer + CPU cost are real costs.
    """
    import numpy as np
    from scipy.interpolate import PchipInterpolator

    xc = x.detach().to("cpu", torch.float64).numpy()
    mc = m.detach().to("cpu").numpy().astype(bool)
    out = np.empty_like(xc)
    uniq, inv = np.unique(mc, axis=0, return_inverse=True)
    grid = np.arange(xc.shape[1], dtype=np.float64)
    for u in range(len(uniq)):
        rows = np.flatnonzero(inv.ravel() == u)
        idx = np.flatnonzero(uniq[u])
        if idx.size < 2:
            raise ValueError("pchip interpolation needs >= 2 active samples")
        g = np.clip(grid, idx[0], idx[-1])
        out[rows] = PchipInterpolator(idx.astype(np.float64), xc[np.ix_(rows, idx)], axis=1, extrapolate=False)(g)
    return torch.as_tensor(out, dtype=x.dtype, device=x.device)


INTERP_TORCH = {"linear": linear_interp_torch, "pchip": pchip_interp_torch}


class InterpolationResidualMLP(nn.Module):
    """x0_hat = p + r_theta,  p = Interp(x_t, m_t) over the ACTIVE mask, r from a residual MLP.

    In direct inference the active mask is the true observation mask. In progressive
    inference the active mask contains previously generated samples (interp_source =
    'active_state'); an 'observed-only' interpolation would need m_obs as an extra input
    and is not implemented in v0.2.
    """

    def __init__(self, n: int, hidden: int = 128, depth: int = 3, cond: str = "log_budget",
                 cond_dim: int = 32, n_freq: int = 6, dropout: float = 0.0, interpolation: str = "linear",
                 input_mode: str = "xmp", zero_init: bool = True, input_encoding: dict | None = None):
        super().__init__()
        if interpolation not in INTERP_TORCH:
            raise ValueError(f"interpolation must be one of {sorted(INTERP_TORCH)}")
        if input_mode not in ("xmp", "mp"):
            raise ValueError("input_mode must be 'xmp' or 'mp'")
        self.n = n
        self.interpolation = interpolation
        self.input_mode = input_mode
        self.use_cond = cond != "none"
        cdim = cond_dim if self.use_cond else 0
        self.embed = BudgetEmbedding(cond_dim, n_freq) if self.use_cond else None
        self.inp = nn.Linear((3 if input_mode == "xmp" else 2) * n, hidden)
        self.blocks = nn.ModuleList([ResidualBlock(hidden, cdim, dropout) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(hidden)
        self.out = nn.Linear(hidden, n)
        if zero_init:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)
        self.input_spec = (f"interpolation_residual-v1: p={interpolation}(x_t, m_t active); "
                           f"inputs={'[x_t*m_t, m_t, p] (3N)' if input_mode == 'xmp' else '[m_t, p] (2N)'} "
                           f"+ Fourier(c(K)); x0_hat = p + r; zero_init={zero_init}")
        # v0.4 SPD (opt-in). Created AFTER every decoder layer and consumes no RNG, so the
        # decoder initialization is identical to the legacy model with the same seed.
        enc = resolve_encoding_cfg(input_encoding)
        if enc["mode"] != "legacy":
            if input_mode != "xmp":
                raise ValueError("SPD input encoding replaces the first xmp channel; requires input_mode=xmp")
            if cond != "log_budget":
                raise ValueError("SPD uses t(K) = log_budget code c(K); requires model.cond=log_budget")
            self.encoder = SPDEncoder(enc)
            self.input_spec = (f"interpolation_residual-v1+{enc['version']}: p={interpolation}(x_t, m_t active); "
                               f"inputs=[q, m_t, p] (3N), q=where(m, u(mu+sigma*x_t), fill) mode={enc['mode']} "
                               f"schedule={enc['schedule']} + Fourier(c(K)); x0_hat = p + r; zero_init={zero_init}")

    def interpolate(self, x_t: torch.Tensor, m_t: torch.Tensor) -> torch.Tensor:
        m = m_t.to(torch.bool)
        return INTERP_TORCH[self.interpolation](x_t * m.to(x_t.dtype), m)

    def forward(self, x_t: torch.Tensor, m_t: torch.Tensor, c: torch.Tensor, eps: torch.Tensor | None = None,
                m_obs: torch.Tensor | None = None) -> torch.Tensor:
        """eps / m_obs: SPD only (fixed per-row fill magnitudes [B, N]; original observation mask
        for pseudo-value handling). The legacy path rejects them."""
        m = m_t.to(x_t.dtype)
        p = self.interpolate(x_t, m_t)
        enc = getattr(self, "encoder", None)
        if enc is None:
            if eps is not None or m_obs is not None:
                raise ValueError("eps / m_obs given to a legacy-encoding model")
            feats = [x_t * m, m, p] if self.input_mode == "xmp" else [m, p]
        else:   # t(K) == c(K) (log_budget, checked at construction); q is NOT multiplied by m
            feats = [enc(x_t, m_t, c, eps=eps, m_obs=m_obs), m, p]
        h = self.inp(torch.cat(feats, dim=1))
        e = self.embed(c) if self.embed is not None else None
        for blk in self.blocks:
            h = blk(h, e)
        return p + self.out(self.out_norm(h))


MODELS = {"mlp": ResidualMLP, "interpolation_residual": InterpolationResidualMLP}


def resolve_model_cfg(cfg_model: dict) -> dict:
    """Flat kwargs actually passed to the selected model.

    Common keys sit directly under `model:`; model-specific keys live in a sub-mapping
    named after the model (e.g. `model.interpolation_residual: {interpolation: linear}`)
    and are passed only when that model is selected.
    """
    cfg = dict(cfg_model)
    name = cfg.pop("name", "mlp")
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; available {sorted(MODELS)}")
    # v0.4: input_encoding is omitted when legacy (old checkpoints / configs compare equal)
    enc = resolve_encoding_cfg(cfg.pop("input_encoding", None))
    if enc["mode"] != "legacy":
        if name != "interpolation_residual":
            raise ValueError("model.input_encoding (SPD) is implemented only for model.name=interpolation_residual")
        cfg["input_encoding"] = enc
    specific = {}
    for key in list(cfg):
        if key in MODELS:
            sub = cfg.pop(key) or {}
            if key == name:
                specific = dict(sub)
    return dict(name=name, **cfg, **specific)


def build_model(cfg_model: dict, n: int) -> nn.Module:
    kw = resolve_model_cfg(cfg_model)
    name = kw.pop("name")
    return MODELS[name](n=n, **kw)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
