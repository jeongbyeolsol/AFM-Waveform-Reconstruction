"""Stage 0-B: train-only linear ridge probes on the center's linear-interpolation residual.

Shapes / units
    center view  Y_p : SparseView values [B, 1, K] (V); context views [B, Q, K]
    z = (Y - mu) / sigma with the scalar train AffineNorm (mu, sigma in V)
    P_p = piecewise-linear interpolation of Y_p over the observed indices (endpoints observed;
          nearest hold outside, existing `linear_weights` rule)
    target E_p = (X_p - P_p)[missing] / sigma, [B, N - K]  (full-rate target: train supervision /
          validation metric only)
Ridge: features F (scaled with train column mean / std; std < scale_floor -> scale 1), centred
target, minimise mean_rows ||F W - E||^2 + lam ||W||_F^2  <=>  (F^T F + n lam I) W = F^T E
(float64 Cholesky, lstsq fallback recorded); intercept = train target mean.
Prediction (V): x_hat = P_p + sigma * E_hat on missing indices, then hard DC
x_hat = where(mask, Y, x_hat) (observed values copied bit-exactly).
Context weights: w_q = softmax_q(beta * s_pq) over valid pairs (stable, exp(score - max));
invalid pairs get 0; if no pair is valid -> uniform mean over the geometric neighbours (fallback).
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.linalg import LinAlgError, cho_factor, cho_solve

from src.progressive.evaluation import linear_weights

from .sparse import SparseView, require_sparse


# ---------------------------------------------------------------------------
# interpolation / DC
# ---------------------------------------------------------------------------
def interp_linear_sparse(view: SparseView) -> np.ndarray:
    """[B, Q, N] float64 from observed values only."""
    view = require_sparse(view)
    return view.values @ linear_weights(view.mask).T


def interp_pchip_sparse(view: SparseView) -> np.ndarray:
    view = require_sparse(view)
    grid = np.clip(np.arange(view.n, dtype=np.float64), view.idx[0], view.idx[-1])
    return PchipInterpolator(view.idx.astype(np.float64), view.values, axis=-1, extrapolate=False)(grid)


def hard_dc(x_hat: np.ndarray, view: SparseView) -> np.ndarray:
    """Copy observed center values exactly: x_hat [B, N]; view [B, 1, K]."""
    view = require_sparse(view)
    out = np.array(x_hat, dtype=np.float64, copy=True)
    out[:, view.idx] = view.values[:, 0, :]
    return out


# ---------------------------------------------------------------------------
# context weights
# ---------------------------------------------------------------------------
def context_weights(s: np.ndarray, beta: float) -> dict:
    """s float [B, Q] (NaN = invalid pair). Returns w [B, Q] (rows sum to 1), fallback [B] bool,
    n_valid [B], entropy [B] (nats), n_eff [B] = 1 / sum w^2."""
    s = np.asarray(s, dtype=np.float64)
    valid = np.isfinite(s)
    score = np.where(valid, beta * np.nan_to_num(s, nan=0.0), -np.inf)
    mx = score.max(axis=1, keepdims=True)
    fallback = ~valid.any(axis=1)
    with np.errstate(invalid="ignore"):
        e = np.where(valid, np.exp(score - np.where(np.isfinite(mx), mx, 0.0)), 0.0)
    w = np.zeros_like(s)
    ok = ~fallback
    w[ok] = e[ok] / e[ok].sum(axis=1, keepdims=True)
    w[fallback] = 1.0 / s.shape[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.sum(np.where(w > 0, w * np.log(w), 0.0), axis=1)
    return dict(w=w, fallback=fallback, n_valid=valid.sum(1), entropy=ent, n_eff=1.0 / np.sum(w ** 2, axis=1))


def weighted_context(z_ctx: np.ndarray, w: np.ndarray) -> np.ndarray:
    """z_ctx [B, Q, K], w [B, Q] -> [B, K]."""
    return np.einsum("bq,bqk->bk", w, z_ctx)


# ---------------------------------------------------------------------------
# ridge
# ---------------------------------------------------------------------------
class RidgeProbe:
    def __init__(self, lam: float = 1e-2, scale_floor: float = 1e-8):
        self.lam, self.floor = float(lam), float(scale_floor)
        self.info: dict = {}

    def fit(self, f_train: np.ndarray, e_train: np.ndarray) -> "RidgeProbe":
        f = np.asarray(f_train, dtype=np.float64)
        e = np.asarray(e_train, dtype=np.float64)
        if f.ndim != 2 or e.ndim != 2 or f.shape[0] != e.shape[0]:
            raise ValueError("F [n, d] and E [n, m] required")
        n, d = f.shape
        self.f_mean = f.mean(0)
        sd = f.std(0)
        const = sd < self.floor
        self.f_scale = np.where(const, 1.0, sd)
        fs = (f - self.f_mean) / self.f_scale
        self.e_mean = e.mean(0)
        ec = e - self.e_mean
        g = fs.T @ fs + n * self.lam * np.eye(d)
        rhs = fs.T @ ec
        solver = "cholesky"
        try:
            self.w = cho_solve(cho_factor(g, lower=False, check_finite=True), rhs)
        except LinAlgError:
            solver = "lstsq"
            self.w = np.linalg.lstsq(g, rhs, rcond=None)[0]
        ev = np.linalg.eigvalsh(g)
        self.info = dict(n=int(n), d=int(d), m=int(e.shape[1]), lam=self.lam, n_constant_columns=int(const.sum()),
                         solver=solver, gram_condition=float(ev.max() / ev.min()) if ev.min() > 0 else float("inf"),
                         finite=bool(np.isfinite(self.w).all()),
                         objective="mean_rows ||F W - E||^2 + lam ||W||_F^2 (F train-scaled, E centred); "
                                   "solve (F^T F + n lam I) W = F^T E; intercept = train mean of E")
        return self

    def predict(self, f: np.ndarray) -> np.ndarray:
        return ((np.asarray(f, dtype=np.float64) - self.f_mean) / self.f_scale) @ self.w + self.e_mean


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def center_metrics(x_hat: np.ndarray, x_true: np.ndarray, mask: np.ndarray) -> dict:
    """Pooled missing RMSE (V) = sqrt(sum sq err over all missing entries / #entries); also missing MAE,
    full RMSE, mean per-wave missing RMSE, observed max |err|; per-wave squared-error sums."""
    xh = np.asarray(x_hat, dtype=np.float64)
    xt = np.asarray(x_true, dtype=np.float64)
    miss = ~np.asarray(mask, dtype=bool)
    err = xh - xt
    em = err[:, miss]
    sq = np.sum(em ** 2, axis=1)
    n_entries = em.size
    return dict(n_waves=int(xh.shape[0]), n_missing_entries=int(n_entries),
                missing_rmse=float(np.sqrt(sq.sum() / n_entries)) if n_entries else float("nan"),
                missing_mae=float(np.abs(em).mean()) if n_entries else float("nan"),
                full_rmse=float(np.sqrt(np.mean(err ** 2))),
                mean_wave_missing_rmse=float(np.mean(np.sqrt(sq / miss.sum()))) if n_entries else float("nan"),
                obs_max_abs_err=float(np.max(np.abs(err[:, ~miss]))) if (~miss).any() else 0.0,
                finite=bool(np.isfinite(xh).all()), _sq=sq)


def block_bootstrap(diff_by_group: np.ndarray, n_by_group: np.ndarray, block_id: np.ndarray, seed: int,
                    draws: int) -> dict:
    """Spatial-block paired bootstrap of a pooled squared-error difference.
    diff_by_group [G]: sum over the group's waves / missing entries of (sq_arm - sq_ref) (V^2);
    n_by_group [G]: missing entries. Statistic = sum(diff) / sum(n) (mean squared-error difference).
    Resample unique spatial blocks with replacement (seeded); CI = 2.5 / 97.5 % percentiles."""
    blocks = np.unique(block_id)
    stat = float(diff_by_group.sum() / n_by_group.sum())
    if blocks.size < 2:
        return dict(stat=stat, n_blocks=int(blocks.size), ci_lo=float("nan"), ci_hi=float("nan"),
                    note="fewer than 2 blocks: descriptive only")
    d_b = np.array([diff_by_group[block_id == b].sum() for b in blocks])
    n_b = np.array([n_by_group[block_id == b].sum() for b in blocks])
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, blocks.size, size=(draws, blocks.size))
    vals = d_b[pick].sum(1) / n_b[pick].sum(1)
    return dict(stat=stat, n_blocks=int(blocks.size), ci_lo=float(np.quantile(vals, 0.025)),
                ci_hi=float(np.quantile(vals, 0.975)), draws=int(draws), seed=int(seed),
                note=("spatial-block percentile bootstrap of mean squared-error difference (V^2); "
                      + ("few blocks: descriptive only" if blocks.size < 20 else "exploratory")))
