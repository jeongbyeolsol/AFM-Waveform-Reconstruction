"""Interpolation baselines and metrics, computed in ORIGINAL units (V).

Interpolation (sample-index axis, shared mask for the whole batch)
------------------------------------------------------------------
linear : piecewise linear through the observed samples (np.interp weights).
pchip  : scipy.interpolate.PchipInterpolator through the observed samples.
Endpoint rule: inside [first observed, last observed] interpolate; outside,
hold the nearest observed value (no extrapolation). With include_endpoints and
K >= 2 the nested patterns always contain indices 0 and N-1, so the rule is
inactive there. K < 2 raises ValueError (insufficient input).
All methods (baselines and model) get the same final hard DC in V units:
where(m_obs, x0_observed, estimate) so observed samples are exact copies.

Metrics per waveform (unit V unless noted)
------------------------------------------
rmse_all, mae_all            over all N samples
rmse_missing, mae_missing    over unobserved samples; NaN (N/A) when K = N
obs_max_abs                  max |x_hat - x0| over observed samples (0 under DC)
mean_err                     mean(x_hat) - mean(x0)   (DC / mean-voltage error)
pp_err                       ptp(x_hat) - ptp(x0)     (peak-to-peak error)
Feature metrics (07 fit on full-rate x0 vs reconstruction, evaluation only):
d_shift (samples), d_a (unitless), d_b_nm, d_fit_rmse_nm, group_agree (0/1).
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator

from .features import ReferenceFitBatch, shift_group


def _obs_index(mask: np.ndarray) -> np.ndarray:
    idx = np.flatnonzero(np.asarray(mask, dtype=bool))
    if idx.size < 2:
        raise ValueError(f"interpolation needs >= 2 observed samples, got {idx.size}")
    return idx


def linear_weights(mask: np.ndarray) -> np.ndarray:
    """W [N, K] with x_hat = y_obs[:, idx] @ W.T (exact piecewise-linear, nearest hold outside)."""
    idx = _obs_index(mask)
    n = len(mask)
    grid = np.arange(n, dtype=np.float64)
    eye = np.eye(idx.size)
    return np.stack([np.interp(grid, idx, eye[j]) for j in range(idx.size)], axis=1)


def interp_linear(x_obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    idx = _obs_index(mask)
    return np.asarray(x_obs, dtype=np.float64)[:, idx] @ linear_weights(mask).T


def interp_pchip(x_obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    idx = _obs_index(mask)
    n = len(mask)
    y = np.asarray(x_obs, dtype=np.float64)[:, idx]
    grid = np.clip(np.arange(n, dtype=np.float64), idx[0], idx[-1])  # nearest hold outside
    return PchipInterpolator(idx.astype(np.float64), y, axis=1, extrapolate=False)(grid)


INTERPOLATORS = {"linear": interp_linear, "pchip": interp_pchip}


def apply_dc_np(x_hat: np.ndarray, x0: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.where(np.asarray(mask, dtype=bool)[None, :] if np.ndim(mask) == 1 else mask, x0, x_hat)


def waveform_metrics(x_hat: np.ndarray, x0: np.ndarray, mask: np.ndarray) -> dict:
    x_hat = np.asarray(x_hat, dtype=np.float64)
    x0 = np.asarray(x0, dtype=np.float64)
    m = np.broadcast_to(np.asarray(mask, dtype=bool), x0.shape)
    if not np.isfinite(x_hat).all():
        raise FloatingPointError("non-finite reconstruction")
    err = x_hat - x0
    miss = ~m
    n_miss = miss.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rmse_miss = np.where(n_miss > 0, np.sqrt((err ** 2 * miss).sum(1) / np.maximum(n_miss, 1)), np.nan)
        mae_miss = np.where(n_miss > 0, (np.abs(err) * miss).sum(1) / np.maximum(n_miss, 1), np.nan)
    return dict(
        rmse_all=np.sqrt((err ** 2).mean(1)),
        mae_all=np.abs(err).mean(1),
        rmse_missing=rmse_miss,
        mae_missing=mae_miss,
        obs_max_abs=np.where(m.any(1), np.max(np.abs(err) * m, axis=1), np.nan),
        mean_err=x_hat.mean(1) - x0.mean(1),
        pp_err=np.ptp(x_hat, axis=1) - np.ptp(x0, axis=1),
    )


class FeatureEvaluator:
    """Per-file 07-style reference fits; x0 features cached per waveform set."""

    def __init__(self, file_meta: dict, max_shift: int = 40):
        self.fits, self.scale, self.na_reason = {}, {}, {}
        for stem, meta in file_meta.items():
            fw = meta.get("free_wave_nm")
            if fw is None:
                self.na_reason[stem] = "free wave unavailable or length mismatch"
                continue
            try:
                self.fits[stem] = ReferenceFitBatch(np.asarray(fw), max_shift)
                self.scale[stem] = float(meta["sensitivity_m_per_V"]) * 1e9  # V -> nm
            except ValueError as e:
                self.na_reason[stem] = str(e)

    def features(self, x_v: np.ndarray, files: np.ndarray) -> dict:
        n = len(x_v)
        out = {k: np.full(n, np.nan) for k in ("shift", "a", "b_nm", "rmse_nm")}
        for stem in np.unique(files):
            sel = files == stem
            if stem not in self.fits:
                continue
            r = self.fits[stem].fit(np.asarray(x_v[sel], dtype=np.float64) * self.scale[stem])
            for k in out:
                out[k][sel] = r[k]
        return out

    @staticmethod
    def compare(f_hat: dict, f_ref: dict) -> dict:
        ok = np.isfinite(f_ref["shift"]) & np.isfinite(f_hat["shift"])
        g_hat = np.where(ok, shift_group(np.nan_to_num(f_hat["shift"])), -1)
        g_ref = np.where(ok, shift_group(np.nan_to_num(f_ref["shift"])), -1)
        return dict(
            d_shift=f_hat["shift"] - f_ref["shift"],
            d_a=f_hat["a"] - f_ref["a"],
            d_b_nm=f_hat["b_nm"] - f_ref["b_nm"],
            d_fit_rmse_nm=f_hat["rmse_nm"] - f_ref["rmse_nm"],
            group_agree=np.where(ok, (g_hat == g_ref).astype(float), np.nan),
        )


def summarize_rows(rows: list[dict], keys: list[str]) -> dict:
    """Aggregate per-waveform metric rows -> mean / median / p95 of |.| where relevant."""
    out = {}
    for k in keys:
        v = np.array([r[k] for r in rows], dtype=np.float64)
        v = v[np.isfinite(v)]
        if v.size == 0:
            out[k] = None
            continue
        if k.startswith(("d_", "mean_err", "pp_err")):
            out[k] = dict(mean=float(v.mean()), mean_abs=float(np.abs(v).mean()),
                          median_abs=float(np.median(np.abs(v))), n=int(v.size))
        else:
            out[k] = dict(mean=float(v.mean()), median=float(np.median(v)), p95=float(np.quantile(v, 0.95)),
                          n=int(v.size))
    return out
