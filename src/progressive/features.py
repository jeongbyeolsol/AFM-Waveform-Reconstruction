"""Evaluation-only waveform features (never model inputs).

ReferenceFitBatch re-implements, in batched form, `ReferenceFit.fit` of
datasets/scripts/07_waveform_decomposition.py (same equations; the original
script is not modified). Model (07):
    x[i] = a * f[i - tau] + b,  a >= 0,  integer non-circular shift
    |tau| <= max_shift, all candidate shifts fitted on the same interior window
    core = [max_shift, N - max_shift); least squares per shift; best = minimal
    SSE, ties (np.isclose rtol=atol=1e-12) broken by smallest |tau| (first in
    ascending-shift order).
Units: x and f in deflection-equivalent nm (x_nm = V * sensitivity[m/V] * 1e9,
per-file sensitivity and per-file Free Wave). Equivalence with 07 is checked
in tests/test_progressive.py.

Shift groups (exploratory thresholds from step 08, a proxy, not material
labels): tau <= 4 -> 0 (low), 5..7 -> 1 (middle), >= 8 -> 2 (high).
"""
from __future__ import annotations

import numpy as np


class ReferenceFitBatch:
    def __init__(self, reference_nm: np.ndarray, max_shift: int = 40):
        f = np.asarray(reference_nm, dtype=np.float64)
        self.f = f
        self.n = len(f)
        if 2 * max_shift + 8 > self.n:
            raise ValueError("max_shift too large for reference length")
        self.shifts = np.arange(-max_shift, max_shift + 1)
        self.core = np.arange(max_shift, self.n - max_shift)
        index = self.core[None, :] - self.shifts[:, None]
        templates = f[index]                                   # [S, C]
        self.means = templates.mean(axis=1)                    # [S]
        self.centered = templates - self.means[:, None]        # [S, C]
        self.norm2 = np.sum(self.centered ** 2, axis=1)        # [S]
        if np.any(self.norm2 <= 0):
            raise ValueError("constant reference window")

    def fit(self, x_nm: np.ndarray) -> dict:
        """x_nm float [B, N] -> dict of [B] arrays: shift, a, b_nm, rmse_nm, r2."""
        x = np.asarray(x_nm, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.n:
            raise ValueError(f"x must be [B, {self.n}]")
        y = x[:, self.core]
        ym = y.mean(axis=1)
        yc = y - ym[:, None]
        total = np.einsum("bc,bc->b", yc, yc)
        a_all = np.maximum(0.0, (yc @ self.centered.T) / self.norm2[None, :])   # [B, S]
        sse = np.maximum(0.0, total[:, None] - a_all * a_all * self.norm2[None, :])
        smin = sse.min(axis=1, keepdims=True)
        cand = np.isclose(sse, smin, rtol=1e-12, atol=1e-12)
        absz = np.where(cand, np.abs(self.shifts)[None, :], np.iinfo(np.int64).max)
        j = np.argmin(absz, axis=1)
        rows = np.arange(len(x))
        a = a_all[rows, j]
        b = ym - a * self.means[j]
        r = yc - a[:, None] * self.centered[j]
        rr = np.einsum("bc,bc->b", r, r)
        with np.errstate(divide="ignore", invalid="ignore"):
            r2 = np.where(total > 0, 1.0 - rr / total, np.nan)
        return dict(shift=self.shifts[j].astype(np.int64), a=a, b_nm=b,
                    rmse_nm=np.sqrt(rr / len(self.core)), r2=r2)


def shift_group(shift: np.ndarray) -> np.ndarray:
    s = np.asarray(shift)
    return np.where(s <= 4, 0, np.where(s <= 7, 1, 2)).astype(np.int64)
