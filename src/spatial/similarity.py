"""Sparse descriptors, cosine similarity and phase maps (Stage 0; fixed, no learning).

s_pq = v_p . v_q / (||v_p|| ||v_q||) in [-1, 1]; float64; a pair is invalid if either descriptor
is invalid, non-finite, or has norm <= norm_threshold (reasons kept). clip(s, -1, 1) only removes
roundoff; NaN is never hidden.

Descriptors (inference path = observed samples of a SparseView only):
- RAW  : v = Y (K calibrated V values, no mean subtraction -> includes the raw DC level).
- RES  : sparse Free-Wave fit on J = Omega_K ∩ C, C = [max_shift, N - max_shift) (the existing
         full-rate fit core). For every integer shift tau in [-max_shift, max_shift] the same J is
         used (non-circular; J - tau is always inside [0, N)):
            a = max(0, cov(f[J-tau], Y_J) / var(f[J-tau])),  b = mean(Y_J) - a mean(f[J-tau])
         minimal SSE; ties (isclose rtol=atol=1e-12) -> smallest |tau|, then ascending shift order
         (same rule as src.progressive.features.ReferenceFitBatch). v = Y_J - (a f[J-tau] + b).
         f = per-file Free Wave converted nm -> equivalent V (divide by sensitivity nm/V); it is
         calibration metadata available before inference. |J| < min_points -> invalid.
- PODd : train-only temporal basis (mean curve mu, orthonormal U[:, :d]); a_hat = argmin
         ||U[Omega,:d] a - (Y - mu[Omega])||^2 + lam ||a||^2, lam = ridge_rel * sigma_max(A)^2
         (SVD ridge). v = a_hat (unwhitened). Unreliable if rank(A) < d, d > K or cond(A) > max_cond.
Oracle (analysis only, never an input): full-rate cosine, full-core fit residual, a = U^T (X - mu).

Phase maps (unsigned, unit magnitude): angular theta = arccos(s), linear theta = pi (1 - s) / 2,
power theta = pi ((1 - s) / 2)^gamma. z = exp(i theta); for angular Re z = s, Im z = sqrt(1 - s^2).
This is a deterministic transform of s; it creates no information and is not a physical phase.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from src.progressive.features import ReferenceFitBatch

from .sparse import SparseView, require_sparse

REASONS = {0: "valid", 1: "nonfinite", 2: "zero_norm", 3: "descriptor_invalid", 4: "unavailable"}


# ---------------------------------------------------------------------------
# cosine
# ---------------------------------------------------------------------------
def cosine(u: np.ndarray, v: np.ndarray, thr: float = 1e-12, desc_valid_u=None, desc_valid_v=None):
    """u, v float [..., D] (broadcastable). Returns s float64 [...] (NaN if invalid), reason int8 [...]."""
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    u, v = np.broadcast_arrays(u, v)
    fin = np.isfinite(u).all(-1) & np.isfinite(v).all(-1)
    with np.errstate(invalid="ignore", over="ignore"):
        nu = np.sqrt(np.einsum("...d,...d->...", u, u))
        nv = np.sqrt(np.einsum("...d,...d->...", v, v))
        dot = np.einsum("...d,...d->...", u, v)
    reason = np.zeros(fin.shape, dtype=np.int8)
    reason[~fin] = 1
    reason[fin & ((nu <= thr) | (nv <= thr))] = 2
    if desc_valid_u is not None or desc_valid_v is not None:
        dv = np.ones(fin.shape, dtype=bool)
        if desc_valid_u is not None:
            dv &= np.broadcast_to(desc_valid_u, fin.shape)
        if desc_valid_v is not None:
            dv &= np.broadcast_to(desc_valid_v, fin.shape)
        reason[(reason == 0) & ~dv] = 3
    ok = reason == 0
    s = np.full(fin.shape, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        s[ok] = np.clip(dot[ok] / (nu[ok] * nv[ok]), -1.0, 1.0)
    return s, reason


# ---------------------------------------------------------------------------
# RES: sparse Free-Wave fit
# ---------------------------------------------------------------------------
class SparseRefFit:
    """Fit on J = Omega_K ∩ core only (one J for all candidate shifts and all waveforms)."""

    def __init__(self, f_v: np.ndarray, idx: np.ndarray, max_shift: int = 40, min_points: int = 6,
                 thr: float = 1e-12, rtol: float = 1e-12, atol: float = 1e-12):
        f = np.asarray(f_v, dtype=np.float64)
        n = f.size
        if 2 * max_shift + 8 > n:
            raise ValueError("max_shift too large for N")
        self.n, self.max_shift, self.rtol, self.atol, self.thr = n, int(max_shift), rtol, atol, thr
        self.shifts = np.arange(-max_shift, max_shift + 1)
        core = np.arange(max_shift, n - max_shift)
        idx = np.asarray(idx, dtype=np.int64)
        self.J = np.intersect1d(idx, core)
        self.jpos = np.searchsorted(idx, self.J)               # positions of J inside the observed vector
        self.idx = idx
        self.available = self.J.size >= min_points
        self.reason = None if self.available else f"|J|={self.J.size} < min_points={min_points}"
        src = self.J[None, :] - self.shifts[:, None]
        if (src < 0).any() or (src >= n).any():                  # cannot happen with J inside the core
            raise AssertionError("template index outside [0, N) (wrap / unobserved values forbidden)")
        t = f[src]                                               # [S, |J|]
        self.means = t.mean(axis=1) if self.J.size else np.zeros(len(self.shifts))
        self.centered = t - self.means[:, None]
        self.norm2 = np.sum(self.centered ** 2, axis=1)
        self.template_ok = self.norm2 > thr

    def fit(self, view: SparseView) -> dict:
        """Arrays [B, Q] (shift, a, b, rr, total, r2, valid) and residual [B, Q, |J|] (V)."""
        view = require_sparse(view)
        if not np.array_equal(view.idx, self.idx):
            raise ValueError("SparseView idx differs from the fit's Omega_K")
        y = view.values[..., self.jpos]
        shp = y.shape[:-1]
        if not self.available or not self.template_ok.any():
            nan = np.full(shp, np.nan)
            return dict(shift=np.zeros(shp, np.int64), a=nan, b=nan, rr=nan, total=nan, r2=nan,
                        residual=np.full(y.shape, np.nan), valid=np.zeros(shp, bool), j_count=int(self.J.size))
        ym = y.mean(-1)
        yc = y - ym[..., None]
        total = np.einsum("...j,...j->...", yc, yc)
        with np.errstate(divide="ignore", invalid="ignore"):
            a_all = np.maximum(0.0, (yc @ self.centered.T) / self.norm2)           # [..., S]
        sse = np.maximum(0.0, total[..., None] - a_all * a_all * self.norm2)
        sse = np.where(self.template_ok, sse, np.inf)
        smin = sse.min(-1, keepdims=True)
        cand = np.isclose(sse, smin, rtol=self.rtol, atol=self.atol) & self.template_ok
        absz = np.where(cand, np.abs(self.shifts), np.iinfo(np.int64).max)
        j = np.argmin(absz, axis=-1)                                                 # first = ascending order
        a = np.take_along_axis(a_all, j[..., None], -1)[..., 0]
        b = ym - a * self.means[j]
        r = yc - a[..., None] * self.centered[j]
        rr = np.einsum("...j,...j->...", r, r)
        with np.errstate(divide="ignore", invalid="ignore"):
            r2 = np.where(total > self.thr, 1.0 - rr / total, np.nan)     # R2 N/A for (near-)constant y_J
        valid = np.isfinite(a) & np.isfinite(b) & np.isfinite(r).all(-1)
        return dict(shift=self.shifts[j].astype(np.int64), a=a, b=b, rr=rr, total=total, r2=r2, residual=r,
                    valid=valid, j_count=int(self.J.size))

    @property
    def tie_rule(self) -> str:
        return (f"np.isclose(SSE, min SSE, rtol={self.rtol}, atol={self.atol}) -> smallest |tau|, "
                f"then ascending shift order (negative first)")


def full_reference_fit(x: np.ndarray, f_v: np.ndarray, max_shift: int = 40) -> dict:
    """ORACLE: existing full-rate fit (ReferenceFitBatch, same equations) + full-core residual (V).
    x float [M, N] calibrated V (reference f in equivalent V -> b in V, a dimensionless)."""
    rf = ReferenceFitBatch(f_v, max_shift=max_shift)
    out = rf.fit(np.asarray(x, dtype=np.float64))
    xs = np.asarray(x, dtype=np.float64)[:, rf.core]
    src = rf.core[None, :] - out["shift"][:, None]
    out["residual"] = xs - (out["a"][:, None] * rf.f[src] + out["b_nm"][:, None])
    out["b"] = out.pop("b_nm")
    out["core"] = rf.core
    return out


# ---------------------------------------------------------------------------
# POD
# ---------------------------------------------------------------------------
@dataclass
class PODBasis:
    mean: np.ndarray          # float64 [N] voltage-domain mean curve (train centers)
    basis: np.ndarray         # float64 [N, dmax] orthonormal columns, sign: max |loading| positive
    singular_values: np.ndarray
    explained: np.ndarray     # energy fraction per mode (train)
    n_train: int
    info: dict = field(default_factory=dict)

    @classmethod
    def fit(cls, x_train: np.ndarray, dmax: int) -> "PODBasis":
        x = np.asarray(x_train, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] < 2:
            raise ValueError("POD needs a [M >= 2, N] train matrix")
        mu = x.mean(0)
        _, s, vt = np.linalg.svd(x - mu, full_matrices=False)    # deterministic LAPACK gesdd
        dmax = min(dmax, vt.shape[0])
        u = vt[:dmax].T.copy()
        for j in range(dmax):
            if u[np.argmax(np.abs(u[:, j])), j] < 0:
                u[:, j] *= -1
        e = s ** 2 / np.sum(s ** 2)
        info = dict(n_train=int(x.shape[0]), n=int(x.shape[1]), dmax=int(dmax), solver="numpy.linalg.svd (economy)",
                    sign_convention="largest |loading| of each mode positive",
                    mean_sha256=hashlib.sha256(mu.tobytes()).hexdigest(),
                    basis_sha256=hashlib.sha256(np.ascontiguousarray(u).tobytes()).hexdigest(),
                    singular_values=s[:max(dmax, 32)].tolist(), explained_energy=e[:max(dmax, 32)].tolist(),
                    cumulative_energy=np.cumsum(e)[:max(dmax, 32)].tolist())
        return cls(mean=mu, basis=u, singular_values=s, explained=e, n_train=int(x.shape[0]), info=info)

    def oracle_coeffs(self, x_full: np.ndarray, d: int) -> np.ndarray:
        """ORACLE a = U^T (X - mu) (full-rate projection; analysis only)."""
        return (np.asarray(x_full, dtype=np.float64) - self.mean) @ self.basis[:, :d]


class PODSparse:
    """Ridge projection onto POD_d using observed samples only."""

    def __init__(self, pod: PODBasis, idx: np.ndarray, d: int, ridge_rel: float = 1e-4, max_cond: float = 1e8):
        self.pod, self.idx, self.d = pod, np.asarray(idx, dtype=np.int64), int(d)
        a = pod.basis[self.idx, :d]
        uu, s, vt = np.linalg.svd(a, full_matrices=False)
        self.uu, self.s, self.vt = uu, s, vt
        smax = float(s.max()) if s.size else 0.0
        smin = float(s.min()) if s.size else 0.0
        self.lam = ridge_rel * smax ** 2
        k = self.idx.size
        rank = int(np.sum(s > smax * max(k, d) * np.finfo(float).eps))
        cond = smax / smin if smin > 0 else float("inf")
        degenerate = smax <= 0.0                                   # basis identically zero on Omega_K
        reg_cond = float("inf") if degenerate else float(np.sqrt((smax ** 2 + self.lam) / (smin ** 2 + self.lam)))
        eff = 0.0 if degenerate else float(np.sum(s ** 2 / (s ** 2 + self.lam)))
        self.diag = dict(K=int(k), d=int(d), rank=rank, singular_min=smin, singular_max=smax, condition=cond,
                         regularized_condition=reg_cond, effective_dof=eff, lam=self.lam, ridge_rel=ridge_rel,
                         unreliable=bool(rank < d or d > k or cond > max_cond),
                         unreliable_reason=";".join(r for r, c in (("rank<d", rank < d), ("d>K", d > k),
                                                                     ("cond>max", cond > max_cond)) if c) or None)

    def coeffs(self, view: SparseView) -> np.ndarray:
        view = require_sparse(view)
        if not np.array_equal(view.idx, self.idx):
            raise ValueError("SparseView idx differs")
        b = view.values - self.pod.mean[self.idx]
        with np.errstate(divide="ignore", invalid="ignore"):
            filt = np.where(self.s > 0, self.s / (self.s ** 2 + self.lam), 0.0)   # zero direction -> 0 coefficient
        return ((b @ self.uu) * filt) @ self.vt                    # [..., d]

    def reconstruct(self, view: SparseView) -> np.ndarray:
        """mu + U_d a_hat, float64 [..., N] (before hard DC)."""
        return self.pod.mean + self.coeffs(view) @ self.pod.basis[:, :self.d].T


# ---------------------------------------------------------------------------
# phase maps
# ---------------------------------------------------------------------------
PHASE_MAPS = ("angular", "linear", "power0.5", "power2")


def phase(s: np.ndarray, kind: str = "angular") -> np.ndarray:
    """Unsigned phase in [0, pi] from s in [-1, 1] (NaN stays NaN)."""
    s = np.asarray(s, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        if kind == "angular":
            return np.arccos(np.clip(s, -1, 1))
        u = (1.0 - s) / 2.0
        if kind == "linear":
            return np.pi * u
        if kind.startswith("power"):
            return np.pi * np.power(np.clip(u, 0, 1), float(kind[5:]))
    raise ValueError(f"unknown phase map {kind}")


def unit_phasor(theta: np.ndarray) -> np.ndarray:
    return np.exp(1j * np.asarray(theta, dtype=np.float64))
