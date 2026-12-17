"""Stage 0.5: interpolation-residual descriptors (operational), the diagnostic oracle, and the
similarity-agreement statistics (instruction.md §4).

Notation (§3): Omega_K = shared observed indices (int64 [K], ascending), J_K = complement (missing,
int64 [N - K]); Y_p = observed values (V); P_p = Interp_lin(Y_p) (sparse only, existing
`linear_weights` rule); X_p full-rate waveform; e_p = X_p - P_p (ORACLE, needs X);
Xhat^P_p = P prediction de-normalized to V + hard DC; ehat_p = Xhat^P_p - P_p (sparse only).

Descriptors (all cosines use `similarity.cosine`, norm threshold 1e-12, invalid -> NaN + reason):
  P-RES    : cos(ehat_p[J], ehat_q[J])                       (operational; P from sparse input)
  LOO-RES  : loo_p[j] = Y_p[j] - ((i[j+1]-i[j]) Y_p[j-1] + (i[j]-i[j-1]) Y_p[j+1]) / (i[j+1]-i[j-1]),
             j = 1..K-2 (endpoints excluded, true non-uniform index spacing, never Y_p[j] itself);
             cos(loo_p, loo_q). A proxy at OBSERVED indices: it is compared with ORACLE-E only as a
             similarity scalar of the same pair, never sample by sample.
  ORACLE-E : cos(e_p[J], e_q[J])                              (diagnostic only, never an input)
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import rankdata

from .probes import interp_linear_sparse
from .sparse import SparseView, require_sparse


class DescriptorUnavailable(ValueError):
    """Descriptor not defined for this budget (e.g. LOO-RES with K < 3)."""


def missing_index(view_or_mask) -> np.ndarray:
    """J_K: ascending int64 indices of the unobserved samples."""
    if isinstance(view_or_mask, SparseView):
        m = view_or_mask.mask
    else:
        m = np.asarray(view_or_mask, dtype=bool)
    return np.flatnonzero(~m).astype(np.int64)


def loo_residual(view: SparseView) -> np.ndarray:
    """Leave-one-out linear-interpolation errors at the K-2 interior observed indices, [B, Q, K-2] (V).
    Uses only observed values (SparseView); endpoints are excluded."""
    view = require_sparse(view)
    if view.k < 3:
        raise DescriptorUnavailable(f"LOO-RES needs K >= 3 (K={view.k})")
    i = view.idx.astype(np.float64)
    y = view.values
    d_left = i[1:-1] - i[:-2]          # i[j] - i[j-1]
    d_right = i[2:] - i[1:-1]          # i[j+1] - i[j]
    pred = (d_right * y[..., :-2] + d_left * y[..., 2:]) / (i[2:] - i[:-2])
    return y[..., 1:-1] - pred


def oracle_interp_residual(x_full: np.ndarray, view: SparseView) -> np.ndarray:
    """ORACLE e[J] = (X - Interp_lin(Y))[..., J], [B, Q, N-K] (V). x_full is the full-rate waveform the
    view was observed from (analysis / supervision path only)."""
    view = require_sparse(view)
    x = np.asarray(x_full, dtype=np.float64)
    if x.ndim == 2:
        x = x[:, None, :]
    if x.shape[:-1] != view.values.shape[:-1] or not np.array_equal(x[..., view.idx], view.values):
        raise ValueError("oracle residual: x_full does not match the observed view")
    return (x - interp_linear_sparse(view))[..., missing_index(view)]


# ---------------------------------------------------------------------------
# agreement statistics
# ---------------------------------------------------------------------------
def corr_stats(a: np.ndarray, b: np.ndarray, min_n: int = 3) -> dict:
    """Pearson / Spearman (average ranks) / MAE / RMSE between paired finite values. N/A with a reason
    for < min_n pairs or a constant input."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    out = dict(n=int(a.size), pearson=None, spearman=None, mae=None, rmse=None, note=None)
    if a.size == 0:
        out["note"] = "no common-valid pairs"
        return out
    out["mae"] = float(np.mean(np.abs(a - b)))
    out["rmse"] = float(np.sqrt(np.mean((a - b) ** 2)))
    if a.size < min_n:
        out["note"] = f"N/A: fewer than {min_n} pairs"
        return out
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        out["note"] = "N/A: constant input"
        return out
    out["pearson"] = float(np.corrcoef(a, b)[0, 1])
    out["spearman"] = float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])
    return out


def auc_local_vs_random(local: np.ndarray, random: np.ndarray) -> float | None:
    """P(s_local > s_random) + 0.5 P(tie) (Mann-Whitney, average ranks) over finite values."""
    lo = np.asarray(local, dtype=np.float64).ravel()
    ra = np.asarray(random, dtype=np.float64).ravel()
    lo, ra = lo[np.isfinite(lo)], ra[np.isfinite(ra)]
    if lo.size == 0 or ra.size == 0:
        return None
    r = rankdata(np.concatenate([lo, ra]))
    u = r[:lo.size].sum() - lo.size * (lo.size + 1) / 2.0
    return float(u / (lo.size * ra.size))


TIE_RULE = ("Spearman: average ranks; top-k: descending value, ties broken by the lower neighbour slot "
            "(row-major offset order)")


def _topk(s: np.ndarray, k: int) -> np.ndarray:
    """[n, Q] -> [n, k] slot indices, descending value, ties -> lower slot first (stable)."""
    order = np.argsort(-s, axis=1, kind="stable")
    return order[:, :k]


def neighbor_ranking(s_desc: np.ndarray, s_oracle: np.ndarray, flat_range: float) -> dict:
    """Per-center agreement of the neighbour ordering (R1: Q = 8 local neighbours).
    Centers count only if every pair is valid in both. Oracle-flat centers (ptp(oracle) < flat_range)
    are flagged so they can be aggregated separately. Returns per-center arrays."""
    sd = np.asarray(s_desc, dtype=np.float64)
    so = np.asarray(s_oracle, dtype=np.float64)
    valid = np.isfinite(sd).all(1) & np.isfinite(so).all(1)
    n, q = sd.shape
    rho = np.full(n, np.nan)
    top1 = np.zeros(n, bool)
    top3 = np.full(n, np.nan)
    rec3 = np.zeros(n, bool)
    flat = np.zeros(n, bool)
    k3 = min(3, q)
    for i in np.flatnonzero(valid):
        a, b = sd[i], so[i]
        flat[i] = np.ptp(b) < flat_range
        if np.ptp(a) > 0 and np.ptp(b) > 0:
            rho[i] = np.corrcoef(rankdata(a), rankdata(b))[0, 1]
        ta, tb = _topk(a[None], k3)[0], _topk(b[None], k3)[0]
        top1[i] = ta[0] == tb[0]
        top3[i] = len(set(ta.tolist()) & set(tb.tolist())) / k3
        rec3[i] = tb[0] in set(ta.tolist())
    return dict(valid=valid, spearman=rho, top1=top1, top3_overlap=top3, oracle_top1_in_top3=rec3, oracle_flat=flat)


# ---------------------------------------------------------------------------
# spatial-block bootstraps
# ---------------------------------------------------------------------------
def block_bootstrap_rmse(sq_arm: np.ndarray, sq_ref: np.ndarray, n_entries: np.ndarray, block_id: np.ndarray,
                         seed: int, draws: int) -> dict:
    """Spatial-block percentile bootstrap of an RMSE DIFFERENCE (arm - ref, V).

    sq_arm, sq_ref : [Kb, G] squared-error sums per budget and XY group (F + B), V^2
    n_entries      : [Kb, G] missing entries per budget and group
    Statistic = mean over the Kb budgets of (sqrt(sum_g sq_arm / sum_g n) - sqrt(sum_g sq_ref / sum_g n));
    Kb = 1 for a single budget, Kb = 2 for the primary (K = 16, 32) mean. Blocks resampled with
    replacement (same draw for every budget), CI = 2.5 / 97.5 % percentiles. Distinct from
    probes.block_bootstrap (mean squared-error difference, V^2)."""
    sa, sr, ne = (np.atleast_2d(np.asarray(v, dtype=np.float64)) for v in (sq_arm, sq_ref, n_entries))
    blocks, inv = np.unique(block_id, return_inverse=True)

    def stat(a, r, n):
        return float(np.mean(np.sqrt(a.sum(-1) / n.sum(-1)) - np.sqrt(r.sum(-1) / n.sum(-1))))

    st = stat(sa, sr, ne)
    if blocks.size < 2:
        return dict(stat=st, n_blocks=int(blocks.size), ci_lo=None, ci_hi=None, note="fewer than 2 blocks")
    agg = lambda v: np.stack([np.bincount(inv, weights=row, minlength=blocks.size) for row in v])  # noqa: E731
    ba, br, bn = agg(sa), agg(sr), agg(ne)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, blocks.size, size=(draws, blocks.size))
    a = ba[:, pick].sum(-1)          # [Kb, draws]
    r = br[:, pick].sum(-1)
    n = bn[:, pick].sum(-1)
    vals = np.mean(np.sqrt(a / n) - np.sqrt(r / n), axis=0)
    return dict(stat=st, n_blocks=int(blocks.size), ci_lo=float(np.quantile(vals, 0.025)),
                ci_hi=float(np.quantile(vals, 0.975)), draws=int(draws), seed=int(seed),
                note="spatial-block percentile bootstrap of the pooled-RMSE difference (V); "
                     + ("few blocks: descriptive only" if blocks.size < 20 else "exploratory"))


def block_bootstrap_pearson_diff(x1: np.ndarray, x2: np.ndarray, y: np.ndarray, block_id: np.ndarray, seed: int,
                                 draws: int) -> dict:
    """Pearson(x1, y) - Pearson(x2, y) over common-valid pairs, spatial-block bootstrap (pairs of one
    center block resampled together; pairs are not independent samples)."""
    x1, x2, y = (np.asarray(v, dtype=np.float64).ravel() for v in (x1, x2, y))
    bid = np.asarray(block_id).ravel()
    ok = np.isfinite(x1) & np.isfinite(x2) & np.isfinite(y)
    x1, x2, y, bid = x1[ok], x2[ok], y[ok], bid[ok]
    if x1.size < 3 or min(np.ptp(x1), np.ptp(x2), np.ptp(y)) == 0:
        return dict(n=int(x1.size), stat=None, n_blocks=None, ci_lo=None, ci_hi=None, note="N/A: too few / constant")
    blocks, inv = np.unique(bid, return_inverse=True)
    cols = [np.ones_like(y), x1, x2, y, x1 * x1, x2 * x2, y * y, x1 * y, x2 * y]
    sums = np.stack([np.bincount(inv, weights=c, minlength=blocks.size) for c in cols])   # [9, B]

    def pearson_diff(s):
        n, a1, a2, b, a11, a22, bb, a1b, a2b = s
        def r(sx, sxx, sxy):
            cov = sxy - sx * b / n
            vx = sxx - sx * sx / n
            vy = bb - b * b / n
            with np.errstate(invalid="ignore", divide="ignore"):
                return cov / np.sqrt(vx * vy)
        return r(a1, a11, a1b) - r(a2, a22, a2b)

    st = float(pearson_diff(sums.sum(1)))
    if blocks.size < 2:
        return dict(n=int(x1.size), stat=st, n_blocks=int(blocks.size), ci_lo=None, ci_hi=None, note="fewer than 2 blocks")
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, blocks.size, size=(draws, blocks.size))
    vals = pearson_diff(sums[:, pick].sum(-1))
    vals = vals[np.isfinite(vals)]
    return dict(n=int(x1.size), stat=st, n_blocks=int(blocks.size),
                ci_lo=float(np.quantile(vals, 0.025)) if vals.size else None,
                ci_hi=float(np.quantile(vals, 0.975)) if vals.size else None, draws=int(draws), seed=int(seed),
                note="spatial-block bootstrap of a Pearson difference" + (" (few blocks)" if blocks.size < 20 else ""))


def quantiles(v: np.ndarray, qs=(0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)) -> dict:
    v = np.asarray(v, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {f"q{int(round(q * 100)):02d}": None for q in qs}
    return {f"q{int(round(q * 100)):02d}": float(np.quantile(v, q)) for q in qs}


def finite_mean(v) -> float | None:
    v = np.asarray(v, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else None


def safe_rel(ref: float | None, arm: float | None) -> float | None:
    if ref is None or arm is None or not math.isfinite(ref) or ref == 0:
        return None
    return (ref - arm) / ref
