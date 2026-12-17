"""Shared temporal masks and the sparse input boundary.

Omega_K (int64 [K], ascending) = indices of the existing exact rule
`src.progressive.forward.mask_at_budget(N, K, pattern, make_priority(...))`; every position of a
patch (center, local and random contexts, F and B) uses the SAME Omega_K, so the union of observed
sample indices over a patch is exactly K.

`SparseView` is the only object descriptor / probe input functions accept. It carries observed
values [B, Q, K] (V) and the index set; it is built from full-rate data in exactly one place
(`SparseView.observe`). Functions call `require_sparse` which rejects full-rate arrays.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from src.progressive.forward import ALL_PATTERNS, check_mask, make_priority, mask_at_budget


def shared_mask(n: int, k: int, pattern: str = "nested_uniform", include_endpoints: bool = True) -> np.ndarray:
    """bool [N] with exactly K True entries (existing rule; nested_uniform order is seed-free)."""
    if pattern not in ALL_PATTERNS:
        raise ValueError(f"unknown pattern {pattern}")
    order = make_priority(n, pattern, 0, include_endpoints)
    m = mask_at_budget(n, k, pattern, order)
    check_mask(m, k, n)
    return m


def mask_hash(idx: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(idx, dtype=np.int64).tobytes()).hexdigest()


@dataclass(frozen=True)
class SparseView:
    values: np.ndarray      # float64 [B, Q, K], calibrated V at idx (Q = 1 for center-only)
    idx: np.ndarray         # int64 [K] ascending, shared by every row
    n: int                  # full waveform length N

    def __post_init__(self):
        v, i = np.asarray(self.values), np.asarray(self.idx)
        if v.ndim != 3:
            raise ValueError(f"sparse values must be [B, Q, K], got {v.shape}")
        if i.ndim != 1 or v.shape[-1] != i.size:
            raise ValueError(f"values last dim {v.shape[-1]} != K = {i.size}")
        if i.size > self.n or i.size < 2:
            raise ValueError(f"K={i.size} must satisfy 2 <= K <= N={self.n} (K = N only for fit equivalence tests)")
        if np.unique(i).size != i.size or not np.all(np.diff(i) > 0) or i[0] < 0 or i[-1] >= self.n:
            raise ValueError("idx must be strictly increasing distinct indices in [0, N)")

    @property
    def k(self) -> int:
        return int(self.idx.size)

    @property
    def mask(self) -> np.ndarray:
        m = np.zeros(self.n, dtype=bool)
        m[self.idx] = True
        return m

    @classmethod
    def observe(cls, x_full: np.ndarray, mask: np.ndarray) -> "SparseView":
        """The single full-rate -> observation step: x_full [B, Q, N] (or [B, N]), one shared mask [N].
        A per-row mask is rejected (shared-mask contract)."""
        x = np.asarray(x_full, dtype=np.float64)
        m = np.asarray(mask)
        if m.dtype != np.bool_ or m.ndim != 1:
            raise ValueError("a single shared bool mask [N] is required (row-specific masks rejected)")
        if x.ndim == 2:
            x = x[:, None, :]
        if x.shape[-1] != m.size:
            raise ValueError("mask length != waveform length")
        idx = np.flatnonzero(m).astype(np.int64)
        return cls(values=x[..., idx], idx=idx, n=int(m.size))

    def select(self, q) -> "SparseView":
        return SparseView(self.values[:, q, :] if np.ndim(q) else self.values[:, [q], :], self.idx, self.n)


def require_sparse(obj) -> SparseView:
    if not isinstance(obj, SparseView):
        raise TypeError(f"expected SparseView (observed samples only), got {type(obj).__name__}")
    return obj
