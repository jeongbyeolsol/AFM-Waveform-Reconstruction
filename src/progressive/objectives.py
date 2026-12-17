"""Training objectives (separate from inference algorithms in reverse.py).

All inputs are normalized-unit tensors:
    pred, x0 : float [B, N]
    m_t      : bool  [B, N]  mask of the input state (budget K(t))
    m_s      : bool  [B, N]  mask of the next LESS degraded schedule state
                             (K(s) > K(t)); all ones when t = 0. Only needed by
                             `incremental`.
Returned value: scalar loss (mean over the batch).

full_mse     : ||x_hat - x0||^2 / N                         (PROJECT.md L_rec)
missing_mse  : ||(1-m_t)(x_hat - x0)||^2 / #missing; rows with K = N contribute
               0 and are excluded from the denominator (safe for K = N).
incremental  : ||m_s (x_hat - x0)||^2 / K(s)   Dirac-inspired: the zero-noise,
               binary-mask special case of the incremental-reconstruction
               loss (Fabian et al. 2024, Eq. 10, with A_tau = D_s). NOT the
               paper's score / SDE model.
"""
from __future__ import annotations

import torch


def full_mse(pred, x0, m_t, m_s=None):
    return ((pred - x0) ** 2).mean()


def missing_mse(pred, x0, m_t, m_s=None):
    miss = (~m_t).to(pred.dtype)
    per_row_cnt = miss.sum(dim=1)
    total = per_row_cnt.sum()
    if total == 0:
        return (pred * 0.0).sum()  # keeps the graph, contributes nothing
    return (((pred - x0) ** 2) * miss).sum() / total


def incremental_mse(pred, x0, m_t, m_s):
    if m_s is None:
        raise ValueError("incremental loss requires m_s")
    ms = m_s.to(pred.dtype)
    k_s = ms.sum(dim=1).clamp_min(1.0)
    return ((((pred - x0) ** 2) * ms).sum(dim=1) / k_s).mean()


OBJECTIVES = {"full_mse": full_mse, "missing_mse": missing_mse, "incremental": incremental_mse}


def get_objective(name: str):
    if name not in OBJECTIVES:
        raise ValueError(f"unknown loss {name!r}; available {sorted(OBJECTIVES)}")
    return OBJECTIVES[name]
