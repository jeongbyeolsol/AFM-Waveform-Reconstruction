"""Inference (reverse) algorithms. Independent of the training objective.

Notation
--------
y_obs : float tensor [B, N]  zero-filled ORIGINAL sparse measurement m_obs * x_0
m_obs : bool tensor [N] or [B, N]  original observation mask (never changes)
z     : float tensor [B, N]  current reverse state
m_t   : bool [N]  active mask of the current state (budget K(t)); s < t means a
        LESS degraded state (larger budget K(s) > K(t)). Skipped steps allowed.
predict(z, m, k) -> x0_hat [B, N]: any callable (network wrapper, oracle, ...).
    m is the active mask of z and k its budget (the model's conditioning).

Algorithms (AFM adaptations; see results/progressive/BENCHMARK_NOTES.md)
----------
direct : x = where(m_obs, y_obs, predict(y_obs, m_obs, K_obs))         NFE = 1
cold   : Cold-Diffusion "improved sampling" form restricted to nested binary
         masks:  z_s = z_t - D_t(x_hat) + D_s(x_hat), then hard DC.
         For nested binary masks this equals  z_s = where(m_s & ~m_t, x_hat, z_t),
         which is what is implemented (exact, no float cancellation): values
         generated at earlier steps are FROZEN.
refresh: z_s = where(m_s, x_hat, 0), then hard DC  (our variant): generated
         values are re-predicted at every step; only real observations persist.
Both updates live in `reverse_step`, shared by inference (`cold`, `refresh`,
`partial_reverse`) and the differentiable training trajectory (`unroll_reverse`, v0.3).
Hard DC: z = where(m_obs, y_obs, z) after every step (and at the end).
Synthesized values are never treated as new measurements: m_obs is not updated.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import torch

PredictFn = Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]
Path = Sequence[tuple[int, torch.Tensor]]  # ascending [(K_obs, m_obs), ..., (N, ones)]


@dataclass
class ReverseResult:
    x_hat: torch.Tensor
    nfe: int
    path: list[int]
    trajectory: list[dict] = field(default_factory=list)


def hard_dc(z: torch.Tensor, y_obs: torch.Tensor, m_obs: torch.Tensor) -> torch.Tensor:
    """Copy the original observations exactly: where(m_obs, y_obs, z)."""
    return torch.where(m_obs, y_obs, z)


def _check_inputs(y_obs: torch.Tensor, m_obs: torch.Tensor) -> None:
    if y_obs.ndim != 2:
        raise ValueError(f"y_obs must be [B, N], got {tuple(y_obs.shape)}")
    if m_obs.dtype != torch.bool:
        raise TypeError("m_obs must be a bool tensor")
    if m_obs.shape[-1] != y_obs.shape[-1] or m_obs.ndim not in (1, 2):
        raise ValueError(f"m_obs shape {tuple(m_obs.shape)} incompatible with y_obs {tuple(y_obs.shape)}")
    if torch.any(y_obs[..., :].masked_select(~m_obs.expand_as(y_obs)) != 0):
        raise ValueError("y_obs must be zero-filled outside m_obs")


def validate_path(path: Path, m_obs: torch.Tensor, require_nested: bool, require_full: bool = True) -> None:
    """Checks shared by the progressive algorithms (raise ValueError on violation).

    - budgets strictly increasing; mask popcount equals the stated budget
    - first mask equals the actual observation mask m_obs exactly
    - last mask is all ones (full rate) -- unless require_full=False (partial rollout states)
    - m_obs subset of every m_s
    - if require_nested: m_t subset of m_s for every consecutive pair
    """
    if len(path) == 0:
        raise ValueError("empty path")
    n = m_obs.shape[-1]
    obs = m_obs if m_obs.ndim == 1 else m_obs[0]
    if m_obs.ndim == 2 and not torch.all(m_obs == obs):
        raise ValueError("progressive reverse requires one shared observation mask per batch")
    ks = [int(k) for k, _ in path]
    if any(a >= b for a, b in zip(ks[:-1], ks[1:])):
        raise ValueError(f"path budgets must be strictly increasing, got {ks}")
    for k, m in path:
        if m.dtype != torch.bool or tuple(m.shape) != (n,):
            raise ValueError("path masks must be bool [N]")
        if int(m.sum()) != int(k):
            raise ValueError(f"mask popcount {int(m.sum())} != stated budget {k}")
    if not torch.equal(path[0][1].to(obs.device), obs):
        raise ValueError("path start mask must equal the actual observation mask m_obs")
    if require_full and not bool(path[-1][1].all()):
        raise ValueError("path must end at the full-rate (all ones) mask")
    for _, m_s in path[1:]:
        if torch.any(obs & ~m_s.to(obs.device)):
            raise ValueError("m_obs is not a subset of an intermediate mask m_s")
    if require_nested:
        for (_, m_t), (_, m_s) in zip(path[:-1], path[1:]):
            if torch.any(m_t & ~m_s):
                raise ValueError("non-nested masks: cold-inspired reverse requires m_t subset of m_s")


def direct(predict: PredictFn, y_obs: torch.Tensor, m_obs: torch.Tensor, k_obs: int) -> ReverseResult:
    """Single network evaluation + hard DC. Full-rate observation => identity, NFE 0."""
    _check_inputs(y_obs, m_obs)
    if bool(m_obs.all()):
        return ReverseResult(x_hat=y_obs.clone(), nfe=0, path=[int(k_obs)])
    m_b = m_obs.expand_as(y_obs)
    pred = predict(y_obs, m_b, int(k_obs))
    return ReverseResult(x_hat=hard_dc(pred, y_obs, m_b), nfe=1, path=[int(k_obs)])


def reverse_step(z: torch.Tensor, pred: torch.Tensor, m_t: torch.Tensor, m_s: torch.Tensor,
                 y_obs: torch.Tensor, m_obs: torch.Tensor, mode: str) -> torch.Tensor:
    """One reverse update + hard DC, shared by inference and (differentiable) training.

    z, pred, y_obs : float [B, N];  m_t, m_s : bool [N] (m_t subset of m_s);  m_obs : bool [N] or [B, N]
    refresh : z_s = DC_obs(m_s * pred)
    cold    : z_s = DC_obs(z + (m_s - m_t) * pred)  == where(m_s & ~m_t, pred, z) for nested binary masks
    DC_obs(v) = where(m_obs, y_obs, v): only ORIGINAL observations are fixed.
    Pure tensor ops (no clone / detach / no_grad): gradients flow through pred and z.
    """
    if mode == "cold":
        z_next = torch.where(m_s & ~m_t, pred, z)
    elif mode == "refresh":
        z_next = torch.where(m_s, pred, torch.zeros((), dtype=z.dtype, device=z.device))
    else:
        raise ValueError(f"mode must be cold|refresh, got {mode}")
    return hard_dc(z_next, y_obs, m_obs)


def _progressive(predict: PredictFn, y_obs: torch.Tensor, m_obs: torch.Tensor, path: Path,
                 mode: str, return_trajectory: bool, require_full: bool = True) -> ReverseResult:
    _check_inputs(y_obs, m_obs)
    validate_path(path, m_obs, require_nested=(mode == "cold"), require_full=require_full)
    m_b = m_obs.expand_as(y_obs)
    z = y_obs.clone()
    traj: list[dict] = []
    nfe = 0
    for (k_t, m_t), (k_s, m_s) in zip(path[:-1], path[1:]):
        m_t = m_t.to(z.device)
        m_s = m_s.to(z.device)
        pred = predict(z, m_t.expand_as(z), int(k_t))
        nfe += 1
        z_next = reverse_step(z, pred, m_t, m_s, y_obs, m_b, mode)
        if return_trajectory:
            traj.append(dict(k_t=int(k_t), k_s=int(k_s), z_t=z.detach().clone(),
                             pred=pred.detach().clone(), z_s=z_next.detach().clone()))
        z = z_next
    return ReverseResult(x_hat=z, nfe=nfe, path=[int(k) for k, _ in path], trajectory=traj)


def cold(predict: PredictFn, y_obs: torch.Tensor, m_obs: torch.Tensor, path: Path,
         return_trajectory: bool = False) -> ReverseResult:
    """Cold-inspired progressive reverse (nested masks only; generated values frozen)."""
    return _progressive(predict, y_obs, m_obs, path, "cold", return_trajectory)


def refresh(predict: PredictFn, y_obs: torch.Tensor, m_obs: torch.Tensor, path: Path,
            return_trajectory: bool = False) -> ReverseResult:
    """Refresh + original-observation DC (generated values re-estimated each step)."""
    return _progressive(predict, y_obs, m_obs, path, "refresh", return_trajectory)


def partial_reverse(predict: PredictFn, y_obs: torch.Tensor, m_obs: torch.Tensor, path: Path,
                    mode: str) -> ReverseResult:
    """Run the SAME cold/refresh update rules along a path that need not end at full rate.

    Used by rollout-aware training to build synthetic intermediate states z_s (active
    mask = last path mask). Only y_obs and model predictions enter z_s; hard DC
    restores the original observations after every step.
    """
    if mode not in ("cold", "refresh"):
        raise ValueError(f"mode must be cold|refresh, got {mode}")
    return _progressive(predict, y_obs, m_obs, path, mode, False, require_full=False)


def unroll_reverse(predict: PredictFn, y_obs: torch.Tensor, m_obs: torch.Tensor, path: Path, mode: str,
                   detach_between_steps: bool = False) -> list[torch.Tensor]:
    """Differentiable reverse trajectory for training (v0.3 intermediate-state supervision).

    Same update rule and hard DC as inference (`reverse_step`). Returns the states
    [z_1, ..., z_L] (z_j has active mask path[j][1]); z_0 = y_obs is not returned.
    `predict` must be grad-enabled (no @no_grad wrapper). detach_between_steps=True
    feeds z_j.detach() into step j+1 (local per-step gradients only); the returned
    z_j itself keeps its own graph. The path must end at full rate (all ones).
    """
    _check_inputs(y_obs, m_obs)
    validate_path(path, m_obs, require_nested=(mode == "cold"), require_full=True)
    m_b = m_obs.expand_as(y_obs)
    z = y_obs
    states: list[torch.Tensor] = []
    for (k_t, m_t), (_, m_s) in zip(path[:-1], path[1:]):
        m_t = m_t.to(z.device)
        m_s = m_s.to(z.device)
        z_in = z.detach() if detach_between_steps else z
        pred = predict(z_in, m_t.expand_as(z), int(k_t))
        z = reverse_step(z_in, pred, m_t, m_s, y_obs, m_b, mode)
        states.append(z)
    return states


def cold_literal_step(z: torch.Tensor, pred: torch.Tensor, m_t: torch.Tensor, m_s: torch.Tensor) -> torch.Tensor:
    """Literal z - D_t(pred) + D_s(pred) (reference for tests; float cancellation possible)."""
    return z - m_t.to(z.dtype) * pred + m_s.to(z.dtype) * pred
