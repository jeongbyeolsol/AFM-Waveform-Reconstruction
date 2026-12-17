"""Intermediate-state supervision on the actual reverse trajectory (v0.3, opt-in).

Definitions (normalized units; instruction.md v0.3 §2)
------------------------------------------------------
x      : float [B, N]  full-rate waveform (training target only, never a model input)
m_obs  : bool  [N]     original observation mask (budget K_obs), y = m_obs * x
path   : K_0 = K_obs < K_1 < ... < K_L = N, nested masks m_j = m(K_j)
states : z_1..z_L from reverse.unroll_reverse (same update + hard DC as inference)

Step loss (per row, then mean over valid rows):
    a_j = m_j & ~m_obs        (currently active AND originally unobserved)
    e_j = sum(a_j * (z_j - x)^2) / sum(a_j)        rows with sum(a_j) = 0 excluded
e_L (m_L = ones) is the original-missing MSE of the final reconstruction.
Inactive positions (~m_j) and the original observations never enter e_j.

Trajectory loss:
    final : e_L
    multi : final_weight * e_L + (1 - final_weight) * mean(e_1..e_{L-1})   (= e_L if L = 1)
Under cold updates earlier generated values are carried into later states, so an
early error can be counted in several e_j (recorded, not corrected).

Path rule (`unroll_path`): allowed intermediate budgets are the TRAINING budgets
(< N; excluded budgets are never visited); the path takes the nearest allowed
budgets above K_obs: nfe = 2 -> [K_obs, next larger allowed K < N, N];
nfe = n -> n - 1 nearest intermediates; "all" -> every allowed K > K_obs.
If the requested number of intermediates does not exist the row is skipped.
"""
from __future__ import annotations

from typing import Sequence

import torch

SUPERVISIONS = ("final", "multi")
DEFAULTS = dict(supervision="final", detach_between_steps=False, reverse_method="refresh", nfe=2, prob=0.25,
                warmup_epochs=1, weight=1.0, final_weight=0.5)


def resolve_unroll_cfg(cfg: dict | None) -> dict:
    """Defaults + validation of train.unroll (unknown keys are rejected)."""
    cfg = dict(cfg or {})
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown train.unroll keys {sorted(unknown)}; allowed {sorted(DEFAULTS)}")
    out = dict(DEFAULTS, **cfg)
    if out["supervision"] not in SUPERVISIONS:
        raise ValueError(f"train.unroll.supervision must be one of {SUPERVISIONS}")
    if out["reverse_method"] not in ("refresh", "cold"):
        raise ValueError("train.unroll.reverse_method must be refresh|cold")
    if out["nfe"] != "all" and int(out["nfe"]) < 1:
        raise ValueError("train.unroll.nfe must be >= 1 or 'all'")
    if not 0.0 <= float(out["prob"]) <= 1.0 or not 0.0 <= float(out["final_weight"]) <= 1.0:
        raise ValueError("train.unroll.prob and final_weight must be in [0, 1]")
    out["detach_between_steps"] = bool(out["detach_between_steps"])
    return out


def unroll_path(allowed_budgets: Sequence[int], k_obs: int, n: int, nfe) -> list[int] | None:
    """Ascending path [K_obs, ..., N] or None if the requested NFE is not realizable."""
    inter = sorted({int(k) for k in allowed_budgets if int(k_obs) < int(k) < n})
    if nfe == "all":
        need = len(inter)
        if need == 0:
            return None
    else:
        nfe = int(nfe)
        if nfe < 1:
            raise ValueError("unroll nfe must be >= 1 or 'all'")
        need = nfe - 1
        if need > len(inter):
            return None
    return [int(k_obs)] + inter[:need] + [int(n)]


def step_losses(states: Sequence[torch.Tensor], masks: Sequence[torch.Tensor], x: torch.Tensor,
                m_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """e [B, L] and valid [B, L] (bool). masks[j] is the active mask (bool [N] or [B, N]) of states[j]."""
    es, vs = [], []
    for z, m in zip(states, masks):
        a = (m & ~m_obs).expand_as(x).to(x.dtype)
        cnt = a.sum(dim=1)
        valid = cnt > 0
        e = ((z - x) ** 2 * a).sum(dim=1) / cnt.clamp_min(1.0)
        es.append(e)
        vs.append(valid)
    return torch.stack(es, dim=1), torch.stack(vs, dim=1)


def trajectory_loss(e: torch.Tensor, valid: torch.Tensor, supervision: str, final_weight: float = 0.5
                    ) -> tuple[torch.Tensor, dict]:
    """Scalar loss (mean over rows with a valid final step) + parts for logging."""
    if supervision not in SUPERVISIONS:
        raise ValueError(f"supervision must be one of {SUPERVISIONS}")
    final = e[:, -1]
    rows = valid[:, -1]
    if not bool(rows.any()):
        zero = (e * 0.0).sum()
        return zero, dict(final=None, mid=None, rows=0)
    final_m = final[rows].mean()
    parts = dict(final=float(final_m.detach()), mid=None, rows=int(rows.sum()))
    if supervision == "final" or e.shape[1] == 1:
        return final_m, parts
    mid_e, mid_v = e[:, :-1], valid[:, :-1]
    cnt = mid_v.sum(dim=1)
    has_mid = rows & (cnt > 0)
    per_row_mid = (mid_e * mid_v).sum(dim=1) / cnt.clamp_min(1)
    per_row = torch.where(has_mid, float(final_weight) * final + (1.0 - float(final_weight)) * per_row_mid, final)
    if bool(has_mid.any()):
        parts["mid"] = float(per_row_mid[has_mid].mean().detach())
    return per_row[rows].mean(), parts
