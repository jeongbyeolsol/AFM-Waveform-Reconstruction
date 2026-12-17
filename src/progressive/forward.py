"""Measurement-based forward (degradation) process for 1-D AFM waveforms.

Conventions (used by every module of this track)
-------------------------------------------------
- Axis: the waveform *sample-index* axis i in [0, N). This is NOT the sample XY
  axis and NOT a verified time axis.
- Budget K: number of kept (actually measured) samples, 1 <= K <= N.
- Step t = 0..T: t = 0 is full-rate (K = N); t = T is the lowest budget
  (K = K_min > 0). t is a degradation index, not AFM acquisition time.
- Mask m_t: bool array of shape [N]; True = sample observed, False = missing.
- Degradation: D_t(x_0) = m_t * x_0 (zero-filled). The zero is a software
  placeholder; only the mask distinguishes "missing" from "measured 0".
  No interpolation, pooling, anti-aliasing or noise is applied here.

Patterns
--------
- nested_uniform: deterministic priority order. Start from the endpoints
  {0, N-1} (if include_endpoints) and repeatedly insert the midpoint
  floor((a+b)/2) of the longest open interval (a, b) between already selected
  indices. Tie-break: among intervals of equal length b-a, the one with the
  smallest left endpoint a. mask(K) = first K entries of the order, so every
  budget is a prefix => nested for ALL K. Spacing is near-uniform but not
  exactly uniform for every K (exact uniformity and nesting cannot both hold).
- nested_random: fixed-seed random permutation (endpoints first if
  include_endpoints). Nested for all K.
- independent_uniform: for each K separately, idx = round_half_up(linspace(0,
  N-1, K)). Exactly uniform for each K but in general NOT nested; valid only
  for direct (single-shot) comparisons. The progressive reverse processes
  reject it.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

NESTED_PATTERNS = ("nested_uniform", "nested_random")
ALL_PATTERNS = NESTED_PATTERNS + ("independent_uniform",)
SCHEDULE_MODES = ("explicit", "exponential", "linear")
COND_MODES = ("log_budget", "linear_budget", "none")


class UnrealizableNFE(ValueError):
    """Requested number of reverse steps exceeds the available budget path."""


def _round_half_up(x: np.ndarray | float) -> np.ndarray:
    return np.floor(np.asarray(x, dtype=np.float64) + 0.5).astype(np.int64)


def _as_int(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, got bool")
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return int(value)
    raise TypeError(f"{name} must be an integer, got {value!r}")


# ---------------------------------------------------------------------------
# Schedule
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Schedule:
    """Strictly descending budgets K(t), t = 0..T, with K(0) = N and K(T) = K_min."""

    n: int
    budgets: tuple[int, ...]
    mode: str
    requested_steps: int | None = None
    removed_duplicates: tuple[int, ...] = ()

    @property
    def T(self) -> int:
        return len(self.budgets) - 1

    @property
    def k_min(self) -> int:
        return self.budgets[-1]

    def t_norm(self) -> np.ndarray:
        """Normalized step t/T in [0, 1] (re-defined after duplicate removal)."""
        if self.T == 0:
            return np.zeros(1)
        return np.arange(self.T + 1) / self.T

    def to_dict(self) -> dict:
        return dict(
            n=self.n,
            mode=self.mode,
            budgets=list(self.budgets),
            T=self.T,
            t_norm=[float(v) for v in self.t_norm()],
            k_over_n=[b / self.n for b in self.budgets],
            requested_steps=self.requested_steps,
            removed_duplicates=list(self.removed_duplicates),
        )


def make_schedule(
    n: int,
    k_min: int,
    mode: str = "explicit",
    steps: int | None = None,
    explicit_budgets: Sequence[int] | None = None,
) -> Schedule:
    """Build a degradation schedule.

    explicit: `explicit_budgets` must be descending after removing duplicates,
        with max == n and min == k_min (otherwise ValueError; no silent fixing).
    exponential: K(t) = round(n * (k_min/n)^(t/T)), t = 0..steps.
    linear: K(t) = round(n - (n - k_min) * t/T), t = 0..steps.
    Duplicated K are removed (recorded) and T is re-defined.
    """
    n = _as_int(n, "n")
    k_min = _as_int(k_min, "k_min")
    if n < 1:
        raise ValueError("n must be >= 1")
    if not 1 <= k_min <= n:
        raise ValueError(f"k_min must satisfy 1 <= k_min <= n={n}, got {k_min}")
    if mode not in SCHEDULE_MODES:
        raise ValueError(f"unknown schedule mode {mode!r}; choose from {SCHEDULE_MODES}")

    if mode == "explicit":
        if explicit_budgets is None or len(explicit_budgets) == 0:
            raise ValueError("explicit schedule requires a non-empty budget list")
        raw = [_as_int(b, "budget") for b in explicit_budgets]
        steps_req = None
    else:
        if steps is None or _as_int(steps, "steps") < 1:
            raise ValueError(f"{mode} schedule requires steps >= 1")
        steps_req = _as_int(steps, "steps")
        t = np.arange(steps_req + 1) / steps_req
        if mode == "exponential":
            vals = n * (k_min / n) ** t
        else:
            vals = n - (n - k_min) * t
        raw = _round_half_up(vals).tolist()
        raw[0], raw[-1] = n, k_min
        raw = [int(min(max(v, k_min), n)) for v in raw]

    seen: set[int] = set()
    budgets: list[int] = []
    removed: list[int] = []
    for b in raw:
        if b in seen:
            removed.append(b)
            continue
        seen.add(b)
        budgets.append(b)
    for b in budgets:
        if not 1 <= b <= n:
            raise ValueError(f"budget {b} outside [1, {n}]")
    if any(budgets[i] <= budgets[i + 1] for i in range(len(budgets) - 1)):
        raise ValueError(f"budgets must be strictly descending, got {budgets}")
    if budgets[0] != n:
        raise ValueError(f"schedule must start at full rate K(0)=n={n}, got {budgets[0]}")
    if budgets[-1] != k_min:
        raise ValueError(f"schedule must end at k_min={k_min}, got {budgets[-1]}")
    return Schedule(n=n, budgets=tuple(budgets), mode=mode, requested_steps=steps_req,
                    removed_duplicates=tuple(removed))


# ---------------------------------------------------------------------------
# Priority order and masks
# ---------------------------------------------------------------------------
def _nested_uniform_order(n: int, include_endpoints: bool) -> np.ndarray:
    order: list[int] = []
    heap: list[tuple[int, int, int]] = []  # (-(b-a), a, b): longest first, then leftmost

    def push(a: int, b: int) -> None:
        if b - a >= 2:  # interval has at least one interior index
            heapq.heappush(heap, (-(b - a), a, b))

    if include_endpoints:
        order.append(0)
        if n > 1:
            order.append(n - 1)
        push(0, n - 1)
    else:
        push(-1, n)  # virtual boundaries, never selected
    while heap:
        _, a, b = heapq.heappop(heap)
        m = (a + b) // 2
        order.append(m)
        push(a, m)
        push(m, b)
    out = np.asarray(order, dtype=np.int64)
    if out.size != n or np.unique(out).size != n:
        raise AssertionError("nested_uniform order is not a permutation")
    return out


def make_priority(n: int, pattern: str, seed: int = 0, include_endpoints: bool = True) -> np.ndarray | None:
    """Priority permutation (int64 [N]) for nested patterns; None for independent_uniform."""
    n = _as_int(n, "n")
    if pattern == "nested_uniform":
        return _nested_uniform_order(n, include_endpoints)
    if pattern == "nested_random":
        rng = np.random.default_rng(seed)
        if include_endpoints and n >= 2:
            interior = rng.permutation(np.arange(1, n - 1, dtype=np.int64))
            return np.concatenate([np.array([0, n - 1], dtype=np.int64), interior])
        return rng.permutation(np.arange(n, dtype=np.int64))
    if pattern == "independent_uniform":
        return None
    raise ValueError(f"unknown pattern {pattern!r}; choose from {ALL_PATTERNS}")


def check_mask(mask: np.ndarray, k: int, n: int) -> None:
    """Raise unless mask is a binary [N] array with exactly k True entries."""
    mask = np.asarray(mask)
    if mask.dtype != np.bool_:
        raise TypeError(f"mask must be bool, got {mask.dtype}")
    if mask.shape != (n,):
        raise ValueError(f"mask shape {mask.shape} != ({n},)")
    if int(mask.sum()) != k:
        raise ValueError(f"mask has {int(mask.sum())} observed samples, expected K={k}")


def mask_at_budget(n: int, k: int, pattern: str, order: np.ndarray | None = None) -> np.ndarray:
    """Hard binary mask (bool [N]) with exactly K distinct observed indices."""
    n = _as_int(n, "n")
    k = _as_int(k, "k")
    if not 1 <= k <= n:
        raise ValueError(f"budget K={k} outside [1, {n}]")
    mask = np.zeros(n, dtype=bool)
    if pattern in NESTED_PATTERNS:
        if order is None:
            raise ValueError(f"pattern {pattern} requires a priority order")
        order = np.asarray(order)
        if order.shape != (n,) or np.unique(order).size != n or order.min() < 0 or order.max() >= n:
            raise ValueError("order must be a permutation of range(n)")
        mask[order[:k]] = True
    elif pattern == "independent_uniform":
        idx = _round_half_up(np.linspace(0, n - 1, k))
        if np.unique(idx).size != k:
            raise AssertionError(f"independent_uniform rounding produced duplicates at K={k}")
        mask[idx] = True
    else:
        raise ValueError(f"unknown pattern {pattern!r}")
    check_mask(mask, k, n)
    return mask


def is_nested_sequence(masks: Sequence[np.ndarray]) -> bool:
    """True if masks (ordered by descending budget) satisfy I_(t+1) subset of I_t."""
    for a, b in zip(masks[:-1], masks[1:]):
        if np.any(np.asarray(b) & ~np.asarray(a)):
            return False
    return True


def degrade(x0, mask):
    """D(x0) = mask * x0, zero-filled. Works with numpy arrays or torch tensors.

    x0: [B, N] (or [N]); mask: bool [N] or [B, N]. Returns same type/dtype as x0.
    The returned zeros at missing positions are placeholders, not measurements.
    """
    try:
        import torch

        if isinstance(x0, torch.Tensor):
            m = mask if isinstance(mask, torch.Tensor) else torch.as_tensor(mask)
            m = m.to(device=x0.device, dtype=torch.bool)
            return torch.where(m, x0, torch.zeros((), dtype=x0.dtype, device=x0.device))
    except ImportError:  # pragma: no cover
        pass
    x0 = np.asarray(x0)
    return np.where(np.asarray(mask, dtype=bool), x0, np.zeros((), dtype=x0.dtype))


def budget_code(k, n: int, k_min: int, mode: str = "log_budget"):
    """Deterministic scalar conditioning c(K) (the model's 't' input).

    log_budget:    c = log(N/K) / log(N/K_min)   (0 at full rate, 1 at K_min)
    linear_budget: c = (N - K) / (N - K_min)
    none:          c = 0 (ablation: model is not told the budget)
    K outside the schedule (e.g. held-out or K < K_min) maps to interpolated /
    extrapolated c; whether the model generalizes there is an empirical question.
    """
    k = np.asarray(k, dtype=np.float64)
    if mode == "none" or n == k_min:
        return np.zeros_like(k)
    if mode == "log_budget":
        return np.log(n / k) / math.log(n / k_min)
    if mode == "linear_budget":
        return (n - k) / (n - k_min)
    raise ValueError(f"unknown cond mode {mode!r}; choose from {COND_MODES}")


def reverse_budget_path(schedule_budgets: Sequence[int], k_obs: int, nfe="all") -> list[int]:
    """Ascending budget path [K_obs, ..., N] for the progressive reverse process.

    The full path is K_obs followed by every schedule budget larger than K_obs,
    so K_obs need not belong to the schedule (held-out budgets). `nfe` = number
    of model calls = number of transitions: 'all' or an int. For an int, the
    intermediate states are chosen at round_half_up(linspace) positions of the
    full path. Raises UnrealizableNFE if nfe exceeds the available transitions.
    K_obs == N gives [N] (identity, zero transitions).
    """
    n = max(int(b) for b in schedule_budgets)
    k_obs = _as_int(k_obs, "k_obs")
    if not 1 <= k_obs <= n:
        raise ValueError(f"K_obs={k_obs} outside [1, {n}]")
    full = [k_obs] + sorted({int(b) for b in schedule_budgets if int(b) > k_obs})
    available = len(full) - 1
    if nfe == "all" or available == 0:
        if nfe not in ("all", 0) and available == 0:
            raise UnrealizableNFE(f"K_obs=N={n}: no reverse transitions available")
        return full
    nfe = _as_int(nfe, "nfe")
    if nfe < 1:
        raise ValueError("nfe must be >= 1")
    if nfe > available:
        raise UnrealizableNFE(f"nfe={nfe} > {available} available transitions for K_obs={k_obs}")
    pos = _round_half_up(np.linspace(0, available, nfe + 1))
    if np.unique(pos).size != nfe + 1:
        raise AssertionError("path position rounding produced duplicates")
    return [full[i] for i in pos]


# ---------------------------------------------------------------------------
# Bundle
# ---------------------------------------------------------------------------
@dataclass
class ForwardProcess:
    """Forward operator family {D_t}: schedule + pattern (+ priority order)."""

    schedule: Schedule
    pattern: str
    include_endpoints: bool = True
    priority_seed: int = 0
    noise_std: float = 0.0
    order: np.ndarray | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.pattern not in ALL_PATTERNS:
            raise ValueError(f"unknown pattern {self.pattern!r}")
        if self.noise_std != 0.0:
            raise NotImplementedError(
                "noise_std != 0 is not implemented in v0.1: the forward process is noiseless "
                "point removal; a noisy observation model needs its own DC/metric definition")
        if self.order is None:
            self.order = make_priority(self.n, self.pattern, self.priority_seed, self.include_endpoints)

    @property
    def n(self) -> int:
        return self.schedule.n

    @property
    def nested(self) -> bool:
        return self.pattern in NESTED_PATTERNS

    def mask(self, k: int) -> np.ndarray:
        return mask_at_budget(self.n, k, self.pattern, self.order)

    def schedule_masks(self) -> np.ndarray:
        """bool [T+1, N], row t = m_t (descending budgets)."""
        return np.stack([self.mask(k) for k in self.schedule.budgets])

    def to_dict(self) -> dict:
        return dict(
            pattern=self.pattern,
            nested=self.nested,
            include_endpoints=self.include_endpoints,
            priority_seed=self.priority_seed,
            noise_std=self.noise_std,
            schedule=self.schedule.to_dict(),
            order=None if self.order is None else self.order.tolist(),
        )


def build_forward(cfg_forward: dict, n: int, pattern: str | None = None) -> ForwardProcess:
    """Construct a ForwardProcess from the `forward` config section and inspected N."""
    sched = make_schedule(
        n=n,
        k_min=cfg_forward["k_min"],
        mode=cfg_forward.get("schedule", "explicit"),
        steps=cfg_forward.get("steps"),
        explicit_budgets=cfg_forward.get("budgets"),
    )
    return ForwardProcess(
        schedule=sched,
        pattern=pattern or cfg_forward.get("pattern", "nested_uniform"),
        include_endpoints=bool(cfg_forward.get("include_endpoints", True)),
        priority_seed=int(cfg_forward.get("priority_seed", 0)),
        noise_std=float(cfg_forward.get("noise_std", 0.0)),
    )
