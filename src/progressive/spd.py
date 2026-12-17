"""Sign-separated Progressive Degradation (SPD) input encoding — v0.4 opt-in option.

Only the FIRST residual-network feature channel of `interpolation_residual` (xmp) changes;
the canonical state z (normalized, zero-filled), the interpolation p = Interp(z, m), the
target, the loss, the prediction units and hard DC are exactly those of P0.

Definitions (instruction.md v0.4 §2)
-----------
v      = mu + sigma * z                        train-only AffineNorm (normalized -> V)
u(v)   = (v - v_min) / (v_max - v_min) + delta  declared calibration bounds (+/-5 V), delta = 1e-4
         inverse v = (u - delta) * (v_max - v_min) + v_min
t(K)   = log(N/K) / log(N/K_min)               == the model's log_budget code c(K) (t(N)=0, t(K_min)=1)
q      = where(m, u(v), fill)                  first feature channel  [B, N]
fill   = 0                         positive_zero      (S0)
       = -lambda * g(t)            negative_constant  (S1; eps = 1)
       = -lambda * g(t) * eps      negative_noise     (S2 fixed g / S3 learned g)
         lambda = `amplitude` (v0.4.1; finite > 0, default 1.0 = v0.4 arithmetic path exactly:
         the multiplication is skipped when lambda == 1). Effective amplitude lambda*g(t)
         has endpoint values 0 (K=N) and lambda (K=K_min).
g(t)   = t                  schedule fixed
       = t ** alpha_fixed   schedule fixed_power (v0.4.1 option; no trainable parameter)
       = t ** alpha         schedule learned_power,  alpha = a_min + (a_max - a_min) * sigmoid(rho),
                            rho trainable (nn.Parameter), rho_init = logit((alpha_init - a_min)/(a_max - a_min)),
                            computed as where(t == 0, 0, exp(alpha * log(clamp_min(t, 1e-12))))
eps    = max(|N(0,1)| / sqrt(2/pi), eps_floor)   float32, independent per sample index and waveform,
                                                 E[eps] ~= 1 (matches the constant arm's magnitude)
For t > 0 every missing entry of q is strictly negative and every genuine active entry is
strictly positive; so m == (q > 0) on genuine inputs. Noise is never added to measured samples.

Shapes / units: z float32 [B, N] normalized; m bool [B, N] or [N]; t float32 [B] (unitless);
eps float32 [B, N] (unitless, > 0); q float32 [B, N] (unitless encoded value).

Pseudo-values (progressive evaluation only): active entries that are NOT original
observations (m & ~m_obs) are model outputs and may map to u <= 0. Only in q, those are
floored at delta (max(u, delta)); canonical state, interpolation, targets and predictions
are untouched. Counts of generated / floored / above-range (u > 1 + delta, not clipped)
pseudo-values are exposed in `last_counts` when m_obs is given. Genuine values (training,
direct inference, original observations) are never clamped: out-of-range genuine values
raise (tolerance GENUINE_RANGE_TOL in u units for float32 roundoff only).

Noise reproducibility (§4)
------------------
train : one CPU torch.Generator seeded seed + TRAIN_NOISE_SEED_OFFSET, one [B, N] draw per
        batch presentation (only for negative_noise; other arms draw nothing). Independent
        of the data-order / budget generator.
eval  : keyed bank, row seed = sha256("spd-eps-v1|base|draw|file|segment|block")[:8]
        (no Python hash), base = seed + EVAL_NOISE_SEED_OFFSET -> invariant to batching/order.
val   : the same keyed construction with base = seed + VAL_NOISE_SEED_OFFSET, draw 0, fixed
        for all epochs.
"""
from __future__ import annotations

import hashlib
import math
from typing import Callable, Sequence

import numpy as np
import torch
from torch import nn

REPRESENTATION_VERSION = "spd-v1"
LEGACY_VERSION = "legacy-zero-fill-v1"
MODES = ("legacy", "positive_zero", "negative_constant", "negative_noise")
NEGATIVE_MODES = ("negative_constant", "negative_noise")
SCHEDULES = ("fixed", "fixed_power", "learned_power")
MASK_CHANNELS = ("explicit", "zero_placeholder")
DEFAULTS = dict(mode="legacy", schedule="fixed", alpha_min=0.25, alpha_max=4.0, alpha_init=1.0,
                voltage_min=-5.0, voltage_max=5.0, delta=1e-4, mask_channel="explicit", eps_floor=1e-6,
                amplitude=1.0, alpha_fixed=1.0)
TRAIN_NOISE_SEED_OFFSET = 104729
EVAL_NOISE_SEED_OFFSET = 130363
VAL_NOISE_SEED_OFFSET = 155921      # not given by the instruction ("separately seeded"); chosen here
T_LOG_FLOOR = 1e-12
GENUINE_RANGE_TOL = 1e-5            # u units (= 1e-4 V for +/-5 V): float32 roundoff of mu + sigma*z only
EPS_LAW = "eps = max(|N(0,1)| / sqrt(2/pi), eps_floor), float32, i.i.d. per sample index and waveform"
RNG_ALGORITHM = "torch.Generator(device='cpu') (mt19937) + torch.randn float32"
T_DEFINITION = "t(K) = log(N/K) / log(N/K_min) (== log_budget code c(K))"


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def resolve_encoding_cfg(cfg: dict | None) -> dict:
    """Validated, minimal encoding description (idempotent). Legacy -> {'mode': 'legacy'}.

    Only keys meaningful for the selected mode are kept, so two arms compare equal iff
    their encodings are identical. positive_zero ignores `schedule: fixed` (no fill) and
    rejects `learned_power`. mask_channel zero_placeholder (optional S5-S7) is not
    implemented in this phase and is rejected.
    v0.4.1: negative modes always carry `amplitude` (a v0.4 description without it is
    canonicalized to 1.0, the value v0.4 used). amplitude != 1 is an error for legacy /
    positive_zero (no fill); alpha_fixed != 1 is an error unless schedule = fixed_power.
    """
    raw = dict(cfg or {})
    version = raw.pop("version", None)
    unknown = set(raw) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"model.input_encoding: unknown keys {sorted(unknown)}; allowed {sorted(DEFAULTS)}")
    c = dict(DEFAULTS, **raw)
    mode = c["mode"]
    if mode not in MODES:
        raise ValueError(f"model.input_encoding.mode must be one of {MODES}, got {mode!r}")
    amp = _positive_finite(c["amplitude"], "amplitude")
    a_fix = _positive_finite(c["alpha_fixed"], "alpha_fixed")
    if mode not in NEGATIVE_MODES and amp != 1.0:
        raise ValueError(f"amplitude={amp} has no meaning for mode={mode} (no negative fill); leave it at 1.0")
    if mode not in NEGATIVE_MODES and a_fix != 1.0:
        raise ValueError(f"alpha_fixed={a_fix} has no meaning for mode={mode} (no negative fill)")
    if mode == "legacy":
        return dict(mode="legacy")
    if version is not None and version != REPRESENTATION_VERSION:
        raise ValueError(f"input_encoding version {version!r} != {REPRESENTATION_VERSION!r}")
    if c["mask_channel"] not in MASK_CHANNELS:
        raise ValueError(f"model.input_encoding.mask_channel must be one of {MASK_CHANNELS}")
    if c["mask_channel"] != "explicit":
        raise NotImplementedError("mask_channel=zero_placeholder (optional S5-S7 mask-channel ablation) is not "
                                  "implemented in v0.4 phase 1")
    vmin, vmax, delta = float(c["voltage_min"]), float(c["voltage_max"]), float(c["delta"])
    if not (math.isfinite(vmin) and math.isfinite(vmax) and vmax > vmin):
        raise ValueError(f"invalid voltage bounds [{vmin}, {vmax}]")
    if not (math.isfinite(delta) and delta > 0):
        raise ValueError("delta must be finite and > 0")
    out = dict(version=REPRESENTATION_VERSION, mode=mode, voltage_min=vmin, voltage_max=vmax, delta=delta,
               mask_channel=c["mask_channel"])
    sched = c["schedule"]
    if mode == "positive_zero":
        if sched not in (None, "fixed", "none"):
            raise ValueError("positive_zero has no fill; schedule must be fixed/none (ignored)")
        out["schedule"] = "none"
        return out
    if sched not in SCHEDULES:
        raise ValueError(f"model.input_encoding.schedule must be one of {SCHEDULES} for {mode}")
    out["schedule"] = sched
    out["amplitude"] = amp
    if sched == "fixed_power":
        out["alpha_fixed"] = a_fix
    elif a_fix != 1.0:
        raise ValueError(f"alpha_fixed={a_fix} is used only by schedule=fixed_power (got {sched})")
    if sched == "learned_power":
        a0, a1, ai = float(c["alpha_min"]), float(c["alpha_max"]), float(c["alpha_init"])
        if not (0 < a0 < ai < a1):
            raise ValueError(f"need 0 < alpha_min < alpha_init < alpha_max, got {a0}, {ai}, {a1}")
        out.update(alpha_min=a0, alpha_max=a1, alpha_init=ai)
    if mode == "negative_noise":
        fl = float(c["eps_floor"])
        if not (fl > 0 and math.isfinite(fl)):
            raise ValueError("eps_floor must be > 0")
        out["eps_floor"] = fl
    return out


def _positive_finite(x, name: str) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise ValueError(f"model.input_encoding.{name} must be a number, got {x!r}") from None
    if not (math.isfinite(v) and v > 0):
        raise ValueError(f"model.input_encoding.{name} must be finite and > 0, got {x!r} "
                         "(amplitude 0 = use mode positive_zero)")
    return v


def describe_encoding(enc_cfg: dict, seed: int | None = None) -> dict:
    """Checkpoint/run metadata for the encoding (§6): versions, bounds, eps law and seed policy."""
    if enc_cfg.get("mode", "legacy") == "legacy":
        return dict(mode="legacy", representation_version=LEGACY_VERSION,
                    first_feature="z * m (normalized zero-filled state)")
    d = dict(enc_cfg, representation_version=REPRESENTATION_VERSION, t_definition=T_DEFINITION,
             u_definition="u = (v - v_min)/(v_max - v_min) + delta; v = mu + sigma*z (train-only norm)",
             first_feature="q = where(m, u(v), fill)", pseudo_value_policy="q-only floor max(u, delta) on m & ~m_obs")
    if enc_cfg["mode"] == "negative_noise":
        d.update(eps_law=EPS_LAW, rng_algorithm=RNG_ALGORITHM,
                 train_noise_seed=None if seed is None else int(seed) + TRAIN_NOISE_SEED_OFFSET,
                 val_noise_seed_base=None if seed is None else int(seed) + VAL_NOISE_SEED_OFFSET,
                 eval_noise_seed_base=None if seed is None else int(seed) + EVAL_NOISE_SEED_OFFSET,
                 seed_policy=("train: sequential generator seed+104729, one [B,N] draw per batch; val/eval: keyed "
                              "bank sha256('spd-eps-v1|base|draw|file|segment|block')[:8], val base seed+155921 "
                              "draw 0, eval base seed+130363"))
    if enc_cfg.get("schedule") == "learned_power":
        d["rho_init"] = rho_init(enc_cfg["alpha_init"], enc_cfg["alpha_min"], enc_cfg["alpha_max"])
    if enc_cfg["mode"] in NEGATIVE_MODES:
        d["fill_definition"] = ("fill = -amplitude * g(t)" + (" * eps" if enc_cfg["mode"] == "negative_noise" else "")
                                + "; effective amplitude = amplitude * g(t)")
        d["schedule_definition"] = {"fixed": "g = t", "fixed_power": f"g = t ** {enc_cfg.get('alpha_fixed')}",
                                    "learned_power": "g = t ** alpha, alpha = a_min + (a_max-a_min)*sigmoid(rho)"
                                    }[enc_cfg["schedule"]]
    return d


def rho_init(alpha_init: float, alpha_min: float, alpha_max: float) -> float:
    p = (alpha_init - alpha_min) / (alpha_max - alpha_min)
    return math.log(p / (1.0 - p))


# ---------------------------------------------------------------------------
# Schedule and encoder
# ---------------------------------------------------------------------------
class AmplitudeSchedule(nn.Module):
    """g(t) for t in [0, 1]: fixed g = t, or learned g = t**alpha with a bounded alpha."""

    def __init__(self, kind: str, alpha_min: float = 0.25, alpha_max: float = 4.0, alpha_init: float = 1.0,
                 alpha_fixed: float = 1.0):
        super().__init__()
        if kind not in SCHEDULES:
            raise ValueError(f"schedule must be one of {SCHEDULES}")
        self.kind = kind
        self.alpha_min, self.alpha_max = float(alpha_min), float(alpha_max)
        self.alpha_fixed = _positive_finite(alpha_fixed, "alpha_fixed")
        if kind == "learned_power":
            self.rho = nn.Parameter(torch.tensor(rho_init(alpha_init, alpha_min, alpha_max), dtype=torch.float32))

    @property
    def learnable(self) -> bool:
        return self.kind == "learned_power"

    def alpha(self) -> torch.Tensor | None:
        if not self.learnable:
            return None
        return self.alpha_min + (self.alpha_max - self.alpha_min) * torch.sigmoid(self.rho)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if self.kind == "fixed":
            return t
        a = self.alpha() if self.learnable else self.alpha_fixed
        g = torch.exp(a * torch.log(t.clamp_min(T_LOG_FLOOR)))
        return torch.where(t == 0, torch.zeros_like(g), g)


class SPDEncoder(nn.Module):
    """q = where(m, u(mu + sigma*z), fill). Buffers norm_mean/norm_std (V) are set from the
    train-only AffineNorm (set_norm) and saved in the state dict; NaN until set."""

    def __init__(self, enc_cfg: dict):
        super().__init__()
        cfg = resolve_encoding_cfg(enc_cfg)
        if cfg["mode"] == "legacy":
            raise ValueError("SPDEncoder is only for non-legacy encodings")
        self.cfg = cfg
        self.mode = cfg["mode"]
        self.vmin, self.vmax, self.delta = cfg["voltage_min"], cfg["voltage_max"], cfg["delta"]
        self.eps_floor = cfg.get("eps_floor", DEFAULTS["eps_floor"])
        self.amplitude = float(cfg.get("amplitude", 1.0))
        self.register_buffer("norm_mean", torch.tensor(float("nan"), dtype=torch.float32))
        self.register_buffer("norm_std", torch.tensor(float("nan"), dtype=torch.float32))
        self.schedule = (AmplitudeSchedule(cfg["schedule"], cfg.get("alpha_min", 0.25), cfg.get("alpha_max", 4.0),
                                           cfg.get("alpha_init", 1.0), cfg.get("alpha_fixed", 1.0))
                         if self.mode in NEGATIVE_MODES else None)
        self.last_counts: dict | None = None

    @property
    def needs_eps(self) -> bool:
        return self.mode == "negative_noise"

    @property
    def learnable(self) -> bool:
        return self.schedule is not None and self.schedule.learnable

    def set_norm(self, mean: float, std: float) -> None:
        if not (math.isfinite(mean) and math.isfinite(std) and std > 0):
            raise ValueError("invalid normalization for SPD encoder")
        self.norm_mean.fill_(float(mean))
        self.norm_std.fill_(float(std))

    def u_from_z(self, z: torch.Tensor) -> torch.Tensor:
        v = self.norm_mean + self.norm_std * z
        return (v - self.vmin) / (self.vmax - self.vmin) + self.delta

    def u_from_v(self, v: torch.Tensor) -> torch.Tensor:
        return (v - self.vmin) / (self.vmax - self.vmin) + self.delta

    def v_from_u(self, u: torch.Tensor) -> torch.Tensor:
        return (u - self.delta) * (self.vmax - self.vmin) + self.vmin

    def g(self, t: torch.Tensor) -> torch.Tensor:
        if self.schedule is None:
            return torch.zeros_like(t)
        return self.schedule(t)

    def effective_amplitude(self, t: torch.Tensor) -> torch.Tensor:
        """lambda * g(t): magnitude of the constant fill / scale of the noise fill."""
        g = self.g(t)
        return g if self.amplitude == 1.0 else g * self.amplitude

    def forward(self, z: torch.Tensor, m: torch.Tensor, t: torch.Tensor, eps: torch.Tensor | None = None,
                m_obs: torch.Tensor | None = None) -> torch.Tensor:
        if not bool(torch.isfinite(self.norm_std)):
            raise RuntimeError("SPD encoder normalization not set (call set_norm or load a checkpoint)")
        m = m.to(torch.bool).expand_as(z)
        t = t.reshape(-1).to(z.dtype)
        if t.shape[0] != z.shape[0]:
            raise ValueError(f"t must have one value per row, got {tuple(t.shape)} for z {tuple(z.shape)}")
        if bool(((t < 0) | (t > 1)).any()):
            raise ValueError("t(K) outside [0, 1] (K below K_min / extrapolation not supported)")
        u = self.u_from_z(z)
        genuine = m if m_obs is None else (m & m_obs.to(torch.bool).expand_as(z))
        bad = genuine & ~((u > 0) & (u <= 1.0 + self.delta + GENUINE_RANGE_TOL))
        if bool(bad.any()):
            vv = self.v_from_u(u[bad])
            raise ValueError(f"{int(bad.sum())} genuine active values outside the declared bounds "
                             f"[{self.vmin}, {self.vmax}] V (e.g. {float(vv.flatten()[0]):.6g} V); never clipped")
        if m_obs is not None:
            gen = m & ~genuine
            self.last_counts = dict(generated=int(gen.sum()), floored=int((gen & (u < self.delta)).sum()),
                                    above=int((gen & (u > 1.0 + self.delta)).sum()))
            u = torch.where(gen, u.clamp_min(self.delta), u)
        else:
            self.last_counts = None
        if self.mode == "positive_zero":
            if eps is not None:
                raise ValueError("positive_zero takes no eps")
            fill = torch.zeros((), dtype=z.dtype, device=z.device)
        else:
            g = self.effective_amplitude(t).reshape(-1, 1)   # lambda == 1: identical to v0.4
            if self.mode == "negative_noise":
                if eps is None:
                    raise ValueError("negative_noise requires an explicit eps tensor (no hidden RNG in forward)")
                if eps.shape != z.shape:
                    raise ValueError(f"eps shape {tuple(eps.shape)} != z shape {tuple(z.shape)}")
                fill = -g * eps.to(z.dtype)
            else:
                if eps is not None:
                    raise ValueError("negative_constant uses eps = 1; do not pass eps")
                fill = -g.expand_as(z)
        return torch.where(m, u, fill)


def spd_encoder_of(model: nn.Module) -> SPDEncoder | None:
    return getattr(model, "encoder", None)


def schedule_state(enc: SPDEncoder | None) -> dict | None:
    """Plain floats {alpha, rho} of a learned schedule (None otherwise). Logging only."""
    if enc is None or not enc.learnable:
        return None
    with torch.no_grad():
        return dict(alpha=float(enc.schedule.alpha()), rho=float(enc.schedule.rho))


def g_table(enc: SPDEncoder, budgets: Sequence[int], n: int, k_min: int, effective: bool = False) -> dict[int, float]:
    """g(t(K)) per budget (logging; float64 t then float32 like training codes).
    effective=True: lambda * g(t(K)) (v0.4.1)."""
    from .forward import budget_code
    ks = [int(k) for k in budgets]
    t = torch.as_tensor(budget_code(np.array(ks), n, k_min, "log_budget"), dtype=torch.float32)
    with torch.no_grad():
        tt = t.to(enc.norm_std.device)
        g = (enc.effective_amplitude(tt) if effective else enc.g(tt)).cpu()
    return {k: float(v) for k, v in zip(ks, g)}


# ---------------------------------------------------------------------------
# Noise
# ---------------------------------------------------------------------------
def eps_from_normal(nrm: torch.Tensor, floor: float) -> torch.Tensor:
    return (nrm.abs() / math.sqrt(2.0 / math.pi)).clamp_min(floor)


def draw_train_eps(gen: torch.Generator, b: int, n: int, floor: float) -> torch.Tensor:
    """[b, n] float32 on CPU from the dedicated train-noise generator."""
    return eps_from_normal(torch.randn((b, n), generator=gen, dtype=torch.float32), floor)


def row_seed(base_seed: int, draw: int, file: str, segment: str, block: int) -> int:
    key = f"spd-eps-v1|{int(base_seed)}|{int(draw)}|{file}|{segment}|{int(block)}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little") & ((1 << 63) - 1)


def noise_bank(keys: Sequence[tuple[str, str, int]], n: int, base_seed: int, draw: int, floor: float) -> torch.Tensor:
    """[len(keys), n] float32 eps; row r depends only on (base_seed, draw, keys[r])."""
    out = torch.empty((len(keys), n), dtype=torch.float32)
    for r, (f, s, b) in enumerate(keys):
        g = torch.Generator(device="cpu").manual_seed(row_seed(base_seed, draw, f, s, b))
        out[r] = torch.randn(n, generator=g, dtype=torch.float32)
    return eps_from_normal(out, floor)


def ws_keys(ws, idx: Sequence[int]) -> list[tuple[str, str, int]]:
    return [(str(ws.file[i]), str(ws.segment[i]), int(ws.block[i])) for i in idx]


def tensor_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def bind_predict(predict: Callable, eps: torch.Tensor | None = None, m_obs: torch.Tensor | None = None,
                 encoder: SPDEncoder | None = None, counter: dict | None = None) -> Callable:
    """predict(z, m, k) with a fixed per-row eps and the immutable original mask m_obs.

    The SAME eps is used at every call (every reverse step); t is the model's c(K) of the
    current step. If `counter` is given, pseudo-value counts are accumulated per active
    budget k: counter[k] = {calls, generated, floored, above}.
    """
    def f(z: torch.Tensor, m: torch.Tensor, k: int) -> torch.Tensor:
        if eps is not None and eps.shape != z.shape:
            raise ValueError(f"bound eps {tuple(eps.shape)} does not match batch {tuple(z.shape)}")
        out = predict(z, m, k, eps=eps, m_obs=m_obs)
        if counter is not None and encoder is not None and encoder.last_counts is not None:
            slot = counter.setdefault(int(k), dict(calls=0, generated=0, floored=0, above=0))
            slot["calls"] += 1
            for key in ("generated", "floored", "above"):
                slot[key] += encoder.last_counts[key]
        return out
    return f


def merge_counts(counters: Sequence[dict]) -> dict:
    out: dict = {}
    for c in counters:
        for k, v in c.items():
            slot = out.setdefault(int(k), dict(calls=0, generated=0, floored=0, above=0))
            for key in slot:
                slot[key] += v[key]
    return dict(sorted(out.items()))


def check_bounds(ws, enc_cfg: dict, source: str, tol_v: float = 1e-6) -> dict:
    """Validate that the declared encoding bounds are the data's calibration range (§2).

    nhf: every inspected file/segment must have calibration unit 'volt (V)' and physical
    range exactly [voltage_min, voltage_max]. synthetic: declared bounds (pipeline test).
    Both: all values finite and inside the bounds (+ tol_v float32 roundoff). Raises.
    """
    vmin, vmax = enc_cfg["voltage_min"], enc_cfg["voltage_max"]
    rep = dict(voltage_min=vmin, voltage_max=vmax, tolerance_V=tol_v, source=source)
    if source == "nhf":
        segs = ws.report.get("segments") or []
        per = {}
        for name, info in (ws.report.get("inspection") or {}).items():
            for sid in segs:
                cal = info["segments"][sid]["calibration"]
                per[f"{name}:{sid}"] = dict(unit=cal["unit"], phys_lo=cal["phys_lo"], phys_hi=cal["phys_hi"])
                if cal["unit"] != "volt (V)" or not (abs(cal["phys_lo"] - vmin) < 1e-9 and abs(cal["phys_hi"] - vmax) < 1e-9):
                    raise ValueError(f"{name}/{sid}: calibration {cal['phys_lo']}..{cal['phys_hi']} {cal['unit']!r} "
                                     f"!= declared SPD bounds [{vmin}, {vmax}] V; do not reuse this scale")
        if not per:
            raise ValueError("no calibration inspection available for SPD bounds check")
        rep["calibration"] = per
    else:
        rep["calibration"] = "synthetic: explicitly declared bounds (pipeline test only)"
    x = ws.x
    if not np.isfinite(x).all():
        raise ValueError("non-finite waveform values")
    lo, hi = float(x.min()), float(x.max())
    rep.update(data_min_V=lo, data_max_V=hi)
    if lo < vmin - tol_v or hi > vmax + tol_v:
        raise ValueError(f"data range [{lo}, {hi}] V outside declared SPD bounds [{vmin}, {vmax}] V")
    return rep
