"""Spatial Stage 1 models: the existing point-wise P with an extended input projection (instruction §3, §4).

Base (reused unchanged): src.progressive.model.InterpolationResidualMLP (legacy encoding, input_mode
xmp, linear interpolation, zero-init output) built by `build_model`:
    a_p = [z_p * m, m, p_p]  (3N),  p_p = Interp_linear(z_p, m)
    h0  = W_a a_p + b                                   (base.inp)
    x_hat = p_p + Out(Blocks(h0, Emb(c(K))))           (normalized units; hard DC is applied outside)

SpatialP adds ONE bias-free linear map of the context feature to the first hidden layer:
    h0 = W_a a_p + b + W_C C_p
which is exactly a single input projection on concat[a_p, C_p] whose context columns W_C start at 0
(so the untrained spatial model equals the center-only P). Blocks, budget embedding, output norm,
residual head and the interpolation skip are the base modules themselves.

Context features (z_q = observed-only normalized zero-filled [B, 8, N], shared mask m):
    none    : no context (SP-B0 and the widened capacity controls; forward == base forward)
    uniform : C = (1/8) sum_i z_qi                         (N)      input projection 4N
    wmean   : C = sum_i softmax(alpha)_i z_qi              (N)      alpha: 8 logits, zero init
    concat  : C = [z_q1; ...; z_q8] (slot-major flatten)   (8N)     input projection 11N
Weighted mean = per-slot scalar times one shared matrix (W_C w_i); concatenation lets every slot
have its own matrix W_C,i. Masked entries are excluded with torch.where before AND after aggregation.
"""
from __future__ import annotations

import copy
import hashlib
import math

import torch
from torch import nn

from src.progressive.model import InterpolationResidualMLP, build_model, count_parameters
from src.progressive.utils import seed_everything

CONTEXTS = ("none", "uniform", "wmean", "concat")
NSLOT = 8


class SpatialP(nn.Module):
    def __init__(self, base: InterpolationResidualMLP, context: str = "none", n_slots: int = NSLOT):
        super().__init__()
        if context not in CONTEXTS:
            raise ValueError(f"context must be one of {CONTEXTS}, got {context!r}")
        if not isinstance(base, InterpolationResidualMLP):
            raise TypeError("SpatialP wraps the existing InterpolationResidualMLP (P) only")
        if base.input_mode != "xmp" or getattr(base, "encoder", None) is not None:
            raise ValueError("Stage 1 uses the legacy-encoding xmp P (no SPD encoder)")
        self.base = base
        self.context = context
        self.n_slots = int(n_slots)
        self.n = int(base.n)
        self.hidden = int(base.inp.out_features)
        if context == "none":
            self.ctx_proj = None
        else:
            dim = self.n * (self.n_slots if context == "concat" else 1)
            self.ctx_proj = nn.Linear(dim, self.hidden, bias=False)
            nn.init.zeros_(self.ctx_proj.weight)          # starts exactly as the center-only P
        if context == "wmean":
            self.alpha = nn.Parameter(torch.zeros(self.n_slots))
        else:
            self.register_parameter("alpha", None)

    @property
    def input_dim(self) -> int:
        return 3 * self.n + (0 if self.ctx_proj is None else self.ctx_proj.in_features)

    def weights(self) -> torch.Tensor | None:
        """[8] aggregation weights (uniform: fixed 1/8; wmean: softmax(alpha), numerically stable)."""
        if self.context == "uniform":
            return torch.full((self.n_slots,), 1.0 / self.n_slots, device=self.base.inp.weight.device)
        if self.context == "wmean":
            return torch.softmax(self.alpha, dim=0)
        return None

    def aggregate(self, ctx: torch.Tensor, m_t: torch.Tensor) -> torch.Tensor:
        """ctx [B, 8, N] observed-only contexts, m_t [B, N] -> C [B, N] (mean) or [B, 8N] (concat)."""
        b = ctx.shape[0]
        mb = m_t.to(torch.bool)
        if mb.dim() == 1:
            mb = mb.expand(b, self.n)
        zero = torch.zeros((), dtype=ctx.dtype, device=ctx.device)
        ctx = torch.where(mb[:, None, :], ctx, zero)
        if self.context == "concat":
            return ctx.reshape(b, self.n_slots * self.n)
        w = self.weights().to(ctx.dtype)
        return torch.where(mb, torch.einsum("q,bqn->bn", w, ctx), zero)

    def forward(self, x_t: torch.Tensor, m_t: torch.Tensor, c: torch.Tensor,
                ctx: torch.Tensor | None = None) -> torch.Tensor:
        if self.context == "none":
            if ctx is not None:
                raise ValueError("center-only model received a context")
            return self.base(x_t, m_t, c)
        if ctx is None or tuple(ctx.shape) != (x_t.shape[0], self.n_slots, self.n):
            raise ValueError(f"context [B, {self.n_slots}, {self.n}] required, got "
                             f"{None if ctx is None else tuple(ctx.shape)}")
        b = self.base
        m = m_t.to(x_t.dtype)
        p = b.interpolate(x_t, m_t)
        h = b.inp(torch.cat([x_t * m, m, p], dim=1)) + self.ctx_proj(self.aggregate(ctx, m_t))
        e = b.embed(c) if b.embed is not None else None
        for blk in b.blocks:
            h = blk(h, e)
        return p + b.out(b.out_norm(h))


# ---------------------------------------------------------------------------
# parameter counts / capacity matching
# ---------------------------------------------------------------------------
def p_param_count(n: int, hidden: int, depth: int, cond_dim: int, n_freq: int, cond: str = "log_budget") -> int:
    """Closed-form trainable parameter count of InterpolationResidualMLP (xmp, legacy). Verified against
    count_parameters(build_model(...)) whenever a model is built (`build_arm_model`)."""
    use = cond != "none"
    cd = cond_dim if use else 0
    emb = ((1 + 2 * n_freq) * cond_dim + cond_dim + cond_dim * cond_dim + cond_dim) if use else 0
    inp = 3 * n * hidden + hidden
    blk = 2 * hidden + (cd * hidden + hidden if cd > 0 else 0) + 2 * (hidden * hidden + hidden)
    return int(emb + inp + depth * blk + 2 * hidden + hidden * n + n)


def spatial_param_count(n: int, hidden: int, depth: int, cond_dim: int, n_freq: int, context: str,
                        cond: str = "log_budget", n_slots: int = NSLOT) -> int:
    extra = {"none": 0, "uniform": n * hidden, "wmean": n * hidden + n_slots, "concat": n_slots * n * hidden}[context]
    return p_param_count(n, hidden, depth, cond_dim, n_freq, cond) + extra


def match_width(target: int, n: int, cfg_model: dict, lo: int, hi: int, tol: float) -> dict:
    """Integer hidden width of a center-only P whose trainable count is closest to `target`
    (parameter-count search only; ties -> smaller width)."""
    best = None
    for w in range(int(lo), int(hi) + 1):
        cnt = p_param_count(n, w, int(cfg_model["depth"]), int(cfg_model["cond_dim"]), int(cfg_model["n_freq"]),
                            cfg_model.get("cond", "log_budget"))
        d = abs(cnt - target)
        if best is None or d < best[0]:
            best = (d, w, cnt)
    _, w, cnt = best
    rel = (cnt - target) / target
    return dict(width=int(w), count=int(cnt), target=int(target), rel_mismatch=float(rel),
                within_tolerance=bool(abs(rel) <= tol), tolerance=float(tol), search=[int(lo), int(hi)],
                rule="argmin |count - target| over integer widths, ties -> smaller width; no training/validation")


def state_sha256(state: dict, prefix: str | None = None) -> str:
    h = hashlib.sha256()
    for k, t in sorted(state.items()):
        if prefix is not None and not k.startswith(prefix):
            continue
        h.update(k.encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def reference_init(cfg_model: dict, n: int, seed: int, deterministic: bool = True) -> dict:
    """Initial state of the center P (hidden = cfg_model['hidden']) for `seed`: exactly what
    seed_everything(seed) + build_model produces (SP-B0's initialization)."""
    seed_everything(seed, deterministic)
    return copy.deepcopy(build_model(cfg_model, n).state_dict())


def build_arm_model(context: str, hidden: int, cfg_model: dict, n: int, seed: int, ref_state: dict | None,
                    deterministic: bool = True) -> tuple[SpatialP, dict]:
    """Fresh model of an arm. Same-hidden arms copy the reference center-P initial state into `base`
    (identical blocks / embedding / head / center input columns); widened controls use the same seed and
    init rule (different shapes -> no exact tensor match). Context columns and alpha start at 0."""
    seed_everything(seed, deterministic)
    base = build_model(dict(cfg_model, hidden=int(hidden)), n)
    copied = False
    if ref_state is not None and int(hidden) == int(cfg_model["hidden"]):
        base.load_state_dict(ref_state)
        copied = True
    model = SpatialP(base, context)
    expect = spatial_param_count(n, int(hidden), int(cfg_model["depth"]), int(cfg_model["cond_dim"]),
                                 int(cfg_model["n_freq"]), context, cfg_model.get("cond", "log_budget"))
    actual = count_parameters(model)
    if actual != expect:
        raise RuntimeError(f"parameter count {actual} != closed form {expect} (context={context}, hidden={hidden})")
    sd = model.state_dict()
    info = dict(context=context, hidden=int(hidden), n_params=int(actual), input_dim=model.input_dim,
                base_init_copied_from_reference=copied, init_sha256=state_sha256(sd),
                base_init_sha256=state_sha256(sd, "base."),
                ctx_proj_zero=bool(model.ctx_proj is None or float(model.ctx_proj.weight.detach().abs().max()) == 0.0),
                alpha_zero=bool(model.alpha is None or float(model.alpha.detach().abs().max()) == 0.0))
    return model, info


def weight_stats(model: SpatialP) -> dict | None:
    """Aggregation weights (uniform / wmean): weights, logits, entropy (nats), n_eff = 1/sum w^2, ..."""
    w = model.weights()
    if w is None:
        return None
    w = w.detach().double().cpu()
    ent = float(-(w * torch.log(w.clamp_min(1e-300))).sum())
    out = dict(weights=[float(v) for v in w], entropy=ent, entropy_max=math.log(model.n_slots),
               n_eff=float(1.0 / (w ** 2).sum()), w_max=float(w.max()), w_min=float(w.min()),
               l1_to_uniform=float((w - 1.0 / model.n_slots).abs().sum()), w_sum=float(w.sum()),
               finite=bool(torch.isfinite(w).all()), nonnegative=bool((w >= 0).all()))
    out["logits"] = None if model.alpha is None else [float(v) for v in model.alpha.detach().double().cpu()]
    return out
