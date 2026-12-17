"""Training of the shared model; checkpoint selection on VALIDATION only.

Teacher forcing (default, v0.1 behaviour): each example is x0 (normalized [N]) and a
budget K drawn uniformly from the training budget set; input x_t = D_K(x0).

Rollout-aware training (train.state_mode = rollout, v0.2 option): after
`rollout_warmup_epochs`, each batch row is additionally selected with probability
`rollout_prob`. For a selected row with observation budget K_obs:
    path = [K_obs, K_1, ..., K_L]   (next larger TRAINING-schedule budgets, K_L < N,
                                     L = min(rollout_steps, available))
    z_L  = partial_reverse(model (no_grad), y_obs = D_{K_obs}(x0), path, rollout_method)
           -> same cold/refresh update rules and hard DC as inference; z_L contains
              only y_obs and model predictions (x0 is never copied into unobserved
              positions)
    loss_roll = objective(model(z_L, m_L, c(K_L)), x0, m_obs, m_next(K_L))
    loss      = loss_teacher_forced + rollout_weight * loss_roll
The teacher-forced loss is always kept. Previous-step predictions are detached
(no_grad). With state_mode = teacher_forced no extra random numbers are drawn, so
v0.1 runs are reproduced exactly.

Unrolled intermediate-state supervision (train.state_mode = unrolled, v0.3 option;
settings under train.unroll, see unroll.py): after unroll.warmup_epochs, rows are
selected with probability unroll.prob using a SEPARATE generator (seed + 7919), so
the batch order and K draws are identical to a teacher-forced run with the same
seed. For selected rows the full reverse path [K_obs, ..., N] is unrolled WITH
gradients through the shared reverse_step (refresh|cold + hard DC):
    loss = loss_TF(raw prediction) + unroll.weight * trajectory_loss(e_1..e_L)
supervision=final uses e_L only, multi = final_weight*e_L + (1-final_weight)*mean(e_<L).
detach_between_steps=True blocks gradients between steps (D-M arm).

Optional extra validation criterion (train.extra_val_criteria: [refresh2]): missing
RMSE after the 2-NFE refresh path [K, next larger training K < N, N]; its best epoch
is saved separately as checkpoints/best_refresh2.pt (validation data only).

SPD input encoding (model.input_encoding, v0.4 option; see spd.py): teacher forcing only
(rollout / unrolled are rejected). For negative_noise, eps [B, N] is drawn per batch from a
DEDICATED generator (seed + 104729) after the data-order draws, so batch order / K draws are
identical to every other arm; validation uses a fixed keyed bank (same draw every epoch).
A learned schedule parameter rho is an ordinary model parameter (same AdamW group / lr /
weight decay / joint gradient clipping); its raw (pre-clip) gradient, alpha, per-K g(t)
and fill magnitudes are logged per epoch.

v0.4.1 (opt-in, defaults keep v0.4 behaviour): train.save_epochs writes milestone
checkpoints epoch_EEE.pt (exact state after epoch EEE) and best_through_EEE.pt (a byte copy
of best.pt at that moment) + checkpoints/milestones.{json,csv}; train.schedule_lr puts the
learned-schedule rho in its own AdamW group. Nothing depends on the epoch cap, so the first
E epochs of a longer run reproduce an E-epoch run (same batch order, K draws, eps, lr).
train_progress.json is rewritten after every epoch (status running -> complete).

Validation score: mean over validation budgets with at least one missing sample of
the missing-sample RMSE (normalized units) of the DIRECT reconstruction with hard DC
(criterion `direct_missing_rmse`, identical for teacher-forced and rollout runs).
"""
from __future__ import annotations

import hashlib
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from .forward import ForwardProcess, budget_code
from .model import count_parameters
from .objectives import get_objective
from .reverse import direct, partial_reverse, refresh, unroll_reverse
from .spd import (TRAIN_NOISE_SEED_OFFSET, bind_predict, draw_train_eps, g_table, schedule_state, spd_encoder_of,
                  tensor_sha256)
from .unroll import resolve_unroll_cfg, step_losses, trajectory_loss, unroll_path
from .utils import progress, save_csv, save_json

STATE_MODES = ("teacher_forced", "rollout", "unrolled")
EXTRA_VAL_CRITERIA = ("refresh2",)
UNROLL_SEED_OFFSET = 7919


def resolve_device(requested: str = "auto") -> tuple[torch.device, dict]:
    """'auto' tries the accelerator with a real kernel (matmul) and falls back to CPU.

    On ROCm builds PyTorch exposes AMD GPUs through the `cuda` device API (HIP); the
    returned info records torch.version.hip and HSA_OVERRIDE_GFX_VERSION, which the
    `microscopy` conda env sets on activation (the kernel fails without it here).
    """
    info: dict = dict(requested=requested, torch_hip=getattr(torch.version, "hip", None),
                      torch_cuda=torch.version.cuda,
                      HSA_OVERRIDE_GFX_VERSION=os.environ.get("HSA_OVERRIDE_GFX_VERSION"),
                      CONDA_DEFAULT_ENV=os.environ.get("CONDA_DEFAULT_ENV"))
    if info["torch_hip"]:
        info["note"] = "ROCm build: device name 'cuda' refers to the AMD GPU via HIP"
    if requested not in ("auto", "cpu", "cuda"):
        raise ValueError(f"device must be auto|cpu|cuda, got {requested}")
    if requested != "cpu" and torch.cuda.is_available():
        try:
            a = torch.randn(64, 64, device="cuda")
            float((a @ a).sum().item())
            torch.cuda.synchronize()
            info.update(device="cuda", name=torch.cuda.get_device_name(0))
            return torch.device("cuda"), info
        except Exception as e:  # noqa: BLE001  (e.g. ROCm 'invalid kernel file' without the env override)
            if requested == "cuda":
                raise
            info["fallback_reason"] = f"accelerator test kernel failed: {type(e).__name__}: {' '.join(str(e).split())[:160]}"
    elif requested == "cuda":
        raise RuntimeError("cuda requested but torch.cuda.is_available() is False")
    info.update(device="cpu")
    return torch.device("cpu"), info


def make_predict_fn(model: torch.nn.Module, n: int, k_min: int, cond_mode: str):
    """Wrap the network as predict(z, m, k) for reverse.py (no grad).

    c(K) uses the given (N, K_min, mode) -- for a loaded checkpoint these must be the
    checkpoint's own values. Inputs are moved to the model's device and the result is
    returned on the input device.
    """
    dev = next(model.parameters()).device

    @torch.no_grad()
    def predict(z: torch.Tensor, m: torch.Tensor, k: int, **enc) -> torch.Tensor:
        c = torch.full((z.shape[0],), float(budget_code(k, n, k_min, cond_mode)), device=dev)
        if not enc:      # legacy call (unchanged)
            return model(z.to(dev), m.to(dev), c).to(z.device)
        enc = {kk: (v.to(dev) if torch.is_tensor(v) else v) for kk, v in enc.items()}
        return model(z.to(dev), m.to(dev), c, **enc).to(z.device)

    return predict


def training_budgets(fwd: ForwardProcess, cfg_train: dict) -> list[int]:
    n = fwd.n
    excl = set(int(k) for k in (cfg_train.get("exclude_budgets") or []))
    out = [int(b) for b in fwd.schedule.budgets
           if (b < n or cfg_train.get("include_full_budget", False)) and b not in excl]
    if not out:
        raise ValueError("empty training budget set")
    return out


def _next_less_degraded(fwd: ForwardProcess, k: int) -> int:
    larger = [b for b in fwd.schedule.budgets if b > k]
    return min(larger) if larger else fwd.n


def _val_predict(predict, model, val_eps, i, batch, m):
    """Legacy: predict unchanged. SPD: bind the fixed validation eps rows and m_obs = m."""
    enc = spd_encoder_of(model)
    if enc is None:
        return predict
    eps = None
    if enc.needs_eps:
        if val_eps is None:
            raise ValueError("negative_noise validation needs a fixed eps bank (val_eps)")
        eps = val_eps[i:i + batch]
    return bind_predict(predict, eps=eps, m_obs=m, encoder=enc)


@torch.no_grad()
def validate(model, x_val: torch.Tensor, fwd: ForwardProcess, budgets: list[int], cond_mode: str,
             batch: int = 1024, val_eps: torch.Tensor | None = None) -> tuple[dict, list[int]]:
    """Direct + DC missing RMSE per budget. Budgets without missing samples (K = N) are
    skipped (their missing RMSE is N/A); raises if no budget remains.
    val_eps: SPD negative_noise only, fixed bank [M_val, N] aligned with x_val rows."""
    model.eval()
    predict = make_predict_fn(model, fwd.n, fwd.schedule.k_min, cond_mode)
    out, skipped = {}, []
    for k in budgets:
        m = torch.as_tensor(fwd.mask(k), device=x_val.device)
        if bool(m.all()):
            skipped.append(int(k))
            continue
        se, cnt = 0.0, 0
        for i in range(0, len(x_val), batch):
            x0 = x_val[i:i + batch]
            y = torch.where(m, x0, torch.zeros((), device=x0.device))
            xh = direct(_val_predict(predict, model, val_eps, i, batch, m), y, m, k).x_hat
            miss = (~m).expand_as(x0)
            se += float(((xh - x0) ** 2)[miss].sum())
            cnt += int(miss.sum())
        out[int(k)] = float(np.sqrt(se / cnt))
    if not out:
        raise ValueError(f"no validation budget with missing samples (all of {budgets} are full rate)")
    return out, skipped


@torch.no_grad()
def validate_refresh2(model, x_val: torch.Tensor, fwd: ForwardProcess, budgets: list[int], allowed: list[int],
                      cond_mode: str, batch: int = 1024, val_eps: torch.Tensor | None = None) -> tuple[dict, list[int]]:
    """Missing RMSE (normalized) after the 2-NFE refresh path [K, next allowed K < N, N].

    Budgets without such a path (no intermediate, or K = N) are skipped; raises if none remain."""
    model.eval()
    predict = make_predict_fn(model, fwd.n, fwd.schedule.k_min, cond_mode)
    out, skipped = {}, []
    for k in budgets:
        pks = unroll_path(allowed, k, fwd.n, 2)
        if pks is None:
            skipped.append(int(k))
            continue
        path = [(kk, torch.as_tensor(fwd.mask(kk), device=x_val.device)) for kk in pks]
        m = path[0][1]
        se, cnt = 0.0, 0
        for i in range(0, len(x_val), batch):
            x0 = x_val[i:i + batch]
            y = torch.where(m, x0, torch.zeros((), device=x0.device))
            xh = refresh(_val_predict(predict, model, val_eps, i, batch, m), y, m, path).x_hat
            miss = (~m).expand_as(x0)
            se += float(((xh - x0) ** 2)[miss].sum())
            cnt += int(miss.sum())
        out[int(k)] = float(np.sqrt(se / cnt))
    if not out:
        raise ValueError(f"no validation budget has a 2-NFE refresh path (budgets {budgets})")
    return out, skipped


def _param_hash(model: torch.nn.Module, exclude_prefix: str | None = None) -> str:
    """sha256 over the sorted state dict; exclude_prefix='encoder.' gives the decoder-only hash
    (v0.4: equal across P0 / S0-S3 at initialization)."""
    h = hashlib.sha256()
    for name, t in sorted(model.state_dict().items()):
        if exclude_prefix and name.startswith(exclude_prefix):
            continue
        h.update(name.encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def resolve_save_epochs(save_epochs, epochs: int) -> tuple[list[int], list[int]]:
    """(kept, excluded): unique positive integer milestones; those > epochs are excluded."""
    vals = list(save_epochs or [])
    out = []
    for v in vals:
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or int(v) < 1:
            raise ValueError(f"train.save_epochs must be positive integers, got {v!r}")
        out.append(int(v))
    if len(set(out)) != len(out):
        raise ValueError(f"train.save_epochs has duplicates: {out}")
    out = sorted(out)
    return [e for e in out if e <= epochs], [e for e in out if e > epochs]


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_optimizer(model: torch.nn.Module, cfg_train: dict) -> tuple[torch.optim.Optimizer, list[dict]]:
    """AdamW. schedule_lr null: ONE group over model.parameters() (exactly v0.4). schedule_lr set:
    group 0 = every parameter except the learned-schedule rho (decoder lr), group 1 = [rho]."""
    lr = float(cfg_train["lr"])
    wd = float(cfg_train.get("weight_decay", 0.0))
    s_lr = cfg_train.get("schedule_lr")
    enc = spd_encoder_of(model)
    rho = enc.schedule.rho if enc is not None and enc.learnable else None
    if s_lr is None:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        names = ["all"]
    else:
        s_lr = float(s_lr)
        if not (np.isfinite(s_lr) and s_lr > 0):
            raise ValueError(f"train.schedule_lr must be finite and > 0, got {s_lr}")
        if rho is None:
            raise ValueError("train.schedule_lr requires a learned schedule (model.input_encoding.schedule=learned_power)")
        params = list(model.parameters())
        dec = [q for q in params if q is not rho]
        if len(dec) != len(params) - 1 or sum(q is rho for q in params) != 1:
            raise RuntimeError("schedule parameter grouping failed (rho missing or duplicated)")
        opt = torch.optim.AdamW([dict(params=dec, lr=lr), dict(params=[rho], lr=s_lr)], lr=lr, weight_decay=wd)
        names = ["decoder", "schedule_rho"]
    groups = [dict(index=gi, name=names[gi], lr=float(g["lr"]), weight_decay=float(g["weight_decay"]),
                   n_tensors=len(g["params"]), n_values=int(sum(q.numel() for q in g["params"])),
                   contains_rho=(rho is not None and any(q is rho for q in g["params"])))
              for gi, g in enumerate(opt.param_groups)]
    seen = [id(q) for g in opt.param_groups for q in g["params"]]
    if len(seen) != len(set(seen)) or set(seen) != {id(q) for q in model.parameters()}:
        raise RuntimeError("optimizer groups must cover every parameter exactly once")
    return opt, groups


def train_model(model: torch.nn.Module, x_train: np.ndarray, x_val: np.ndarray, fwd: ForwardProcess,
                cfg_train: dict, cond_mode: str, run_dir: Path, device: torch.device, seed: int,
                ckpt_extra: dict, logger, val_eps: torch.Tensor | None = None) -> dict:
    """x_train / x_val: float32 [M, N] NORMALIZED (x_val already subset by the caller).
    val_eps: SPD negative_noise only -- fixed validation eps bank [M_val, N] (float32)."""
    n = fwd.n
    k_min = fwd.schedule.k_min
    loss_name = cfg_train.get("loss", "full_mse")
    objective = get_objective(loss_name)
    if loss_name == "incremental" and not fwd.nested:
        raise ValueError("incremental loss requires a nested pattern")
    state_mode = cfg_train.get("state_mode", "teacher_forced")
    if state_mode not in STATE_MODES:
        raise ValueError(f"train.state_mode must be one of {STATE_MODES}")
    r_prob = float(cfg_train.get("rollout_prob", 0.25))
    r_steps = int(cfg_train.get("rollout_steps", 1))
    r_warm = int(cfg_train.get("rollout_warmup_epochs", 1))
    r_weight = float(cfg_train.get("rollout_weight", 1.0))
    r_method = cfg_train.get("rollout_method", "refresh")
    if state_mode == "rollout":
        if not fwd.nested:
            raise ValueError("rollout training requires a nested pattern")
        if not (0.0 <= r_prob <= 1.0) or r_steps < 1 or r_method not in ("cold", "refresh"):
            raise ValueError("invalid rollout settings (prob in [0,1], steps >= 1, method cold|refresh)")
    budgets = training_budgets(fwd, cfg_train)
    val_budgets = [int(k) for k in (cfg_train.get("val_budgets") or budgets)]
    allowed = [k for k in budgets if k < n]          # path waypoints: training budgets only (excluded never)
    extra_val = [str(c) for c in (cfg_train.get("extra_val_criteria") or [])]
    if set(extra_val) - set(EXTRA_VAL_CRITERIA):
        raise ValueError(f"train.extra_val_criteria must be a subset of {EXTRA_VAL_CRITERIA}")
    uc, u_paths = None, {}
    if state_mode == "unrolled":
        if not fwd.nested:
            raise ValueError("unrolled training requires a nested pattern")
        uc = resolve_unroll_cfg(cfg_train.get("unroll"))
        if getattr(model, "interpolation", "linear") == "pchip":
            raise ValueError("unrolled training needs a differentiable interpolation (pchip runs in SciPy)")
        u_paths = {int(k): unroll_path(allowed, k, n, uc["nfe"]) for k in budgets}
    enc = spd_encoder_of(model)
    gen_noise = None
    if enc is not None:
        if state_mode != "teacher_forced":
            raise ValueError(f"SPD input encoding supports train.state_mode=teacher_forced only (got {state_mode}); "
                             "rollout/unrolled would need eps carried through the trajectory (not in v0.4)")
        if not bool(torch.isfinite(enc.norm_std)):
            raise ValueError("SPD encoder normalization not set before training")
        if enc.needs_eps:
            if val_eps is None or tuple(val_eps.shape) != tuple(x_val.shape):
                raise ValueError("negative_noise training needs val_eps with the shape of x_val")
            gen_noise = torch.Generator(device="cpu").manual_seed(seed + TRAIN_NOISE_SEED_OFFSET)
    elif val_eps is not None:
        raise ValueError("val_eps given for a legacy-encoding model")
    gen_u = torch.Generator(device="cpu").manual_seed(seed + UNROLL_SEED_OFFSET)
    masks = torch.as_tensor(np.stack([fwd.mask(k) for k in budgets]), device=device)
    next_masks = torch.as_tensor(np.stack([fwd.mask(_next_less_degraded(fwd, k)) for k in budgets]),
                                 device=device)
    codes = torch.as_tensor(budget_code(np.array(budgets), n, k_min, cond_mode), dtype=torch.float32,
                            device=device)
    mask_cache = {int(k): torch.as_tensor(fwd.mask(int(k)), device=device) for k in fwd.schedule.budgets}
    xtr = torch.as_tensor(x_train, device=device)
    xva = torch.as_tensor(x_val, device=device)
    veps = None if val_eps is None else val_eps.to(device)
    bs = int(cfg_train["batch_size"])
    epochs = int(cfg_train["epochs"])
    max_batches = cfg_train.get("max_batches_per_epoch")
    grad_clip = cfg_train.get("grad_clip", 1.0)
    opt, opt_groups = build_optimizer(model, cfg_train)
    save_eps, save_excluded = resolve_save_epochs(cfg_train.get("save_epochs"), epochs)
    milestones = []
    gen = torch.Generator(device="cpu").manual_seed(seed)
    ckpt_dir = Path(run_dir) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    history, best, best_epoch = [], float("inf"), -1
    best_r2, best_r2_epoch = float("inf"), -1
    calls = dict(grad_forward_calls=0, grad_forward_rows=0, nograd_rollout_calls=0, nograd_rollout_rows=0,
                 rollout_rows_selected=0, rollout_rows_skipped_no_intermediate=0, optimizer_updates=0)
    if state_mode == "unrolled":
        calls.update(unroll_rows_selected=0, unroll_rows_skipped_no_path=0, unroll_trajectories=0,
                     unroll_step_calls=0, unroll_step_rows=0)
    init_hash = _param_hash(model)
    init_decoder_hash = _param_hash(model, "encoder.")
    spd_info = None
    if enc is not None:
        rho = enc.schedule.rho if enc.learnable else None
        groups = opt_groups
        if rho is not None and not any(g["contains_rho"] for g in groups):
            raise RuntimeError("schedule parameter rho is not in the optimizer")
        spd_info = dict(encoding=dict(enc.cfg), learnable=enc.learnable, param_groups=groups,
                        schedule_init=schedule_state(enc),
                        train_noise_seed=(seed + TRAIN_NOISE_SEED_OFFSET) if enc.needs_eps else None,
                        val_eps_sha256=None if val_eps is None else tensor_sha256(val_eps),
                        grad_clip_note="rho is clipped jointly with all parameters (clip_grad_norm_ over model)",
                        grad_stat_note="rho gradient statistics are RAW (before clipping), one value per batch")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def predict_train(z, m, k):
        c = torch.full((z.shape[0],), float(budget_code(k, n, k_min, cond_mode)), device=device)
        return model(z, m, c)

    logger.info(f"train: loss={loss_name} state_mode={state_mode} budgets={budgets} val_budgets={val_budgets} "
                f"M_train={len(xtr)} M_val={len(xva)} bs={bs} epochs={epochs} max_batches={max_batches} "
                f"device={device} params={count_parameters(model):,}"
                + (f" rollout(prob={r_prob}, steps={r_steps}, warmup={r_warm}, weight={r_weight}, "
                   f"method={r_method})" if state_mode == "rollout" else "")
                + (f" unroll={uc} paths={u_paths}" if uc else "")
                + (f" extra_val={extra_val}" if extra_val else ""))
    t_start = time.perf_counter()
    ep_bar = progress(range(1, epochs + 1), desc=f"train[{state_mode}]", unit="epoch")
    for epoch in ep_bar:
        model.train()
        perm = torch.randperm(len(xtr), generator=gen)
        n_batches = len(perm) // bs if len(perm) >= bs else 1
        if max_batches:
            n_batches = min(n_batches, int(max_batches))
        losses, roll_losses = [], []
        u_parts = dict(tf=[], traj=[], final=[], mid=[])
        order_h = hashlib.sha256()
        noise_h = hashlib.sha256() if gen_noise is not None else None
        rho_grads, fill_abs = [], []
        rollout_on = state_mode == "rollout" and epoch > r_warm
        unroll_on = state_mode == "unrolled" and epoch > int(uc["warmup_epochs"])
        t0 = time.perf_counter()
        b_bar = progress(range(n_batches), desc=f"epoch {epoch}/{epochs}", unit="batch", leave=False)
        for b in b_bar:
            idx_cpu = perm[b * bs:(b + 1) * bs]
            j_cpu = torch.randint(len(budgets), (len(idx_cpu),), generator=gen)
            order_h.update(idx_cpu.numpy().tobytes())
            order_h.update(j_cpu.numpy().tobytes())
            idx = idx_cpu.to(device)
            x0 = xtr[idx]
            j = j_cpu.to(device)
            m_t, m_s, c = masks[j], next_masks[j], codes[j]
            x_t = torch.where(m_t, x0, torch.zeros((), device=device))
            if enc is None:
                pred = model(x_t, m_t, c)
            else:
                eps_cpu = draw_train_eps(gen_noise, len(idx_cpu), n, enc.eps_floor) if gen_noise is not None else None
                if eps_cpu is not None:
                    noise_h.update(eps_cpu.numpy().tobytes())
                eps = None if eps_cpu is None else eps_cpu.to(device)
                pred = model(x_t, m_t, c, eps=eps)
            calls["grad_forward_calls"] += 1
            calls["grad_forward_rows"] += len(idx)
            loss = objective(pred, x0, m_t, m_s)
            if rollout_on:
                sel = torch.rand(len(idx), generator=gen) < r_prob
                rows = torch.nonzero(sel).flatten().to(device)
                calls["rollout_rows_selected"] += int(rows.numel())
                parts = []
                for jj in torch.unique(j[rows]).tolist():
                    rr = rows[j[rows] == jj]
                    k_obs = budgets[jj]
                    full = [k_obs] + sorted(int(bb) for bb in fwd.schedule.budgets if bb > k_obs)
                    L = min(r_steps, len(full) - 2)          # keep the rollout state below full rate
                    if L < 1:
                        calls["rollout_rows_skipped_no_intermediate"] += int(rr.numel())
                        continue
                    pks = full[:L + 1]
                    m_obs = mask_cache[k_obs]
                    y = torch.where(m_obs, x0[rr], torch.zeros((), device=device))
                    with torch.no_grad():
                        z = partial_reverse(predict_train, y, m_obs, [(kk, mask_cache[kk]) for kk in pks],
                                            r_method).x_hat
                    calls["nograd_rollout_calls"] += L
                    calls["nograd_rollout_rows"] += L * int(rr.numel())
                    k_l = pks[-1]
                    parts.append((rr, z, k_l, m_obs, _next_less_degraded(fwd, k_l)))
                if parts:
                    z_all = torch.cat([p[1] for p in parts])
                    x0_r = torch.cat([x0[p[0]] for p in parts])
                    m_l = torch.cat([mask_cache[p[2]].expand(len(p[0]), n) for p in parts])
                    m_o = torch.cat([p[3].expand(len(p[0]), n) for p in parts])
                    m_nx = torch.cat([mask_cache.get(p[4], torch.ones(n, dtype=torch.bool, device=device))
                                      .expand(len(p[0]), n) for p in parts])
                    c_l = torch.cat([torch.full((len(p[0]),), float(budget_code(p[2], n, k_min, cond_mode)),
                                                device=device) for p in parts])
                    pred_r = model(z_all, m_l, c_l)
                    calls["grad_forward_calls"] += 1
                    calls["grad_forward_rows"] += len(z_all)
                    loss_r = objective(pred_r, x0_r, m_o, m_nx)
                    loss = loss + r_weight * loss_r
                    roll_losses.append(float(loss_r.detach()))
            if unroll_on:
                loss_tf = loss
                sel = torch.rand(len(idx), generator=gen_u) < float(uc["prob"])
                rows = torch.nonzero(sel).flatten().to(device)
                calls["unroll_rows_selected"] += int(rows.numel())
                t_sum, f_sum, m_sum, t_rows, m_rows = None, 0.0, 0.0, 0, 0
                for jj in torch.unique(j[rows]).tolist():
                    rr = rows[j[rows] == jj]
                    pks = u_paths[budgets[jj]]
                    if pks is None:
                        calls["unroll_rows_skipped_no_path"] += int(rr.numel())
                        continue
                    m_obs = mask_cache[pks[0]]
                    xr = x0[rr]
                    y = torch.where(m_obs, xr, torch.zeros((), device=device))
                    path = [(kk, mask_cache[kk]) for kk in pks]
                    states = unroll_reverse(predict_train, y, m_obs, path, uc["reverse_method"],
                                            uc["detach_between_steps"])
                    e, v = step_losses(states, [mm for _, mm in path[1:]], xr, m_obs)
                    lg, parts = trajectory_loss(e, v, uc["supervision"], uc["final_weight"])
                    L = len(states)
                    calls["unroll_trajectories"] += 1
                    calls["unroll_step_calls"] += L
                    calls["unroll_step_rows"] += L * int(rr.numel())
                    calls["grad_forward_calls"] += L
                    calls["grad_forward_rows"] += L * int(rr.numel())
                    if parts["rows"] == 0:
                        continue
                    t_sum = lg * parts["rows"] if t_sum is None else t_sum + lg * parts["rows"]
                    t_rows += parts["rows"]
                    f_sum += parts["final"] * parts["rows"]
                    if parts["mid"] is not None:
                        m_sum += parts["mid"] * parts["rows"]
                        m_rows += parts["rows"]
                if t_sum is not None:
                    loss_traj = t_sum / t_rows
                    loss = loss_tf + float(uc["weight"]) * loss_traj
                    u_parts["traj"].append(float(loss_traj.detach()))
                    u_parts["final"].append(f_sum / t_rows)
                    if m_rows:
                        u_parts["mid"].append(m_sum / m_rows)
                u_parts["tf"].append(float(loss_tf.detach()))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch} batch {b}: {loss.item()}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if enc is not None and enc.learnable:
                gr = enc.schedule.rho.grad
                rho_grads.append(float("nan") if gr is None else float(gr))
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            opt.step()
            calls["optimizer_updates"] += 1
            losses.append(float(loss.detach()))
            b_bar.set_postfix(loss=f"{losses[-1]:.4f}", refresh=False)
        b_bar.close()
        t_train = time.perf_counter() - t0
        val, val_skipped = validate(model, xva, fwd, val_budgets, cond_mode, val_eps=veps)
        score = float(np.mean(list(val.values())))
        rec = dict(epoch=epoch, batches=n_batches, train_loss=float(np.mean(losses)),
                   rollout_loss=float(np.mean(roll_losses)) if roll_losses else None, rollout_active=rollout_on,
                   val_missing_rmse_norm=score, val_per_budget=val, val_budgets_skipped_full_rate=val_skipped,
                   epoch_seconds=time.perf_counter() - t0, batch_order_sha256=order_h.hexdigest())
        if state_mode == "unrolled":
            mean = lambda v: float(np.mean(v)) if v else None  # noqa: E731
            rec.update(unroll_active=unroll_on, train_seconds_excl_val=t_train, tf_loss=mean(u_parts["tf"]),
                       traj_loss=mean(u_parts["traj"]), traj_final_e_L=mean(u_parts["final"]),
                       traj_mid_mean_e=mean(u_parts["mid"]), traj_batches=len(u_parts["traj"]))
        rec["lr_by_group"] = [float(g["lr"]) for g in opt.param_groups]
        if enc is not None:
            gtab = g_table(enc, fwd.schedule.budgets, n, k_min)
            etab = g_table(enc, fwd.schedule.budgets, n, k_min, effective=True)
            fill = {}
            for kk in fwd.schedule.budgets:
                miss = ~mask_cache[int(kk)]
                if not bool(miss.any()) or enc.mode == "positive_zero":
                    continue
                mag = (veps[:, miss] if veps is not None else torch.ones(1, device=device)) * etab[int(kk)]
                fill[int(kk)] = dict(mean=float(mag.mean()), std=float(mag.std()) if mag.numel() > 1 else 0.0,
                                     min=float(mag.min()), max=float(mag.max()))
            rg = np.asarray(rho_grads, dtype=np.float64)
            rec["spd"] = dict(
                schedule=schedule_state(enc), g_by_K={str(k): v for k, v in gtab.items()},
                amplitude=enc.amplitude, effective_amplitude_by_K={str(k): v for k, v in etab.items()},
                fill_abs_val_bank_by_K={str(k): v for k, v in fill.items()},
                rho_grad=(dict(n=int(rg.size), nonfinite=int((~np.isfinite(rg)).sum()),
                               nonzero_frac=float(np.mean(rg[np.isfinite(rg)] != 0)) if np.isfinite(rg).any() else None,
                               mean=float(np.nanmean(rg)), mean_abs=float(np.nanmean(np.abs(rg))),
                               rms=float(np.sqrt(np.nanmean(rg ** 2))), max_abs=float(np.nanmax(np.abs(rg))),
                               last=float(rg[-1])) if rg.size else None),
                train_noise_sha256=None if noise_h is None else noise_h.hexdigest())
        if "refresh2" in extra_val:
            v2, v2_skipped = validate_refresh2(model, xva, fwd, val_budgets, allowed, cond_mode, val_eps=veps)
            rec.update(val_refresh2_missing_rmse_norm=float(np.mean(list(v2.values()))), val_refresh2_per_budget=v2,
                       val_refresh2_budgets_skipped=v2_skipped)
        history.append(rec)
        state = dict(model_state=model.state_dict(), epoch=epoch, val_score=score,
                     selection_criterion="direct_missing_rmse", **ckpt_extra)
        if enc is not None and enc.learnable:
            state["spd_schedule"] = schedule_state(enc)   # alpha/rho of THIS checkpoint (checked at load)
        torch.save(state, ckpt_dir / "last.pt")
        if score < best:
            best, best_epoch = score, epoch
            torch.save(state, ckpt_dir / "best.pt")
        if epoch in save_eps:
            ex_path, bt_path = ckpt_dir / f"epoch_{epoch:03d}.pt", ckpt_dir / f"best_through_{epoch:03d}.pt"
            torch.save(state, ex_path)
            shutil.copyfile(ckpt_dir / "best.pt", bt_path)
            bt_sha = _file_sha256(bt_path)
            if bt_sha != _file_sha256(ckpt_dir / "best.pt"):
                raise RuntimeError(f"best_through copy differs from best.pt at epoch {epoch}")
            bh = history[best_epoch - 1]
            milestones.append(dict(
                epoch=epoch, exact_checkpoint=str(ex_path), exact_sha256=_file_sha256(ex_path), exact_val_score=score,
                exact_val_per_budget=dict(val), exact_alpha=(schedule_state(enc) or {}).get("alpha"),
                best_through_checkpoint=str(bt_path), best_through_sha256=bt_sha, best_through_epoch=best_epoch,
                best_through_val_score=best, best_through_val_per_budget=dict(bh["val_per_budget"]),
                best_through_alpha=((bh.get("spd") or {}).get("schedule") or {}).get("alpha")))
            save_json(dict(milestones=milestones, save_epochs=save_eps, excluded_beyond_epoch_cap=save_excluded,
                           epochs=epochs), ckpt_dir / "milestones.json")
            save_csv([{k: v for k, v in m.items() if not k.endswith("per_budget")} for m in milestones],
                     ckpt_dir / "milestones.csv")
        if "refresh2" in extra_val and rec["val_refresh2_missing_rmse_norm"] < best_r2:
            best_r2, best_r2_epoch = rec["val_refresh2_missing_rmse_norm"], epoch
            torch.save(dict(state, val_score=best_r2, selection_criterion="val_refresh2_missing_rmse"),
                       ckpt_dir / "best_refresh2.pt")
        logger.info(f"epoch {epoch}/{epochs} loss={rec['train_loss']:.5f}"
                    + (f" rollout_loss={rec['rollout_loss']:.5f}" if rec["rollout_loss"] is not None else "")
                    + (f" tf={rec['tf_loss']:.5f} traj={rec['traj_loss']:.5f} e_L={rec['traj_final_e_L']:.5f}"
                       + (f" mid={rec['traj_mid_mean_e']:.5f}" if rec["traj_mid_mean_e"] is not None else "")
                       if state_mode == "unrolled" and rec["traj_loss"] is not None else "")
                    + f" val_missing_rmse_norm={score:.5f}"
                    + (f" val_refresh2={rec['val_refresh2_missing_rmse_norm']:.5f}" if "refresh2" in extra_val else "")
                    + (f" alpha={rec['spd']['schedule']['alpha']:.5f} rho_grad_nonzero="
                       f"{rec['spd']['rho_grad']['nonzero_frac']}" if enc is not None and enc.learnable else "")
                    + f" ({rec['epoch_seconds']:.1f}s)"
                    + (" *" if best_epoch == epoch else ""))
        ep_bar.set_postfix(loss=f"{rec['train_loss']:.4f}", val=f"{score:.4f}", best=best_epoch)
        save_json(dict(status="running" if epoch < epochs else "complete", epochs_done=epoch, epochs=epochs,
                       best_epoch=best_epoch, best_val_score=best,
                       history=[dict(epoch=h["epoch"], train_loss=h["train_loss"], val=h["val_missing_rmse_norm"],
                                     batches=h["batches"], batch_order_sha256=h["batch_order_sha256"],
                                     alpha=((h.get("spd") or {}).get("schedule") or {}).get("alpha"))
                                for h in history]),
                  Path(run_dir) / "train_progress.json")
    return dict(history=history, best_epoch=best_epoch, best_val_score=best, train_budgets=budgets,
                val_budgets=val_budgets, val_criterion="direct_missing_rmse (normalized, hard DC)",
                loss=loss_name, state_mode=state_mode, n_params=count_parameters(model), train_device=str(device),
                cost=calls, train_seconds=time.perf_counter() - t_start,
                best_checkpoint=str(ckpt_dir / "best.pt"), last_checkpoint=str(ckpt_dir / "last.pt"),
                init_param_sha256=init_hash, init_decoder_sha256=init_decoder_hash, unroll=uc,
                optimizer_param_groups=opt_groups, schedule_lr=cfg_train.get("schedule_lr"),
                milestones=milestones, save_epochs=save_eps, save_epochs_excluded=save_excluded,
                unroll_paths=({str(k): v for k, v in u_paths.items()} if uc else None),
                extra_val_criteria=extra_val,
                best_refresh2=(dict(epoch=best_r2_epoch, val_score=best_r2, criterion="val_refresh2_missing_rmse",
                                    checkpoint=str(ckpt_dir / "best_refresh2.pt")) if "refresh2" in extra_val else None),
                spd=(None if spd_info is None else dict(
                    spd_info,
                    alpha_by_epoch=[(h["spd"]["schedule"] or {}).get("alpha") for h in history],
                    alpha_best_epoch=((history[best_epoch - 1]["spd"]["schedule"] or {}).get("alpha")
                                      if best_epoch >= 1 else None),
                    alpha_last=(history[-1]["spd"]["schedule"] or {}).get("alpha") if history else None,
                    train_noise_sha256_by_epoch=[h["spd"]["train_noise_sha256"] for h in history])),
                peak_memory_bytes=(int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None),
                peak_memory_note=("torch.cuda.max_memory_allocated on the training device (ROCm/HIP)"
                                  if device.type == "cuda" else "not measured on CPU"))
