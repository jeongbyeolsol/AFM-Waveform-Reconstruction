"""Spatial Stage 1 training / evaluation (instruction §5, §6.1).

Shared training plan (identical for every arm): the draws of progressive.train.train_model with a
dedicated CPU torch.Generator(plan_seed), in the same order:
    per epoch: perm = randperm(M); n_batches = M // bs (>= 1; the last partial batch is dropped,
               as in train_model); per batch b: rows = perm[b*bs:(b+1)*bs],
               j = randint(len(budgets), (len(rows),))   (per-row training budget index)
The per-epoch sha256 over (rows, j) bytes equals train_model's `batch_order_sha256`, so a
center-only arm trained here reproduces train_model(seed = plan_seed) update by update (regression
test). The model RNG (initialization) is separate (seed_everything(model_seed) in build_arm_model).

Step (normalized units, all tensors float32):
    x0 = center full-rate [B, N] (loss only); m = mask(K_j) [B, N]; x_t = where(m, x0, 0)
    ctx = sparse_context(stored context values at U, U, m)  -> [B, 8, N] observed-only
    pred = model(x_t, m, c(K_j), ctx)
    loss = full_mse(pred, x0)                         (= progressive objective; train.loss_after_dc=false)
           or full_mse(where(m, x0, pred), x0)        (train.loss_after_dc=true, optional)
    AdamW(lr, wd) single group, clip_grad_norm_(grad_clip), one optimizer update per batch.

Evaluation (V, float64): x_hat = mu + sigma * model output; hard DC x_hat[Omega_K] = X[Omega_K]
(exact copy of the measured V values); pooled missing RMSE etc. via probes.center_metrics.
"""
from __future__ import annotations

import hashlib
import resource
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src.progressive.forward import ForwardProcess, budget_code
from src.progressive.objectives import get_objective

from .probes import center_metrics
from .stage1_data import sparse_context
from .stage1_model import SpatialP, state_sha256, weight_stats


# ---------------------------------------------------------------------------
# shared plan
# ---------------------------------------------------------------------------
@dataclass
class TrainingPlan:
    epochs: list            # epochs[e] = list of (rows int64 [b], j int64 [b])
    epoch_sha256: list
    sha256: str
    n_rows: int
    batch_size: int
    budgets: list
    seed: int
    max_batches: int | None = None

    @property
    def n_updates(self) -> int:
        return int(sum(len(e) for e in self.epochs))

    def meta(self) -> dict:
        return dict(sha256=self.sha256, n_rows=self.n_rows, batch_size=self.batch_size, budgets=self.budgets,
                    seed=self.seed, epochs=len(self.epochs), n_updates=self.n_updates,
                    updates_per_epoch=len(self.epochs[0]) if self.epochs else 0,
                    rule="train_model draw order: per epoch randperm(M), per batch randint(len(budgets)); "
                         "last partial batch dropped; dedicated CPU generator")


def plan_digest(n_rows: int, batch_size: int, budgets, seed: int, max_batches, epoch_shas) -> str:
    tot = hashlib.sha256(f"{int(n_rows)}|{int(batch_size)}|{[int(k) for k in budgets]}|{int(seed)}|{max_batches}".encode())
    for s in epoch_shas:
        tot.update(s.encode())
    return tot.hexdigest()


def make_plan(n_rows: int, batch_size: int, epochs: int, budgets: list, seed: int,
              max_batches: int | None = None) -> TrainingPlan:
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    bs = int(batch_size)
    out, shas = [], []
    for _ in range(int(epochs)):
        perm = torch.randperm(int(n_rows), generator=gen)
        nb = n_rows // bs if n_rows >= bs else 1
        if max_batches:
            nb = min(nb, int(max_batches))
        h = hashlib.sha256()
        ep = []
        for b in range(nb):
            rows = perm[b * bs:(b + 1) * bs]
            j = torch.randint(len(budgets), (len(rows),), generator=gen)
            h.update(rows.numpy().tobytes())
            h.update(j.numpy().tobytes())
            ep.append((rows.numpy().copy(), j.numpy().copy()))
        out.append(ep)
        shas.append(h.hexdigest())
    return TrainingPlan(out, shas, plan_digest(n_rows, bs, budgets, seed, max_batches, shas), int(n_rows), bs,
                        [int(k) for k in budgets], int(seed), max_batches)


# ---------------------------------------------------------------------------
# inference
# ---------------------------------------------------------------------------
class ArmInputs:
    """Normalized tensors of one split for one arm (CPU or device). x: [M, N] float32;
    ctx: [M, 8, |U|] float32 or None (center-only arms)."""

    def __init__(self, x_n: np.ndarray, ctx_n: np.ndarray | None, u_idx: np.ndarray, device: torch.device):
        self.x = torch.as_tensor(np.ascontiguousarray(x_n, dtype=np.float32), device=device)
        self.ctx = None if ctx_n is None else torch.as_tensor(np.ascontiguousarray(ctx_n, dtype=np.float32),
                                                              device=device)
        self.u = torch.as_tensor(u_idx, dtype=torch.long, device=device)
        self.n = int(self.x.shape[1])
        self.device = device

    def batch(self, rows: torch.Tensor, m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """(x_t, ctx) model inputs: observed-only center and contexts for rows with masks m [B, N]."""
        x0 = self.x[rows]
        x_t = torch.where(m, x0, torch.zeros((), dtype=x0.dtype, device=x0.device))
        ctx = None if self.ctx is None else sparse_context(self.ctx[rows], self.u, m, self.n)
        return x_t, ctx


@torch.no_grad()
def predict_norm(model: SpatialP, inp: ArmInputs, mask: np.ndarray, k: int, fwd: ForwardProcess, cond: str,
                 batch: int = 1024) -> np.ndarray:
    """Raw model output (normalized, no DC) float64 [M, N] for one shared mask."""
    model.eval()
    dev = inp.device
    m1 = torch.as_tensor(mask, device=dev)
    cval = float(budget_code(int(k), fwd.n, fwd.schedule.k_min, cond))
    out = np.empty((inp.x.shape[0], inp.n), np.float64)
    for i in range(0, inp.x.shape[0], batch):
        rows = torch.arange(i, min(i + batch, inp.x.shape[0]), device=dev)
        m = m1.expand(len(rows), inp.n)
        x_t, ctx = inp.batch(rows, m)
        c = torch.full((len(rows),), cval, device=dev)
        out[i:i + len(rows)] = model(x_t, m, c, ctx).double().cpu().numpy()
    return out


def dc_v(pred_norm: np.ndarray, x_v: np.ndarray, mask: np.ndarray, mean: float, std: float) -> np.ndarray:
    """De-normalize to V and copy the measured observed values exactly (hard DC in V)."""
    xh = mean + std * np.asarray(pred_norm, np.float64)
    xh[:, mask] = x_v[:, mask]
    return xh


@torch.no_grad()
def val_logging(model, inp: ArmInputs, budgets, masks: dict, fwd, cond, batch=1024) -> dict:
    """Per-epoch logging curve: normalized direct + DC missing RMSE per budget (never used for selection)."""
    out = {}
    x = inp.x.double().cpu().numpy()
    for k in budgets:
        m = masks[k]
        p = predict_norm(model, inp, m, k, fwd, cond, batch)
        p[:, m] = x[:, m]
        out[int(k)] = float(np.sqrt(np.mean((p[:, ~m] - x[:, ~m]) ** 2)))
    return out


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------
def train_arm(model: SpatialP, arm: str, train_inp: ArmInputs, val_inp: ArmInputs, plan: TrainingPlan,
              fwd: ForwardProcess, cfg_train: dict, cond: str, eval_budgets, masks: dict, ckpt_dir: Path,
              on_milestone, logger) -> dict:
    """Trains one arm on the shared plan. on_milestone(model, epoch) is called after every milestone
    epoch (evaluation / weight logging by the caller). Returns history and consumption records."""
    dev = train_inp.device
    n, k_min = fwd.n, fwd.schedule.k_min
    budgets = plan.budgets
    objective = get_objective(cfg_train.get("loss", "full_mse"))
    loss_after_dc = bool(cfg_train.get("loss_after_dc", False))
    masks_t = torch.as_tensor(np.stack([fwd.mask(k) for k in budgets]), device=dev)
    codes = torch.as_tensor(budget_code(np.array(budgets), n, k_min, cond), dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg_train["lr"]),
                            weight_decay=float(cfg_train.get("weight_decay", 0.0)))
    clip = cfg_train.get("grad_clip", 1.0)
    milestones = sorted(int(e) for e in cfg_train["save_epochs"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    history, ckpts, alpha_rows = [], {}, []
    consumed_shas = []
    updates = 0
    t_start = time.perf_counter()
    for e, batches in enumerate(plan.epochs, start=1):
        model.train()
        t0 = time.perf_counter()
        h = hashlib.sha256()
        losses, agrads = [], []
        for rows_np, j_np in batches:
            h.update(rows_np.tobytes())
            h.update(j_np.tobytes())
            rows = torch.as_tensor(rows_np, device=dev)
            j = torch.as_tensor(j_np, device=dev)
            m_t, c = masks_t[j], codes[j]
            x0 = train_inp.x[rows]
            x_t, ctx = train_inp.batch(rows, m_t)
            pred = model(x_t, m_t, c, ctx)
            if loss_after_dc:
                pred = torch.where(m_t, x0, pred)
            loss = objective(pred, x0, m_t, None)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{arm}: non-finite loss at epoch {e}: {float(loss)}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if model.alpha is not None:
                g = model.alpha.grad
                agrads.append(np.full(model.n_slots, np.nan) if g is None else g.detach().double().cpu().numpy())
            if clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(clip))
            opt.step()
            updates += 1
            losses.append(float(loss.detach()))
        ep_sha = h.hexdigest()
        consumed_shas.append(ep_sha)
        t_train = time.perf_counter() - t0
        val = val_logging(model, val_inp, eval_budgets, masks, fwd, cond)
        rec = dict(arm=arm, epoch=e, batches=len(batches), updates_total=updates, train_loss_norm=float(np.mean(losses)),
                   val_logging_missing_rmse_norm=float(np.mean(list(val.values()))),
                   **{f"val_K{k}_norm": v for k, v in val.items()},
                   train_seconds=t_train, epoch_seconds=time.perf_counter() - t0,
                   batch_order_sha256=ep_sha, plan_epoch_sha256_match=ep_sha == plan.epoch_sha256[e - 1])
        if model.alpha is not None:
            ag = np.asarray(agrads)
            fin = np.isfinite(ag).all(1)
            rec.update(alpha_grad_mean_abs=float(np.abs(ag[fin]).mean()) if fin.any() else None,
                       alpha_grad_nonzero_frac=float((np.abs(ag[fin]) > 0).any(1).mean()) if fin.any() else None,
                       alpha_grad_missing=int((~fin).sum()))
            ws = weight_stats(model)
            alpha_rows.append(dict(arm=arm, epoch=e, **{f"logit_{i}": v for i, v in enumerate(ws["logits"])},
                                   **{f"w_{i}": v for i, v in enumerate(ws["weights"])}, entropy=ws["entropy"],
                                   n_eff=ws["n_eff"]))
        history.append(rec)
        logger.info(f"{arm}: epoch {e}/{len(plan.epochs)} loss={rec['train_loss_norm']:.5f} "
                    f"val_log={rec['val_logging_missing_rmse_norm']:.5f} ({rec['epoch_seconds']:.1f}s)")
        if e in milestones:
            path = ckpt_dir / f"epoch_{e:03d}.pt"
            sd = model.state_dict()
            torch.save(dict(model_state=sd, epoch=e, arm=arm), path)
            ckpts[e] = dict(path=str(path), sha256=_file_sha256(path), weights_sha256=state_sha256(sd))
            on_milestone(model, e)
    return dict(history=history, checkpoints=ckpts, alpha_by_epoch=alpha_rows, updates=updates,
                consumed_plan_sha256=plan_digest(plan.n_rows, plan.batch_size, plan.budgets, plan.seed, plan.max_batches,
                                                 consumed_shas),
                plan_consumed_ok=bool(all(r["plan_epoch_sha256_match"] for r in history)) and updates == plan.n_updates,
                train_seconds=time.perf_counter() - t_start,
                peak_gpu_memory_bytes=int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else None,
                peak_rss_mb=rss_mb(), loss_after_dc=loss_after_dc)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------
def evaluate(model, inp: ArmInputs, x_v: np.ndarray, n_groups: int, segments, budgets, masks: dict, fwd, cond,
             mean: float, std: float, batch: int = 1024) -> tuple[list, dict, dict]:
    """Metrics rows (all / per segment) per K, per-wave squared missing error [M] per K, x_hat per K."""
    rows, sq, xhs = [], {}, {}
    seg_of = np.repeat(np.arange(len(segments)), n_groups)
    for k in budgets:
        m = masks[k]
        xh = dc_v(predict_norm(model, inp, m, k, fwd, cond, batch), x_v, m, mean, std)
        obs_exact = bool(np.array_equal(xh[:, m], x_v[:, m]))
        for name, sel in [("all", slice(None))] + [(f"segment={s}", seg_of == si) for si, s in enumerate(segments)]:
            met = center_metrics(xh[sel], x_v[sel], m)
            met.pop("_sq")
            rows.append(dict(K=int(k), stratum=name, n_groups=int(n_groups), observed_exact=obs_exact, **met))
        sq[int(k)] = np.sum((xh[:, ~m] - x_v[:, ~m]) ** 2, axis=1)
        xhs[int(k)] = xh
    return rows, sq, xhs


@torch.no_grad()
def timed_inference(model, inp: ArmInputs, mask, k, fwd, cond, batch: int = 1024) -> dict:
    """Warm-up (one batch) then one timed pass over all rows at budget k (same protocol for every arm)."""
    dev = inp.device
    sub = ArmInputs.__new__(ArmInputs)
    sub.x, sub.ctx, sub.u, sub.n, sub.device = inp.x[:batch], None if inp.ctx is None else inp.ctx[:batch], inp.u, inp.n, dev
    predict_norm(model, sub, mask, k, fwd, cond, batch)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    predict_norm(model, inp, mask, k, fwd, cond, batch)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    dt = time.perf_counter() - t0
    return dict(K=int(k), rows=int(inp.x.shape[0]), seconds=dt, waves_per_second=inp.x.shape[0] / dt if dt > 0 else None,
                nfe=1, batch=int(batch), device=str(dev),
                protocol="1 warm-up batch, then one timed pass (includes host<->device copies and DC-free model calls)")


@torch.no_grad()
def sparse_only_check(model, inp: ArmInputs, x_v: np.ndarray, mask: np.ndarray, k: int, fwd, cond, rows: int = 8,
                      seed: int = 0) -> dict:
    """Perturb every UNOBSERVED center / context value (including NaN) of a few rows: the model inputs and
    the prediction must be unchanged; the full-rate target (metrics) does change."""
    r = min(rows, inp.x.shape[0])
    sub = ArmInputs.__new__(ArmInputs)
    sub.x, sub.ctx, sub.u, sub.n, sub.device = (inp.x[:r].clone(), None if inp.ctx is None else inp.ctx[:r].clone(),
                                                inp.u, inp.n, inp.device)
    base = predict_norm(model, sub, mask, k, fwd, cond)
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    miss = torch.as_tensor(~mask, device=inp.device)
    noise = (torch.randn(sub.x.shape, generator=g) * 5.0).to(inp.device)
    sub.x = torch.where(miss, sub.x + noise, sub.x)
    sub.x[:, torch.nonzero(miss).flatten()[:1]] = float("nan")
    if sub.ctx is not None:
        u_np = sub.u.cpu().numpy()
        miss_u = torch.as_tensor(~mask[u_np], device=inp.device)
        cn = (torch.randn(sub.ctx.shape, generator=g) * 5.0).to(inp.device)
        sub.ctx = torch.where(miss_u, sub.ctx + cn, sub.ctx)
        if bool(miss_u.any()):
            sub.ctx[:, :, torch.nonzero(miss_u).flatten()[:1]] = float("nan")
    pert = predict_norm(model, sub, mask, k, fwd, cond)
    return dict(K=int(k), rows=int(r), prediction_unchanged=bool(np.array_equal(base, pert)),
                prediction_finite=bool(np.isfinite(pert).all()),
                note="unobserved center values and unobserved context values (at U \\ Omega_K) replaced by "
                     "noise and one NaN column; observed values untouched")
