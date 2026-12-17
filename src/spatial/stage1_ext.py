"""Spatial Stage 1 epoch extension (instruction.md, Research Log 09-1): resumable training with full
checkpoints, parent-run reproduction checks and milestone / curve summaries.

Training step (normalized units, float32) -- identical operations, in the same order, to
`stage1_train.train_arm` (regression-tested bitwise against it on CPU):
    per epoch e of the shared plan: model.train(); per batch (rows, j):
        m = mask(K_j); x_t = where(m, x0, 0); ctx = sparse_context(...)      (ArmInputs.batch)
        loss = full_mse(model(x_t, m, c(K_j), ctx), x0)                       (raw prediction, no DC)
        zero_grad; backward; clip_grad_norm_(1.0); AdamW step
    then the per-epoch validation logging curve (val_logging, never used for selection).
Additions (stage1_train.train_arm only saved `model_state` at milestones, so its checkpoints cannot
continue AdamW exactly):
  * a FULL checkpoint after every completed epoch (`last.pt`, atomic replace) and at every milestone
    (`epoch_EEE.pt`): model state, AdamW state (step / exp_avg / exp_avg_sq per parameter + param
    groups), completed epoch, global updates, consumed per-epoch plan hashes, plan cursor, history,
    RNG states (torch CPU / CUDA, numpy, python) and the run identity (arm, run, config, data, plan, init);
  * exact resume at the last completed epoch boundary (identity must match, else ResumeRefused);
  * optional stop after an epoch (interruption tests / smoke resume check).
The plan is precomputed and the model has no dropout, so training consumes no RNG; RNG states are
saved and restored for completeness. Bitwise equality of a resumed run is expected on the same
device / PyTorch build; different devices or builds are not guaranteed to be bitwise identical.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from src.progressive.forward import ForwardProcess, budget_code
from src.progressive.objectives import get_objective

from .stage1_model import SpatialP, state_sha256
from .stage1_train import ArmInputs, TrainingPlan, plan_digest, rss_mb, val_logging

CKPT_VERSION = "stage1_ext_full_checkpoint_v1"
TIME_KEYS = ("train_seconds", "epoch_seconds", "checkpoint_seconds")


class ResumeRefused(RuntimeError):
    """A checkpoint does not belong to this run / arm / config / data / plan / init."""


# ---------------------------------------------------------------------------
# checkpoint helpers
# ---------------------------------------------------------------------------
def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_atomic(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def rng_state(device: torch.device) -> dict:
    return dict(torch_cpu=torch.get_rng_state(),
                cuda=(torch.cuda.get_rng_state_all() if device.type == "cuda" else None),
                numpy=np.random.get_state(), python=random.getstate())


def set_rng_state(st: dict, device: torch.device) -> None:
    torch.set_rng_state(st["torch_cpu"])
    if device.type == "cuda" and st.get("cuda") is not None:
        torch.cuda.set_rng_state_all(st["cuda"])
    np.random.set_state(st["numpy"])
    random.setstate(st["python"])


def optimizer_sha256(opt_state: dict) -> str:
    """Hash of an AdamW state_dict: per-parameter step / exp_avg / exp_avg_sq + param-group settings."""
    h = hashlib.sha256()
    for pid in sorted(opt_state["state"]):
        for k in sorted(opt_state["state"][pid]):
            t = opt_state["state"][pid][k]
            h.update(f"{pid}:{k}".encode())
            h.update(torch.as_tensor(t).detach().cpu().contiguous().numpy().tobytes())
    groups = [{k: v for k, v in g.items() if k != "params"} for g in opt_state["param_groups"]]
    h.update(json.dumps(groups, sort_keys=True, default=str).encode())
    return h.hexdigest()


def optimizer_summary(opt_state: dict, n_params: int) -> dict:
    st = opt_state["state"]
    steps = [float(torch.as_tensor(v["step"])) for v in st.values() if "step" in v]
    keys = sorted({k for v in st.values() for k in v})
    return dict(n_param_tensors=int(n_params), n_states=len(st), state_keys=keys,
                step_min=min(steps) if steps else None, step_max=max(steps) if steps else None,
                complete=bool(len(st) == n_params and all({"step", "exp_avg", "exp_avg_sq"} <= set(v) for v in st.values())))


def load_checkpoint(path: Path, identity: dict, device: torch.device) -> dict:
    """Full checkpoint whose identity equals `identity` (else ResumeRefused, listing the differing keys)."""
    # CPU first: RNG states must stay CPU ByteTensors; model / AdamW states are moved by load_state_dict
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("version") != CKPT_VERSION:
        raise ResumeRefused(f"{path}: not a full extension checkpoint (version {ck.get('version')})")
    diff = sorted(k for k in set(identity) | set(ck["identity"]) if identity.get(k) != ck["identity"].get(k))
    if diff:
        raise ResumeRefused(f"{path}: identity differs in {diff}")
    return ck


# ---------------------------------------------------------------------------
# resumable training
# ---------------------------------------------------------------------------
def train_arm_resumable(model: SpatialP, arm: str, train_inp: ArmInputs, val_inp: ArmInputs, plan: TrainingPlan,
                        fwd: ForwardProcess, cfg_train: dict, cond: str, eval_budgets, masks: dict, ckpt_dir: Path,
                        milestones, on_milestone, logger, identity: dict, resume: dict | None = None,
                        stop_after_epoch: int | None = None, save_last: bool = True) -> dict:
    """Trains `arm` on the shared plan from epoch 1 (resume None) or from resume['epoch'] + 1.
    on_milestone(model, epoch) runs after the milestone checkpoint is written. Returns progress records;
    `complete` is False when stopped early (stop_after_epoch)."""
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
    milestones = sorted(int(e) for e in milestones)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    n_param_tensors = len(list(model.parameters()))
    history, ckpts, consumed, updates, t_train, start = [], {}, [], 0, 0.0, 0
    resumed_from = None
    if resume is not None:
        model.load_state_dict(resume["model_state"])
        opt.load_state_dict(resume["optimizer_state"])
        history, ckpts = list(resume["history"]), dict(resume["checkpoints"])
        consumed, updates = list(resume["consumed_epoch_sha256"]), int(resume["updates"])
        t_train, start = float(resume["train_seconds"]), int(resume["epoch"])
        if consumed != plan.epoch_sha256[:start] or resume["plan_cursor"]["next_epoch"] != start + 1:
            raise ResumeRefused(f"{arm}: consumed plan prefix in the checkpoint differs from the plan")
        set_rng_state(resume["rng"], dev)
        resumed_from = start
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    t_wall = time.perf_counter()
    total = len(plan.epochs)
    e = start
    for e in range(start + 1, total + 1):
        batches = plan.epochs[e - 1]
        model.train()
        t0 = time.perf_counter()
        h = hashlib.sha256()
        losses = []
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
            if clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(clip))
            opt.step()
            updates += 1
            losses.append(float(loss.detach()))
        ep_sha = h.hexdigest()
        consumed.append(ep_sha)
        dt_train = time.perf_counter() - t0
        t_train += dt_train
        val = val_logging(model, val_inp, eval_budgets, masks, fwd, cond)
        rec = dict(arm=arm, epoch=e, batches=len(batches), updates_total=updates, train_loss_norm=float(np.mean(losses)),
                   val_logging_missing_rmse_norm=float(np.mean(list(val.values()))),
                   **{f"val_K{k}_norm": v for k, v in val.items()},
                   train_seconds=dt_train, epoch_seconds=time.perf_counter() - t0,
                   batch_order_sha256=ep_sha, plan_epoch_sha256_match=ep_sha == plan.epoch_sha256[e - 1],
                   resumed_at_epoch=resumed_from if e == (resumed_from or -1) + 1 else None)
        history.append(rec)
        tc = time.perf_counter()
        is_ms = e in milestones
        if is_ms or save_last:
            sd, osd = model.state_dict(), opt.state_dict()
            state = dict(version=CKPT_VERSION, identity=dict(identity), arm=arm, epoch=e, updates=updates,
                         model_state=sd, optimizer_state=osd, history=history, checkpoints=ckpts,
                         consumed_epoch_sha256=consumed,
                         plan_cursor=dict(next_epoch=e + 1, epochs_total=total, plan_sha256=plan.sha256),
                         rng=rng_state(dev), train_seconds=t_train, torch=torch.__version__, device=str(dev),
                         saved_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            if is_ms:
                path = ckpt_dir / f"epoch_{e:03d}.pt"
                save_atomic(state, path)
                ckpts[e] = dict(path=str(path), sha256=file_sha256(path), weights_sha256=state_sha256(sd),
                                optimizer_sha256=optimizer_sha256(osd), updates=updates,
                                optimizer=optimizer_summary(osd, n_param_tensors))
                state["checkpoints"] = ckpts
            if save_last:
                save_atomic(state, ckpt_dir / "last.pt")
        rec["checkpoint_seconds"] = time.perf_counter() - tc
        logger.info(f"{arm}: epoch {e}/{total} loss={rec['train_loss_norm']:.5f} "
                    f"val_log={rec['val_logging_missing_rmse_norm']:.5f} ({rec['epoch_seconds']:.1f}s)")
        if is_ms:
            on_milestone(model, e)
        if stop_after_epoch is not None and e >= int(stop_after_epoch) and e < total:
            logger.info(f"{arm}: stopped after epoch {e} (stop_after_epoch); resume continues at epoch {e + 1}")
            break
    complete = e == total and len(history) == total
    return dict(history=history, checkpoints=ckpts, updates=updates, epochs_done=e, complete=complete,
                consumed_plan_sha256=(plan_digest(plan.n_rows, plan.batch_size, plan.budgets, plan.seed,
                                                  plan.max_batches, consumed) if complete else None),
                plan_consumed_ok=bool(all(r["plan_epoch_sha256_match"] for r in history)
                                      and updates == sum(len(b) for b in plan.epochs[:e])),
                train_seconds=t_train, wall_seconds_this_call=time.perf_counter() - t_wall, resumed_from=resumed_from,
                peak_gpu_memory_bytes=int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else None,
                peak_rss_mb=rss_mb(), loss_after_dc=loss_after_dc)


def truncated_plan(plan: TrainingPlan, epochs: int) -> TrainingPlan:
    """The first `epochs` epochs of `plan` (same draws; its digest is the parent-plan digest definition)."""
    shas = plan.epoch_sha256[:epochs]
    return TrainingPlan(plan.epochs[:epochs], shas,
                        plan_digest(plan.n_rows, plan.batch_size, plan.budgets, plan.seed, plan.max_batches, shas),
                        plan.n_rows, plan.batch_size, plan.budgets, plan.seed, plan.max_batches)


# ---------------------------------------------------------------------------
# summaries
# ---------------------------------------------------------------------------
def curve_summary(history: list[dict], windows=(10, 25), keys=("val_logging_missing_rmse_norm", "train_loss_norm")) -> list:
    """Per window w (last w epochs): mean / std / min / max, change over the window (v[-1] - v[-1-w]),
    relative change and the least-squares slope per epoch. Descriptive only (no convergence claim)."""
    out = []
    ep = np.array([int(r["epoch"]) for r in history])
    for key in keys:
        v = np.array([float(r[key]) for r in history])
        for w in windows:
            if v.size < 2:
                continue
            w_eff = int(min(w, v.size))
            seg, eseg = v[-w_eff:], ep[-w_eff:]
            prev = v[-w_eff - 1] if v.size > w_eff else None
            slope = float(np.polyfit(eseg, seg, 1)[0]) if w_eff >= 2 else None
            out.append(dict(metric=key, window=int(w), window_effective=w_eff, last_epoch=int(ep[-1]),
                            last=float(v[-1]), mean=float(seg.mean()), std=float(seg.std()), min=float(seg.min()),
                            max=float(seg.max()),
                            change=None if prev is None else float(v[-1] - prev),
                            rel_change=None if prev is None or prev == 0 else float((v[-1] - prev) / prev),
                            slope_per_epoch=slope, best_epoch_in_window=int(eseg[int(np.argmin(seg))])))
    return out


def primary_of(rows: list[dict], arm: str, split: str, epoch, primary, stratum: str = "all"):
    """Mean of the pooled missing RMSE (V) over the primary budgets for one arm / split / epoch."""
    vals = []
    for k in primary:
        r = [m for m in rows if m["arm"] == arm and m["split"] == split and m["stratum"] == stratum
             and int(m["K"]) == int(k) and (epoch is None or m["epoch"] == epoch)]
        if len(r) != 1 or r[0]["missing_rmse"] is None or not np.isfinite(float(r[0]["missing_rmse"])):
            return None
        vals.append(float(r[0]["missing_rmse"]))
    return float(np.mean(vals))


def compare_metric_rows(ours: list[dict], ref: list[dict], keys=("missing_rmse", "missing_mae", "full_rmse",
                                                                  "mean_wave_missing_rmse")) -> dict:
    """Max absolute / relative difference of matching (split, K, stratum) rows; missing rows are reported."""
    idx = {(r["split"], int(float(r["K"])), r["stratum"]): r for r in ref}
    max_abs, max_rel, n, missing, exact = 0.0, 0.0, 0, [], True
    for r in ours:
        key = (r["split"], int(float(r["K"])), r["stratum"])
        if key not in idx:
            missing.append(key)
            continue
        for k in keys:
            a, b = float(r[k]), float(idx[key][k])
            d = abs(a - b)
            exact &= a == b
            max_abs = max(max_abs, d)
            max_rel = max(max_rel, d / abs(b) if b != 0 else (0.0 if d == 0 else float("inf")))
            n += 1
    return dict(n_values=n, exact=bool(exact and n > 0 and not missing), max_abs_diff=max_abs, max_rel_diff=max_rel,
                missing_rows=[list(m) for m in missing])


def state_max_abs_diff(a: dict, b: dict) -> dict:
    if list(a) != list(b):
        return dict(same_keys=False, max_abs_diff=None)
    d = max(float((a[k].detach().double().cpu() - b[k].detach().double().cpu()).abs().max()) if a[k].numel() else 0.0
            for k in a)
    return dict(same_keys=True, max_abs_diff=d)


def history_core(history: list[dict]) -> list[dict]:
    """History without wall-clock fields (for interrupted-vs-uninterrupted comparisons)."""
    return [{k: v for k, v in r.items() if k not in TIME_KEYS and k != "resumed_at_epoch"} for r in history]
