"""Stage 1 epoch-extension figures (static PNG; palette of src.progressive.plots; mode tag on every figure).
Colour follows the arm (fixed order, never cycled): SP-B0 ink; concat S1 / S4 / S16 = slots 0 / 1 / 2;
any further arm uses the next slot. LIN / PCHIP: grey reference lines (labelled)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.progressive.plots import INK, INK2, SLOTS, _save  # noqa: E402

from .plots import _k_axis, _tag  # noqa: E402


def _f(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return np.nan
    return x if np.isfinite(x) else np.nan


def colours(arms: list[str]) -> dict:
    out, i = {}, 0
    for a in arms:
        if a == "SP-B0":
            out[a] = INK
        else:
            out[a] = SLOTS[i % len(SLOTS)]
            i += 1
    return out


def learning_curves(hist: list, arms: list[str], milestones, path: Path, tag: str):
    col = colours(arms)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.3), layout="constrained")
    for a in arms:
        rows = sorted([h for h in hist if h["arm"] == a], key=lambda h: int(h["epoch"]))
        if not rows:
            continue
        ep = [int(h["epoch"]) for h in rows]
        axs[0].plot(ep, [_f(h["train_loss_norm"]) for h in rows], color=col[a], lw=1.0, label=a)
        axs[1].plot(ep, [_f(h["val_logging_missing_rmse_norm"]) for h in rows], color=col[a], lw=1.0, label=a)
    for ax in axs:
        for e in milestones:
            ax.axvline(int(e), color="#e7e7e7", lw=0.8, zorder=0)
        ax.set_yscale("log")
        ax.set_xlabel("epoch")
    axs[0].set(title="Training loss (full MSE, normalized; per-epoch mean)", ylabel="loss")
    axs[1].set(title="Validation logging curve (direct + DC missing RMSE, normalized; mean over eval K)",
               ylabel="missing RMSE (norm.)")
    axs[1].legend(fontsize=7, frameon=False)
    _tag(fig, tag)
    _save(fig, path)


def milestone_primary(rank_rows: list, arms: list[str], path: Path, tag: str):
    col = colours(arms)
    fig, ax = plt.subplots(figsize=(8.5, 4.6), layout="constrained")
    for a in arms:
        rows = sorted([r for r in rank_rows if r["arm"] == a and r["primary_rmse_mV"] is not None],
                      key=lambda r: int(r["epoch"]))
        if rows:
            ax.plot([int(r["epoch"]) for r in rows], [r["primary_rmse_mV"] for r in rows], color=col[a], marker="o",
                    ms=4, lw=1.4, label=a)
    for b, ls in (("LIN", ":"), ("PCHIP", "--")):
        v = next((r["primary_rmse_mV"] for r in rank_rows if r["arm"] == b and r["primary_rmse_mV"] is not None), None)
        if v is not None:
            ax.axhline(v, color=INK2, ls=ls, lw=0.9, label=f"{b} (no training)")
    ms_ep = sorted({int(r["epoch"]) for r in rank_rows if r["arm"] in arms})
    if ms_ep:
        ax.set_xticks(ms_ep)
    ax.set(xlabel="epoch (milestones)", ylabel="val pooled missing RMSE, mean of K16/K32 (mV)",
           title="Primary metric at every milestone (primary epoch fixed in advance)")
    ax.legend(fontsize=7, frameon=False)
    _tag(fig, tag)
    _save(fig, path)


def rmse_by_k(rank_rows: list, arms: list[str], budgets, epochs, path: Path, tag: str):
    col = colours(arms)
    eps = [int(e) for e in epochs]
    fig, axs = plt.subplots(1, len(eps), figsize=(5.2 * len(eps), 4.2), layout="constrained", squeeze=False)
    for ax, e in zip(axs[0], eps):
        for a in arms + ["LIN", "PCHIP"]:
            r = next((x for x in rank_rows if x["arm"] == a and (x["epoch"] == e or a in ("LIN", "PCHIP"))), None)
            if r is None:
                continue
            ys = [_f(r.get(f"K{k}_rmse_mV")) for k in budgets]
            if a in ("LIN", "PCHIP"):
                ax.plot(budgets, ys, color=INK2, ls=":" if a == "LIN" else "--", lw=0.9, label=a)
            else:
                ax.plot(budgets, ys, color=col[a], marker="o", ms=4, lw=1.2, label=a)
        _k_axis(ax, budgets)
        ax.set(xlabel="K", ylabel="val pooled missing RMSE (mV)", yscale="log", title=f"Epoch {e}")
    axs[0][0].legend(fontsize=7, frameon=False)
    _tag(fig, tag)
    _save(fig, path)


def paired_over_epochs(paired: list, path: Path, tag: str):
    """Two panels with independent y-scales: (a) pairs whose reference is SP-B0, (b) all other pairs.
    The horizontal dodge is a fraction of the smallest milestone spacing, so points never leave their milestone."""
    rows = [p for p in paired if p["K"] == "primary"]
    pairs = list(dict.fromkeys((p["arm"], p["reference"]) for p in rows))
    eps_all = sorted({int(p["epoch"]) for p in rows})
    step = float(np.min(np.diff(eps_all))) if len(eps_all) > 1 else 1.0
    groups = [("reference = SP-B0", [q for q in pairs if q[1] == "SP-B0"]),
              ("between concat arms", [q for q in pairs if q[1] != "SP-B0"])]
    groups = [g for g in groups if g[1]]
    fig, axs = plt.subplots(1, len(groups), figsize=(6.2 * len(groups), 4.6), layout="constrained", squeeze=False)
    for ax, (title, gp) in zip(axs[0], groups):
        for (a, r) in gp:
            i = pairs.index((a, r))
            j = gp.index((a, r))
            pr = sorted([p for p in rows if p["arm"] == a and p["reference"] == r], key=lambda p: int(p["epoch"]))
            ep = np.array([int(p["epoch"]) for p in pr], float) + (j - (len(gp) - 1) / 2) * 0.08 * step
            d = np.array([_f(p["delta_rmse_mV"]) for p in pr])
            lo = np.array([_f(p["ci95_lo_mV"]) for p in pr])
            hi = np.array([_f(p["ci95_hi_mV"]) for p in pr])
            c = SLOTS[i % len(SLOTS)]
            ax.plot(ep, d, color=c, marker="o", ms=4, lw=1.1, label=f"{a} − {r}")
            ok = np.isfinite(lo) & np.isfinite(hi)
            ax.vlines(ep[ok], lo[ok], hi[ok], color=c, lw=1.0, alpha=0.8)
        ax.axhline(0, color=INK, lw=0.7)
        ax.set_xticks(eps_all)
        ax.set(xlabel="epoch (milestones)", ylabel="Δ primary RMSE (mV), arm − reference", title=title)
        ax.legend(fontsize=7, frameon=False)
    fig.suptitle("Paired differences (negative = arm better); 95% spatial-block bootstrap, exploratory", fontsize=10)
    _tag(fig, tag)
    _save(fig, path)


def train_val_gap(progress: list, arms: list[str], path: Path, tag: str):
    col = colours(arms)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.3), layout="constrained")
    for a in arms:
        rows = sorted([r for r in progress if r["arm"] == a], key=lambda r: int(r["epoch"]))
        if not rows:
            continue
        ep = [int(r["epoch"]) for r in rows]
        axs[0].plot(ep, [_f(r["train_primary_mV"]) for r in rows], color=col[a], ls="--", marker="s", ms=3, lw=1.0)
        axs[0].plot(ep, [_f(r["val_primary_mV"]) for r in rows], color=col[a], ls="-", marker="o", ms=3, lw=1.2,
                    label=a)
        axs[1].plot(ep, [_f(r["gap_val_minus_train_mV"]) for r in rows], color=col[a], marker="o", ms=4, lw=1.2,
                    label=a)
    axs[0].set(xlabel="epoch", ylabel="primary RMSE (mV)", yscale="log",
               title="Train (dashed, diagnostic) vs validation (solid) primary RMSE")
    ms_ep = sorted({int(r["epoch"]) for r in progress})
    for ax in axs:
        if ms_ep:
            ax.set_xticks(ms_ep)
    axs[1].axhline(0, color=INK, lw=0.7)
    axs[1].set(xlabel="epoch (milestones)", ylabel="val − train primary RMSE (mV)", title="Generalization gap")
    axs[0].legend(fontsize=7, frameon=False)
    _tag(fig, tag)
    _save(fig, path)
