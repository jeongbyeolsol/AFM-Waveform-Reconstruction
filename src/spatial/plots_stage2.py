"""Stage 2 (multi-scale concatenation) figures: static PNGs in the palette of src.progressive.plots, mode tag on
every figure. Colour follows the entity in a fixed order (never the rank): new arms = slots 0 / 1, SP-B0 = ink,
SP-CONCAT-S4 / -S16 = slots 2 / 3, LIN / PCHIP = grey reference lines. Reused references are dashed."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.progressive.plots import INK, INK2, SLOTS, _save  # noqa: E402

from .plots import _k_axis, _tag  # noqa: E402

FIXED = {"SP-B0": INK, "SP-CONCAT-S4": SLOTS[2], "SP-CONCAT-S16": SLOTS[3], "SP-CONCAT-S1": SLOTS[4]}


def _f(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return np.nan
    return x if np.isfinite(x) else np.nan


def colours(new_ids: list[str], others: list[str] = ()) -> dict:
    out = {a: SLOTS[i] for i, a in enumerate(new_ids)}
    j = 5
    for o in others:
        if o in FIXED:
            out[o] = FIXED[o]
        elif o not in out:
            out[o] = SLOTS[j % len(SLOTS)]
            j += 1
    return out


def geometry(arms: dict, outer: int, path: Path, tag: str):
    """arms[id] = (slot kinds, offsets [16, 2] (dy, dx)); true relative scale (equal aspect), row axis down."""
    ids = list(arms)
    fig, axs = plt.subplots(1, len(ids), figsize=(5.0 * len(ids), 5.2), layout="constrained", squeeze=False)
    kind_col = {}
    for ax, aid in zip(axs[0], ids):
        kinds, off = arms[aid]
        r = outer + 2
        ax.plot([-outer, outer, outer, -outer, -outer], [-outer, -outer, outer, outer, -outer], color=INK2, lw=0.8,
                ls="--", zorder=0, label=f"Chebyshev {outer}")
        ax.scatter([0], [0], marker="s", s=60, color=INK, zorder=3, label="center")
        for j, k in enumerate(kinds):
            if k not in kind_col:                            # first seen: outer ring, inner ring, extension
                kind_col[k] = [SLOTS[3], SLOTS[2], SLOTS[5], SLOTS[6]][len(kind_col) % 4]
            seg = off[8 * j:8 * (j + 1)]
            ax.scatter(seg[:, 1], seg[:, 0], s=46, color=kind_col[k], edgecolor="white", linewidth=1.0, zorder=3,
                       label=f"slots {8 * j}-{8 * j + 7}: {k}")
            for i, (dy, dx) in enumerate(seg):
                ax.annotate(str(8 * j + i), (dx, dy), xytext=(4, 4), textcoords="offset points", fontsize=7, color=INK2)
        ax.set_xlim(-r, r)
        ax.set_ylim(r, -r)                                   # storage row index increases downward
        ax.set_aspect("equal")
        ax.set(xlabel="column offset dx (storage grid)", ylabel="row offset dy (storage grid)", title=aid)
        ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    fig.suptitle("Context geometry (grid offsets, true relative scale; not physical XY)", fontsize=10)
    _tag(fig, tag)
    _save(fig, path)


def milestone_primary(ranking: list, ids: list, refs: list, path: Path, tag: str):
    col = colours(ids, refs)
    fig, ax = plt.subplots(figsize=(8.8, 4.8), layout="constrained")
    for a in ids + refs:
        rows = sorted([r for r in ranking if r["arm"] == a and r["primary_rmse_mV"] is not None],
                      key=lambda r: int(r["milestone"]))
        if not rows:
            continue
        new = a in ids
        ax.plot([int(r["milestone"]) for r in rows], [r["primary_rmse_mV"] for r in rows], color=col[a],
                ls="-" if new else "--", marker="o" if new else None, ms=4, lw=1.6 if new else 1.1,
                label=a + ("" if new else " (reused)"))
    for b, ls in (("LIN", ":"), ("PCHIP", "-.")):
        v = next((r["primary_rmse_mV"] for r in ranking if r["arm"] == b and r["primary_rmse_mV"] is not None), None)
        if v is not None:
            ax.axhline(v, color=INK2, ls=ls, lw=0.9, label=f"{b} (no training)")
    ms = sorted({int(r["milestone"]) for r in ranking})
    ax.set_xticks(ms)
    ax.set(xlabel="epoch (milestones)", ylabel="val pooled missing RMSE, mean of K16/K32 (mV)",
           title="Primary metric at every milestone (primary epoch fixed in advance)")
    ax.legend(fontsize=7, frameon=False)
    _tag(fig, tag)
    _save(fig, path)


def final_ranking(prim_rank: list, path: Path, tag: str):
    rows = sorted([r for r in prim_rank if r["primary_rmse_mV"] is not None], key=lambda r: r["primary_rmse_mV"],
                  reverse=True)
    ids = [r["arm"] for r in prim_rank if r["source"] == "new"]
    col = colours(ids, [r["arm"] for r in prim_rank if r["source"] != "new"])
    fig, ax = plt.subplots(figsize=(8.2, 0.45 * len(rows) + 1.4), layout="constrained")
    for i, r in enumerate(rows):
        c = INK2 if r["arm"] in ("LIN", "PCHIP") else col.get(r["arm"], INK2)
        ax.hlines(i, 0, r["primary_rmse_mV"], color="#e7e7e7", lw=1.0, zorder=0)
        ax.scatter([r["primary_rmse_mV"]], [i], s=60 if r["source"] == "new" else 40, color=c,
                   marker="o" if r["source"] == "new" else "D", zorder=3)
        ax.annotate(f"{r['primary_rmse_mV']:.3f}", (r["primary_rmse_mV"], i), xytext=(6, -3),
                    textcoords="offset points", fontsize=8, color=INK)
    ax.set_yticks(range(len(rows)), [f"{r['arm']}  [{r['source']}]" for r in rows], fontsize=8)
    ax.set_xlim(0, max(r["primary_rmse_mV"] for r in rows) * 1.15 if rows else 1)
    ep = next((r["epoch"] for r in prim_rank if r["source"] == "new"), None)
    ax.set(xlabel="val pooled missing RMSE, mean of K16/K32 (mV); lower is better",
           title=f"Primary ranking at epoch {ep} (circle = new, diamond = reused / baseline)")
    _tag(fig, tag)
    _save(fig, path)


def rmse_by_k(prim_rank: list, names: list, budgets, path: Path, tag: str):
    ids = [r["arm"] for r in prim_rank if r["source"] == "new"]
    col = colours(ids, [n for n in names if n not in ids])
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
    for a in names + ["LIN", "PCHIP"]:
        r = next((x for x in prim_rank if x["arm"] == a), None)
        if r is None:
            continue
        ys = np.array([_f(r.get(f"K{k}_rmse_mV")) for k in budgets])
        if a in ("LIN", "PCHIP"):
            kw = dict(color=INK2, ls=":" if a == "LIN" else "-.", lw=0.9)
        else:
            kw = dict(color=col[a], ls="-" if a in ids else "--", marker="o" if a in ids else None, ms=4, lw=1.3)
        axs[0].plot(budgets, ys, label=a, **kw)
        b0 = next((x for x in prim_rank if x["arm"] == "SP-B0"), None)
        if b0 is not None and a != "SP-B0":
            yb = np.array([_f(b0.get(f"K{k}_rmse_mV")) for k in budgets])
            axs[1].plot(budgets, (ys - yb) / yb * 100, label=a, **kw)
    for ax in axs:
        _k_axis(ax, budgets)
        ax.set_xlabel("K")
    axs[0].set(ylabel="val pooled missing RMSE (mV)", yscale="log", title="Per-budget RMSE at the primary epoch")
    axs[1].axhline(0, color=INK, lw=0.7)
    axs[1].set(ylabel="relative to SP-B0 (%) ; negative = better", title="Relative to SP-B0 (same K)")
    axs[0].legend(fontsize=7, frameon=False)
    _tag(fig, tag)
    _save(fig, path)


def paired_ci(paired: list, budgets, path: Path, tag: str):
    """Forest plots at the primary epoch: one panel per K (primary first), one row per comparison."""
    ks = ["primary"] + [k for k in budgets]
    comps = list(dict.fromkeys((p["arm"], p["reference"]) for p in paired))
    fig, axs = plt.subplots(1, len(ks), figsize=(3.3 * len(ks) + 2.5, 0.42 * max(1, len(comps)) + 1.6),
                            layout="constrained", sharey=True, squeeze=False)
    for ax, k in zip(axs[0], ks):
        for i, (a, r) in enumerate(comps):
            p = next((x for x in paired if x["arm"] == a and x["reference"] == r and str(x["K"]) == str(k)), None)
            if p is None:
                continue
            d, lo, hi = _f(p["delta_rmse_mV"]), _f(p["ci95_lo_mV"]), _f(p["ci95_hi_mV"])
            c = SLOTS[0] if r.startswith("MS-") else INK2
            if np.isfinite(lo) and np.isfinite(hi):
                ax.hlines(i, lo, hi, color=c, lw=1.6)
            ax.scatter([d], [i], color=c, s=28, zorder=3)
        ax.axvline(0, color=INK, lw=0.7)
        ax.set_title(f"K = {k}" if k != "primary" else "primary (K16/K32)", fontsize=9)
        ax.set_xlabel("Δ RMSE (mV), arm − ref")
    axs[0][0].set_yticks(range(len(comps)), [f"{a} − {r}" for a, r in comps], fontsize=7)
    axs[0][0].invert_yaxis()
    fig.suptitle("Paired differences at the primary epoch (negative = arm better); 95% spatial-block bootstrap, "
                 "exploratory", fontsize=10)
    _tag(fig, tag)
    _save(fig, path)


def last_curves(curve_hist: list, ids: list, refs: list, window: int, path: Path, tag: str):
    """Validation primary logging curve (approx. mV) over the last `window` epochs of every series."""
    col = colours(ids, refs)
    fig, ax = plt.subplots(figsize=(8.8, 4.6), layout="constrained")
    for a in ids + refs:
        rows = sorted([r for r in curve_hist if r["arm"] == a], key=lambda r: int(r["epoch"]))
        if not rows:
            continue
        rows = rows[-int(window):]
        new = a in ids
        ax.plot([int(r["epoch"]) for r in rows], [float(r["val_primary_logging_mV_approx"]) for r in rows], color=col[a],
                ls="-" if new else "--", lw=1.3 if new else 1.0, label=a + ("" if new else " (reused)"))
    ax.set(xlabel="epoch", ylabel="val primary logging RMSE (approx. mV = normalized × σ)",
           title=f"Last {window} epochs: logging curve (direct + DC, K16/K32 mean); not the milestone metric")
    ax.legend(fontsize=7, frameon=False)
    _tag(fig, tag)
    _save(fig, path)
