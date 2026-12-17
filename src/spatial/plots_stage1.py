"""Stage 1 figures (static PNG; palette of src.progressive.plots; every figure carries the mode tag).

Encoding (no hue cycling): colour = context family (center-only P: ink, widened P: grey, uniform: slot 2,
weighted mean: slot 0, concat: slot 1, random concat: slot 4); line style / marker = stride
(S1 solid o, S4 dashed s, S16 dotted ^). LIN / PCHIP: grey reference lines.
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.progressive.plots import INK, INK2, SLOTS, _save  # noqa: E402

from .plots import _k_axis, _tag  # noqa: E402
from .stage1_data import OFFSETS8  # noqa: E402

STRIDE_STYLE = {1: ("-", "o"), 4: ("--", "s"), 16: (":", "^")}


def _style_of_stride(st):
    v = _f(st)
    return STRIDE_STYLE.get(int(v), ("-.", "D")) if np.isfinite(v) else ("-", "D")


def _f(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return np.nan
    return x if np.isfinite(x) else np.nan


def arm_style(r: dict) -> tuple[str, str, str]:
    """(colour, linestyle, marker) from the arm metadata (table / summary row)."""
    ctx, src = r.get("context"), r.get("source")
    ls, mk = _style_of_stride(r.get("stride"))
    if ctx == "baseline":
        return INK2, ":", "x"
    if ctx == "none":                                  # SP-B0 vs capacity-matched (widened) center-only P
        if "CAP" not in r["arm"]:
            return INK, "-", "o"
        return (INK2, "--", "P") if "MEAN" in r["arm"] else (INK2, "-.", "X")
    if src == "random":
        return SLOTS[4], "-", "D"
    return {"uniform": SLOTS[2], "wmean": SLOTS[0], "concat": SLOTS[1]}.get(ctx, INK2), ls, mk


def geometry_stride(labels, sel, geo: dict, path: Path, tag: str):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    ax = axs[0]
    # label codes: 0 train, 1 val, 2 test (never read), -1 buffer
    cmap = matplotlib.colors.ListedColormap(["#d9e8fa", "#fde3d4", "#d6d6d6", "#ffffff"])
    lab = np.where(labels < 0, 3, labels)
    ax.imshow(lab, cmap=cmap, vmin=0, vmax=3, interpolation="nearest", origin="upper")
    for sp, c in (("train", SLOTS[0]), ("val", SLOTS[1])):
        i = sel.idx(sp)
        ax.scatter(sel.col[i], sel.row[i], s=3, color=c, label=f"{sp} centers ({i.size})", linewidths=0)
    if len(sel.block):
        c0 = int(sel.idx("val")[0]) if sel.idx("val").size else 0
        for s in sel.strides:
            mk = _style_of_stride(s)[1]
            if f"S{s}" in sel.ctx:
                q = sel.ctx[f"S{s}"][c0]
                ax.scatter(q % labels.shape[1], q // labels.shape[1], s=18, marker=mk, facecolors="none",
                           edgecolors=INK, linewidths=0.8, label=f"stride {s} ring (one val center)")
    ax.set(title="Split map (blue train, orange val, grey test, white buffer) + centers", xlabel="col", ylabel="row")
    ax.legend(fontsize=6.5, loc="upper right", markerscale=1.5)
    ax = axs[1]
    kinds = list(geo["distances"]["kinds"])
    segs = list(geo.get("calibration", {}).keys())
    for seg in segs[:1]:                               # F/B share the XY list; first segment shown
        for j, k in enumerate(kinds):
            d = geo["distances"]["kinds"][k][seg]
            ax.errorbar([j], [d["median"]], yerr=[[d["median"] - d["p05"]], [d["p95"] - d["median"]]], fmt="o",
                        color=INK, capsize=3)
            if "nominal_axis_nm" in geo["distances"]["kinds"][k]:
                ax.scatter([j], [geo["distances"]["kinds"][k]["nominal_axis_nm"]], marker="_", s=200, color=SLOTS[1],
                           label="nominal axial distance" if j == 0 else None)
    ax.set_xticks(range(len(kinds)), kinds)
    ax.set_yscale("log")
    ax.set(title=f"Center -> context XY distance (nm, {segs[0] if segs else ''}; median, 5-95%)", ylabel="distance (nm)")
    ax.legend(fontsize=7)
    _tag(fig, tag)
    _save(fig, path)


def learning_curves(hist: list, path: Path, tag: str):
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.2), layout="constrained")
    arms = list(dict.fromkeys(h["arm"] for h in hist))
    for a in arms:
        rows = sorted([h for h in hist if h["arm"] == a], key=lambda h: int(h["epoch"]))
        meta = dict(arm=a, context=_ctx_from_id(a), source="random" if "RAND" in a else None, stride=_stride_from_id(a))
        c, ls, _ = arm_style(meta)
        ep = [int(h["epoch"]) for h in rows]
        axs[0].plot(ep, [_f(h["train_loss_norm"]) for h in rows], color=c, ls=ls, lw=1.1, label=a)
        axs[1].plot(ep, [_f(h["val_logging_missing_rmse_norm"]) for h in rows], color=c, ls=ls, lw=1.1, label=a)
    axs[0].set(title="Training loss (full MSE, normalized)", xlabel="epoch", ylabel="loss", yscale="log")
    axs[1].set(title="Validation logging curve (direct + DC missing RMSE, normalized; not used for selection)",
               xlabel="epoch", ylabel="missing RMSE (norm.)", yscale="log")
    axs[1].legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    _tag(fig, tag)
    _save(fig, path)


def _ctx_from_id(a: str) -> str:
    if "UNIFORM" in a:
        return "uniform"
    if "WMEAN" in a:
        return "wmean"
    if "CONCAT" in a and "CAP" not in a:
        return "concat"
    if a in ("LIN", "PCHIP"):
        return "baseline"
    return "none"


def _stride_from_id(a: str):
    m = re.search(r"-S(\d+)$", a)
    return int(m.group(1)) if m else None


def primary_rmse(table: list, path: Path, tag: str):
    rows = [r for r in table if r["primary_rmse_mV"] is not None]
    rows.sort(key=lambda r: r["primary_rmse_mV"])
    fig, ax = plt.subplots(figsize=(7.5, 0.32 * max(4, len(rows)) + 1.2), layout="constrained")
    for i, r in enumerate(rows):
        c, _, mk = arm_style(r)
        ax.scatter([r["primary_rmse_mV"]], [i], color=c, marker=mk, s=40, zorder=3)
        ax.text(r["primary_rmse_mV"], i + 0.28, f"{r['primary_rmse_mV']:.2f}", fontsize=6.5, color=INK2, ha="center")
    b0 = next((r["primary_rmse_mV"] for r in rows if r["arm"] == "SP-B0"), None)
    if b0:
        ax.axvline(b0, color=INK, lw=0.7, ls="--")
    ax.set_yticks(range(len(rows)), [r["arm"] + ("" if r["status"] in ("complete", "baseline") else f" [{r['status']}]")
                                     for r in rows], fontsize=7)
    ax.invert_yaxis()
    ax.set(xlabel="validation pooled missing RMSE, mean of K16/K32 (mV)",
           title="Primary metric (fixed primary epoch; dashed = SP-B0)")
    missing = [r["arm"] for r in table if r["primary_rmse_mV"] is None]
    if missing:
        ax.text(0.99, 0.01, "no value: " + ", ".join(missing), transform=ax.transAxes, ha="right", va="bottom",
                fontsize=6.5, color=INK2)
    _tag(fig, tag)
    _save(fig, path)


def rmse_by_k(table: list, budgets, path: Path, tag: str):
    fig, ax = plt.subplots(figsize=(9.5, 4.6), layout="constrained")
    for r in table:
        ys = [_f(r.get(f"K{k}_rmse_mV")) for k in budgets]
        if not np.isfinite(ys).any():
            continue
        c, ls, mk = arm_style(r)
        ax.plot(budgets, ys, color=c, ls=ls, marker=mk, ms=4, lw=1.2, label=r["arm"])
    _k_axis(ax, budgets)
    ax.set(xlabel="K", ylabel="val pooled missing RMSE (mV)", yscale="log", title="Validation RMSE by budget")
    ax.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    _tag(fig, tag)
    _save(fig, path)


def stride_comparison(table: list, strides, path: Path, tag: str):
    fig, ax = plt.subplots(figsize=(6.5, 4.2), layout="constrained")
    by = {r["arm"]: r for r in table}
    for ctx, c, lab in (("WMEAN", SLOTS[0], "weighted mean"), ("CONCAT", SLOTS[1], "concat")):
        ys = [_f((by.get(f"SP-{ctx}-S{s}") or {}).get("primary_rmse_mV")) for s in strides]
        ax.plot(strides, ys, color=c, marker="o", lw=1.4, label=lab)
    for nm, c, ls in (("SP-B0", INK, "--"), ("SP-RAND-CONCAT", SLOTS[4], ":"), ("SP-UNIFORM-S1", SLOTS[2], "-.")):
        v = _f((by.get(nm) or {}).get("primary_rmse_mV"))
        if np.isfinite(v):
            ax.axhline(v, color=c, ls=ls, lw=0.9, label=nm)
    ax.set_xscale("log")
    ax.set_xticks(strides, [str(s) for s in strides])
    ax.set(xlabel="stride (grid cells; 8 neighbours each)", ylabel="primary val RMSE (mV)",
           title="Spatial range (same 8 offsets, same hidden width)")
    ax.legend(fontsize=7)
    _tag(fig, tag)
    _save(fig, path)


def weight_maps(wts: list, epoch: int, path: Path, tag: str):
    rows = [w for w in wts if int(_f(w["epoch"])) == int(epoch)]
    rows = sorted(rows, key=lambda w: (w["context"] != "uniform", np.nan_to_num(_f(w.get("stride")), nan=1e9)))
    n = max(1, len(rows))
    fig, axs = plt.subplots(1, n, figsize=(2.6 * n + 0.8, 3.0), layout="constrained", squeeze=False)
    vmax = max([max(_f(w[f"w_{i}"]) for i in range(8)) for w in rows] + [0.125]) if rows else 0.125
    im = None
    for ax, w in zip(axs[0], rows):
        grid = np.full((3, 3), np.nan)
        for i, (dy, dx) in enumerate(OFFSETS8):
            grid[dy + 1, dx + 1] = _f(w[f"w_{i}"])
        im = ax.imshow(grid, cmap="Blues", vmin=0, vmax=vmax)
        for i, (dy, dx) in enumerate(OFFSETS8):
            ax.text(dx + 1, dy + 1, f"{grid[dy + 1, dx + 1]:.3f}", ha="center", va="center", fontsize=7, color=INK)
        ax.text(1, 1, "center", ha="center", va="center", fontsize=6.5, color=INK2)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{w['arm']}\nn_eff {_f(w.get('n_eff')):.2f}", fontsize=8)
    if im is not None:
        fig.colorbar(im, ax=axs[0].tolist(), shrink=0.8, label="weight")
    fig.suptitle(f"Mean weights at epoch {epoch} (row-major offsets; not a material property)", fontsize=9)
    _tag(fig, tag)
    _save(fig, path)


def paired_controls(paired: list, path: Path, tag: str):
    rows = [p for p in paired if p["K"] == "primary"]
    fig, ax = plt.subplots(figsize=(8.5, 0.3 * max(4, len(rows)) + 1.4), layout="constrained")
    for i, p in enumerate(rows):
        d = _f(p["delta_rmse_mV"])
        lo, hi = _f(p["ci95_lo_mV"]), _f(p["ci95_hi_mV"])
        c = SLOTS[0] if d < 0 else SLOTS[7]
        if np.isfinite(lo) and np.isfinite(hi):
            ax.plot([lo, hi], [i, i], color=c, lw=1.4)
        ax.scatter([d], [i], color=c, s=24, zorder=3)
    ax.axvline(0, color=INK, lw=0.7)
    ax.set_yticks(range(len(rows)), [f"{p['arm']} − {p['reference']}" for p in rows], fontsize=6.5)
    ax.invert_yaxis()
    ax.set(xlabel="Δ primary RMSE (mV), arm − reference (negative = arm better); 95% spatial-block bootstrap",
           title="Pre-specified paired comparisons (validation)")
    _tag(fig, tag)
    _save(fig, path)


def examples(x_true, lin, preds: dict, mask, coords, seg: str, k: int, path: Path, tag: str):
    n = len(x_true)
    fig, axs = plt.subplots(max(1, n), 1, figsize=(10.5, 2.6 * max(1, n)), layout="constrained", squeeze=False)
    idx = np.flatnonzero(mask)
    cols = [SLOTS[0], SLOTS[1], SLOTS[4], SLOTS[2], SLOTS[3]]
    for i in range(n):
        ax = axs[i, 0]
        t = np.arange(x_true.shape[1])
        ax.plot(t, x_true[i], color="#bdbdbd", lw=2.6, label="full-rate reference (not observed)")
        ax.plot(t, lin[i], color=INK2, lw=0.9, ls=":", label="LIN")
        for j, (a, xh) in enumerate(preds.items()):
            ax.plot(t, xh[i], color=cols[j % len(cols)] if j < len(cols) else INK, lw=1.0, ls="--" if j else "-", label=a)
        ax.scatter(idx, x_true[i, idx], s=12, color=INK, zorder=4, label=f"observed (K={k})")
        r, c = coords[i]
        ax.set(title=f"val center row {r}, col {c} ({seg}); fixed seeded example", xlabel="sample index",
               ylabel="deflection (V)")
        if i == 0:
            ax.legend(fontsize=6.5, ncol=3)
    _tag(fig, tag)
    _save(fig, path)
