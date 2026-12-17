"""Stage 0.5 figures (static PNG, palette of src.progressive.plots; every figure carries the mode tag)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.progressive.plots import INK, INK2, SLOTS, _save  # noqa: E402

from .plots import _k_axis, _tag  # noqa: E402

DCOL = {"RAW": SLOTS[0], "RES": SLOTS[1], "POD8": SLOTS[2], "PRES": SLOTS[3], "LOORES": SLOTS[4], "ORACLE_E": SLOTS[7],
        "MEAN": INK2}
MODEL_COL = {"full": INK, "fold0": SLOTS[0], "fold1": SLOTS[1], "fold2": SLOTS[2]}


def _f(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return np.nan
    return x


def p_learning_curves(histories: dict, milestones: list, primary: int, path: Path, tag: str):
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8), layout="constrained")
    for name, h in histories.items():
        ep = [r["epoch"] for r in h]
        col = MODEL_COL.get(name, SLOTS[5])
        axs[0].plot(ep, [r["train_loss_norm"] for r in h], color=col, lw=1.6, label=name)
        axs[1].plot(ep, [r["val_missing_rmse_norm"] for r in h], color=col, lw=1.6, label=name)
    for ax in axs:
        for e in milestones:
            ax.axvline(e, color=INK2, lw=0.8, ls=":" if e != primary else "--")
        ax.set_xlabel("epoch")
        ax.legend(fontsize=7)
    axs[0].set(title="P training loss (full MSE, normalized units)", ylabel="loss", yscale="log")
    axs[1].set(title="Logging curve: direct+DC missing RMSE (normalized)\nfull: outer val; foldF: held-out fold train centers",
               ylabel="missing RMSE (norm.)", yscale="log")
    _tag(fig, tag + f" | dashed = primary epoch {primary} (fixed, not selected)")
    _save(fig, path)


def similarity_vs_oracle(pair_s: dict, oracle_s: np.ndarray, k: int, descs, path: Path, tag: str):
    fig, axs = plt.subplots(1, len(descs), figsize=(3.1 * len(descs), 3.3), layout="constrained", sharey=True)
    for ax, d in zip(np.atleast_1d(axs), descs):
        a, b = pair_s[d].ravel(), oracle_s.ravel()
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() > 2:
            ax.hexbin(a[ok], b[ok], gridsize=40, bins="log", cmap="Blues", mincnt=1, extent=(-1, 1, -1, 1))
            r = np.corrcoef(a[ok], b[ok])[0, 1] if np.ptp(a[ok]) > 0 and np.ptp(b[ok]) > 0 else np.nan
            ax.set_title(f"{d} (Pearson {r:.3f}, n={ok.sum()})", fontsize=8)
        ax.set_xlabel(f"sparse {d} cosine")
        ax.plot([-1, 1], [-1, 1], color=INK2, lw=0.6)
    np.atleast_1d(axs)[0].set_ylabel("ORACLE-E cosine (diagnostic)")
    fig.suptitle(f"Validation local R1 pairs, K={k}: descriptor vs actual interpolation-residual cosine", fontsize=9)
    _tag(fig, tag)
    _save(fig, path)


def similarity_saturation(sim_rows: list, budgets, descs, path: Path, tag: str):
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.6), layout="constrained")
    for d in descs:
        rows = [r for r in sim_rows if r["split"] == "val" and r["radius"] == 1 and r["context"] == "local"
                and r["descriptor"] == d and r["subset"] == "own_valid"]
        rows.sort(key=lambda r: r["K"])
        if not rows:
            continue
        kk = [r["K"] for r in rows]
        axs[0].plot(kk, [_f(r["frac_ge_0.99"]) for r in rows], marker="o", color=DCOL.get(d, INK), label=d)
        axs[1].plot(kk, [_f(r.get("oracle_pearson")) for r in rows], marker="o", color=DCOL.get(d, INK), label=d)
    for ax in axs:
        _k_axis(ax, budgets)
        ax.set_xlabel("K")
        ax.legend(fontsize=7)
    axs[0].set(title="Saturation: fraction of local R1 cosines >= 0.99 (val)", ylabel="fraction", ylim=(-0.02, 1.02))
    axs[1].set(title="Agreement with ORACLE-E (Pearson, val local R1, own-valid)", ylabel="Pearson r")
    _tag(fig, tag)
    _save(fig, path)


def neighbor_ranking(rank_rows: list, budgets, descs, path: Path, tag: str):
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    for d in descs:
        rows = sorted([r for r in rank_rows if r["split"] == "val" and r["descriptor"] == d and r["subset"] == "all_valid"],
                      key=lambda r: r["K"])
        if not rows:
            continue
        kk = [r["K"] for r in rows]
        for ax, key in zip(axs, ("spearman_mean", "top1_rate", "top3_overlap_mean")):
            ax.plot(kk, [_f(r[key]) for r in rows], marker="o", color=DCOL.get(d, INK), label=d)
    for ax, t in zip(axs, ("mean per-center Spearman (8 neighbours)", "top-1 neighbour match rate",
                           "top-3 overlap (fraction)")):
        _k_axis(ax, budgets)
        ax.set(title=t, xlabel="K")
        ax.legend(fontsize=7)
    axs[1].axhline(1 / 8, color=INK2, lw=0.8, ls=":")
    axs[2].axhline(3 / 8, color=INK2, lw=0.8, ls=":")
    fig.suptitle("Validation: does the descriptor order the 8 local neighbours like ORACLE-E? (dotted = random order)",
                 fontsize=9)
    _tag(fig, tag)
    _save(fig, path)


_BASE_STYLE = {"LIN": (INK2, ":"), "PCHIP": (INK2, "-."), "CENTER": (INK, "-"), "CENTER_DUP": (INK, ":"),
               "P_DIRECT": (INK, "-"), "P_CORR_CENTER": (INK2, "-"), "P_CORR_CENTER_DUP": (INK2, ":")}


def _arm_style(a: str):
    """Colour = descriptor (DCOL; MEAN = grey), solid = local, dashed = matched random; baselines in ink."""
    if a in _BASE_STYLE:
        return _BASE_STYLE[a]
    core = a.replace("P_CORR_", "")
    ls = "--" if core.startswith("RAND") else "-"
    for d, c in DCOL.items():
        if f"_{d}_" in f"_{core}_":
            return c, ls
    return INK2, ls


def probe_rmse(metrics: list, probe: str, arms: list[str], budgets, path: Path, tag: str, title: str):
    fig, ax = plt.subplots(figsize=(9.5, 4.4), layout="constrained")
    for a in arms:
        rows = sorted([m for m in metrics if m["probe"] == probe and m["arm"] == a and m["split"] == "val"
                       and m["stratum"] == "all"], key=lambda m: m["K"])
        if not rows:
            continue
        c, ls = _arm_style(a)
        ax.plot([m["K"] for m in rows], [m["missing_rmse"] * 1e3 for m in rows], marker="o", ms=4, ls=ls,
                color=c, lw=1.4 if a in _BASE_STYLE else 1.2, label=a)
    _k_axis(ax, budgets)
    ax.set(xlabel="K", ylabel="pooled missing RMSE (mV)", yscale="log", title=title)
    ax.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False,
              title="solid = local, dashed = random", title_fontsize=6.5)
    _tag(fig, tag)
    _save(fig, path)


def gain_panel(ranking: list, path: Path, tag: str, descs):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.0), layout="constrained")
    for ax, probe in zip(axs, ("A", "B")):
        rows = {r["arm"]: r for r in ranking if r["probe"] == probe}
        pre_l, pre_r = ("LOCAL_", "RAND_") if probe == "A" else ("P_CORR_LOCAL_", "P_CORR_RAND_")
        mean_l = rows.get(f"{pre_l}MEAN_R1", {}).get("primary_rmse_V")
        xs, labels = np.arange(len(descs)), []
        for j, (nm, refname) in enumerate((("vs uniform (local)", "uniform"), ("vs matched random", "random"))):
            vals = []
            for d in descs:
                r = rows.get(f"{pre_l}{d}_R1")
                if r is None or r["primary_rmse_V"] is None:
                    vals.append(np.nan)
                    continue
                ref = mean_l if refname == "uniform" else rows.get(f"{pre_r}{d}_R1", {}).get("primary_rmse_V")
                vals.append(100 * (ref - r["primary_rmse_V"]) / ref if ref else np.nan)
            ax.bar(xs + (j - 0.5) * 0.38, vals, width=0.36, color=SLOTS[j], label=nm)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.axhline(1, color=INK2, lw=0.6, ls=":")
        ax.set_xticks(xs, list(descs))
        ax.set(title=f"Probe {probe}: relative primary gain of LOCAL descriptor arms (%)", ylabel="(ref - arm)/ref (%)")
        ax.legend(fontsize=7)
    _tag(fig, tag + " | dotted = 1 % exploratory heuristic (not a significance test)")
    _save(fig, path)


def examples(x_true, preds: dict, y, idx, rows: list, titles: list, k: int, path: Path, tag: str):
    fig, axs = plt.subplots(len(rows), 1, figsize=(9, 2.6 * len(rows)), layout="constrained", squeeze=False)
    t = np.arange(x_true.shape[1])
    for ax, r, ttl in zip(axs[:, 0], rows, titles):
        ax.plot(t, x_true[r], color="#bbbbbb", lw=3, label="full-rate reference (ORACLE, not observed)")
        for i, (name, xh) in enumerate(preds.items()):
            ax.plot(t, xh[r], lw=1.1, color=[SLOTS[0], INK, SLOTS[2], SLOTS[3]][i % 4], ls="-" if i < 2 else "--", label=name)
        ax.scatter(idx, y[r], s=16, color=SLOTS[1], zorder=4, label=f"observed (K={k})")
        ax.set(title=ttl, xlabel="sample index", ylabel="deflection (V)")
        ax.legend(fontsize=6.5, ncol=3)
    _tag(fig, tag)
    _save(fig, path)
