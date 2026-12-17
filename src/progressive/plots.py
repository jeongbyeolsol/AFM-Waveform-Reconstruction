"""Static figures (matplotlib, PNG). Methods keep fixed colors (entity, not rank)
from the validated default categorical order; markers give a second channel."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
METHOD_STYLE = {
    "linear": (SLOTS[0], "o"), "pchip": (SLOTS[1], "s"), "direct": (SLOTS[2], "D"),
    "cold": (SLOTS[3], "^"), "refresh": (SLOTS[4], "v"),
}

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "axes.titlesize": 9.5, "axes.titlecolor": INK, "lines.linewidth": 1.4, "lines.markersize": 5,
})


def _save(fig, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def representative_waveforms(x: np.ndarray, labels: list[str], path: Path, title: str, unit: str = "V") -> None:
    fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
    i = np.arange(x.shape[1])
    for j, (w, lab) in enumerate(zip(x, labels)):
        ax.plot(i, w, color=SLOTS[j % len(SLOTS)], lw=1.2, label=lab)
    ax.set(xlabel="Sample index (no verified time axis)", ylabel=f"Fast In Deflection ({unit})", title=title,
           xlim=(0, x.shape[1] - 1))
    ax.legend(fontsize=8)
    _save(fig, path)


def forward_masks(masks: dict[int, np.ndarray], path: Path, title: str) -> None:
    """Raster: one row per budget K (descending), dots at observed indices."""
    ks = sorted(masks, reverse=True)
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(ks) + 1.2), layout="constrained")
    for r, k in enumerate(ks):
        idx = np.flatnonzero(masks[k])
        ax.scatter(idx, np.full(idx.size, r), s=6 if k > 128 else 12, marker="|", color=SLOTS[0], linewidths=1)
    ax.set_yticks(range(len(ks)), [f"K={k}" for k in ks])
    ax.invert_yaxis()
    n = len(next(iter(masks.values())))
    ax.set(xlabel="Sample index", xlim=(-2, n + 1), title=title)
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def pattern_comparison(masks: dict[str, dict[int, np.ndarray]], path: Path) -> None:
    pats = list(masks)
    ks = sorted(next(iter(masks.values())), reverse=True)
    fig, axs = plt.subplots(len(pats), 1, figsize=(8, 1.0 + 0.9 * len(pats) * max(1, len(ks)) / 3),
                            sharex=True, layout="constrained", squeeze=False)
    for ax, p in zip(axs[:, 0], pats):
        for r, k in enumerate(ks):
            idx = np.flatnonzero(masks[p][k])
            ax.scatter(idx, np.full(idx.size, r), s=14, marker="|", color=SLOTS[0], linewidths=1)
        ax.set_yticks(range(len(ks)), [f"K={k}" for k in ks])
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_title(p)
    axs[-1, 0].set_xlabel("Sample index")
    _save(fig, path)


def degraded_examples(x0: np.ndarray, masks: dict[int, np.ndarray], path: Path, unit: str = "V") -> None:
    ks = sorted(masks, reverse=True)
    fig, axs = plt.subplots(len(ks), 1, figsize=(8, 1.25 * len(ks) + 0.6), sharex=True, layout="constrained",
                            squeeze=False)
    i = np.arange(len(x0))
    for ax, k in zip(axs[:, 0], ks):
        idx = np.flatnonzero(masks[k])
        ax.plot(i, x0, color=AXIS, lw=1.0, label="full-rate x0 (reference)")
        ax.scatter(idx, x0[idx], s=12, color=SLOTS[0], zorder=3, label="kept samples (D_t x0)")
        ax.set_ylabel(unit)
        ax.set_title(f"K={k} (K/N={k / len(x0):.3f})", loc="left")
    axs[0, 0].legend(fontsize=7, loc="lower left")
    axs[-1, 0].set_xlabel("Sample index (missing samples are not drawn: zero-fill is a placeholder)")
    _save(fig, path)


def schedule_plot(budgets: list[int], path: Path, n: int) -> None:
    fig, ax = plt.subplots(figsize=(5, 3.2), layout="constrained")
    t = np.arange(len(budgets))
    ax.plot(t, budgets, color=SLOTS[0], marker="o", drawstyle="default")
    for ti, k in zip(t, budgets):
        ax.annotate(str(k), (ti, k), textcoords="offset points", xytext=(4, 4), fontsize=7, color=INK2)
    ax.set_yscale("log", base=2)
    ax.set(xlabel="Step t (0 = full rate)", ylabel="Actual K(t) (log2)", title=f"Degradation schedule, N={n}")
    _save(fig, path)


def nesting_plot(order: np.ndarray, budgets: list[int], path: Path, title: str) -> None:
    """Entry budget of each sample index (rank + 1): index i is observed for every K >= entry(i)."""
    n = len(order)
    entry = np.empty(n, dtype=np.int64)
    entry[order] = np.arange(1, n + 1)
    fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
    ax.scatter(np.arange(n), entry, s=4, color=SLOTS[0])
    for k in budgets:
        ax.axhline(k, color=AXIS, lw=0.7)
        ax.annotate(f"K={k}", (n - 1, k), xytext=(2, 1), textcoords="offset points", fontsize=7, color=INK2)
    ax.set_yscale("log", base=2)
    ax.set(xlabel="Sample index", ylabel="Entry budget (log2)", xlim=(0, n - 1),
           title=title + " — below a line = observed at that K (prefix => nested)")
    _save(fig, path)


def training_curve(history: list[dict], path: Path) -> None:
    ep = [h["epoch"] for h in history]
    fig, axs = plt.subplots(1, 2, figsize=(8, 3), layout="constrained")
    axs[0].plot(ep, [h["train_loss"] for h in history], color=SLOTS[0], marker="o")
    axs[0].set(xlabel="Epoch", ylabel="Train loss (normalized units)", title="Training loss")
    axs[1].plot(ep, [h["val_missing_rmse_norm"] for h in history], color=SLOTS[0], marker="o")
    axs[1].set(xlabel="Epoch", ylabel="Missing RMSE (normalized)", title="Validation (direct + DC)")
    _save(fig, path)


def error_vs_budget(summary: list[dict], path: Path, pattern: str, unit: str = "V") -> None:
    """RMSE vs K for each method (progressive methods at their full path, nfe='all')."""
    rows = [r for r in summary if r["pattern"] == pattern and r.get("full_path", True)]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
    for metric, ax, lab in (("rmse_all", axs[0], "RMSE, all samples"),
                            ("rmse_missing", axs[1], "RMSE, unobserved samples")):
        for meth, (col, mk) in METHOD_STYLE.items():
            rr = sorted([r for r in rows if r["method"] == meth and r.get(metric) is not None], key=lambda r: r["K"])
            if not rr:
                continue
            ks = [r["K"] for r in rr]
            ax.plot(ks, [r[metric] for r in rr], color=col, marker=mk,
                    label=meth + (" (full path)" if meth in ("cold", "refresh") else ""))
            for r in rr:
                if r.get("heldout") and meth in ("direct", "cold", "refresh"):
                    ax.scatter([r["K"]], [r[metric]], s=60, facecolors="none", edgecolors=INK2, linewidths=0.8)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set(xlabel="Observed budget K (log2)", ylabel=f"Mean RMSE ({unit})", title=lab + " (per-waveform mean)")
    axs[0].legend(fontsize=7)
    fig.suptitle(f"Pattern {pattern} — open gray circles: model at budgets never used in training", fontsize=9)
    _save(fig, path)


def nfe_vs_error(summary: list[dict], path: Path, pattern: str, unit: str = "V") -> None:
    rows = [r for r in summary if r["pattern"] == pattern and r.get("rmse_missing") is not None]
    ks = sorted({r["K"] for r in rows})
    if not ks:
        return
    ncol = min(4, len(ks))
    nrow = -(-len(ks) // ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(2.8 * ncol + 0.6, 2.9 * nrow + 0.4), layout="constrained",
                            squeeze=False)
    for ax in axs.flat[len(ks):]:
        ax.set_visible(False)
    for ax, k in zip(axs.flat, ks):
        for meth, (col, mk) in METHOD_STYLE.items():
            rr = sorted([r for r in rows if r["K"] == k and r["method"] == meth], key=lambda r: r["nfe"])
            if rr:
                ax.plot([r["nfe"] for r in rr], [r["rmse_missing"] for r in rr], color=col, marker=mk, label=meth)
        ax.set(title=f"K={k}", xlabel="Network evaluations (NFE)")
    for row in axs:
        row[0].set_ylabel(f"Mean unobserved RMSE ({unit})")
    axs[0, 0].legend(fontsize=7)
    fig.suptitle(f"Pattern {pattern} — interpolation shown at NFE 0", fontsize=9)
    _save(fig, path)


def overlay(x0: np.ndarray, mask: np.ndarray, recon: dict[str, np.ndarray], path: Path, title: str,
            unit: str = "V") -> None:
    i = np.arange(len(x0))
    idx = np.flatnonzero(mask)
    fig, axs = plt.subplots(2, 1, figsize=(8, 5), sharex=True, layout="constrained", height_ratios=[3, 2])
    axs[0].plot(i, x0, color=INK, lw=1.0, label="full-rate measured x0")
    for name, xh in recon.items():
        col, _ = METHOD_STYLE.get(name.split("@")[0], (SLOTS[5], "o"))
        axs[0].plot(i, xh, color=col, lw=1.0, alpha=0.9, label=name)
        axs[1].plot(i, xh - x0, color=col, lw=1.0, label=name)
    axs[0].scatter(idx, x0[idx], s=14, color=INK, zorder=4, label=f"observed (K={idx.size})")
    axs[1].axhline(0, color=AXIS, lw=0.8)
    axs[0].set(ylabel=unit, title=title)
    axs[1].set(ylabel=f"Error ({unit})", xlabel="Sample index", xlim=(0, len(x0) - 1))
    axs[0].legend(fontsize=7, ncol=2)
    _save(fig, path)
