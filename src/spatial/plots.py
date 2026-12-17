"""Stage 0 figures (static PNG). Palette / style of src.progressive.plots (fixed categorical order).
Every figure carries the mode tag ("smoke" figures must not be read as pilot results)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from src.progressive.plots import GRID, INK, INK2, SLOTS, _save  # noqa: E402

from .similarity import phase  # noqa: E402
from .stage0 import DESCRIPTORS  # noqa: E402

DCOL = {d: SLOTS[i] for i, d in enumerate(DESCRIPTORS)}          # fixed: RAW, RES, POD3, POD8, POD16
SPLIT_COL = {"train": SLOTS[0], "val": SLOTS[1], "test": SLOTS[2]}


def _tag(fig, tag):
    fig.get_layout_engine().set(rect=(0, 0.035, 1, 0.965))       # reserve a footer for the mode tag
    fig.text(0.995, 0.005, tag, ha="right", va="bottom", fontsize=7, color=INK2)


def _k_axis(ax, budgets):
    from matplotlib.ticker import NullFormatter
    ax.set_xscale("log")
    ax.set_xticks(budgets, [str(k) for k in budgets])
    ax.xaxis.set_minor_formatter(NullFormatter())


def patch_geometry(labels, sel, xy, nx, ex_center, path: Path, tag: str):
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.6), layout="constrained")
    cmap = ListedColormap(["#ffffff", SPLIT_COL["train"], SPLIT_COL["val"], SPLIT_COL["test"]])
    axs[0].imshow(labels + 1, cmap=cmap, vmin=0, vmax=3, interpolation="nearest", alpha=0.35)
    for s, mk in (("train", "o"), ("val", "s")):
        i = sel.idx(s)
        axs[0].scatter(sel.col[i], sel.row[i], s=6, marker=mk, color=SPLIT_COL[s], label=f"{s} centers (n={i.size})")
    axs[0].scatter([], [], marker="s", color=SPLIT_COL["test"], alpha=0.35, label="test (geometry only, not read)")
    axs[0].scatter([], [], marker="s", color="#ffffff", edgecolors=INK2, label="buffer (-1)")
    axs[0].set(title="Storage-grid split labels and selected centers", xlabel="col (storage index)",
               ylabel="row (storage index)")
    axs[0].legend(fontsize=7, loc="upper right")
    axs[0].grid(False)
    r0, c0 = ex_center
    for j, (sid, (x, y)) in enumerate(xy.items()):
        rr, cc = np.mgrid[r0 - 2:r0 + 3, c0 - 2:c0 + 3]
        px, py = x[rr, cc] - x[r0, c0], y[rr, cc] - y[r0, c0]
        axs[1].scatter(px.ravel(), py.ravel(), s=40 if j == 0 else 18, marker="o" if j == 0 else "x",
                       color=SLOTS[j], label=f"{sid} (5x5 patch)", zorder=3)
    axs[1].scatter([0], [0], s=90, facecolors="none", edgecolors=INK, label="center", zorder=4)
    axs[1].set(title=f"Measured XY of one 5x5 patch (center row {r0}, col {c0})", xlabel="x - x_center (nm)",
               ylabel="y - y_center (nm)")
    axs[1].set_aspect("equal")
    axs[1].legend(fontsize=7)
    _tag(fig, tag)
    _save(fig, path)


def distance_similarity(dist_rows, path: Path, tag: str):
    keys = [("raw_cos", "raw cosine"), ("res_cos", "fit-residual cosine"),
            ("res_centered_cos", "residual cosine (train mean residual removed)"), ("pod8_cos", "POD8 coefficient cosine")]
    keys = [(k, t) for k, t in keys if any(f"{k}_center_mean" in r for r in dist_rows)]
    classes = ["local_d=1", "local_d=sqrt2", "local_d=2", "local_d=sqrt5", "local_d=sqrt8", "random"]
    xl = ["1", "√2", "2", "√5", "√8", "random"]
    fig, axs = plt.subplots(1, len(keys), figsize=(3.2 * len(keys), 3.4), layout="constrained", squeeze=False)
    for ax, (k, t) in zip(axs[0], keys):
        for j, s in enumerate(("train", "val")):
            v = []
            for c in classes:
                r = next((x for x in dist_rows if x["split"] == s and x["segment"] == "all" and x["center_stratum"] == "all"
                          and x["pair_class"] == c and x["pair_stratum"] == "all_pairs"), None)
                v.append(np.nan if r is None or r.get(f"{k}_center_mean") is None else r[f"{k}_center_mean"])
            ax.plot(range(len(classes)), v, marker="o", color=SPLIT_COL[s], label=s)
        ax.set_xticks(range(len(classes)), xl)
        ax.set(title=t, xlabel="grid distance (pitch units) / control", ylabel="mean of per-center means")
        ax.legend(fontsize=7)
    fig.suptitle("Full-rate ORACLE similarity vs storage-grid distance (diagnostic, not a model input)", fontsize=9)
    _tag(fig, tag)
    _save(fig, path)


def sparse_oracle(pair, meta, ks, path: Path, tag: str):
    from .analysis import ORACLE_OF
    rows = np.flatnonzero(meta["split"] == "val")
    cols = np.flatnonzero((meta["kind"] == "local") & (meta["cheb"] == 1))
    fig, axs = plt.subplots(len(ks), len(DESCRIPTORS), figsize=(3.0 * len(DESCRIPTORS), 2.8 * len(ks)),
                            layout="constrained", squeeze=False)
    for i, k in enumerate(ks):
        for j, d in enumerate(DESCRIPTORS):
            ax = axs[i][j]
            sp = pair[f"s_{d}_K{k}"][np.ix_(rows, cols)].ravel()
            o = pair[ORACLE_OF[d]][np.ix_(rows, cols)].ravel() if ORACLE_OF[d] in pair else np.full(sp.size, np.nan)
            ok = np.isfinite(sp) & np.isfinite(o)
            if ok.sum() > 2:
                ax.hexbin(o[ok], sp[ok], gridsize=40, cmap="Blues", mincnt=1, bins="log")
                lo = min(o[ok].min(), sp[ok].min())
                ax.plot([lo, 1], [lo, 1], color=INK2, lw=0.8, ls="--")
            else:
                ax.text(0.5, 0.5, "no valid pairs", ha="center", transform=ax.transAxes)
            ax.set(title=f"{d}, K={k} (valid {ok.mean():.1%})", xlabel="oracle (full-rate) cosine", ylabel="sparse cosine")
    fig.suptitle("Sparse vs full-rate oracle similarity, validation, local R1 pairs (count, log colour)", fontsize=9)
    _tag(fig, tag)
    _save(fig, path)


def phase_distribution(pair, meta, k, path: Path, tag: str):
    rows = np.flatnonzero(meta["split"] == "val")
    loc = np.flatnonzero((meta["kind"] == "local") & (meta["cheb"] == 1))
    rnd = np.flatnonzero(meta["kind"] == "random")[loc]
    fig, axs = plt.subplots(2, len(DESCRIPTORS), figsize=(3.0 * len(DESCRIPTORS), 5.8), layout="constrained")
    for j, d in enumerate(DESCRIPTORS):
        for lab, cols, col in (("local R1", loc, DCOL[d]), ("random R1", rnd, INK2)):
            th = np.degrees(phase(pair[f"s_{d}_K{k}"][np.ix_(rows, cols)].ravel(), "angular"))
            th = th[np.isfinite(th)]
            if th.size:
                axs[0][j].hist(th, bins=np.linspace(0, 180, 61), histtype="step", color=col, label=lab, density=True)
        axs[0][j].set(title=f"{d}: θ = arccos(s), K={k}", xlabel="θ (deg)", ylabel="density")
        axs[0][j].legend(fontsize=7)
        th = phase(pair[f"s_{d}_K{k}"][np.ix_(rows, loc)].ravel(), "angular")
        th = th[np.isfinite(th)][:4000]
        t = np.linspace(0, np.pi, 100)
        axs[1][j].plot(np.cos(t), np.sin(t), color=GRID, lw=1)
        axs[1][j].scatter(np.cos(th), np.sin(th), s=8, color=DCOL[d], alpha=0.3, label="local R1 (≤4000)")
        axs[1][j].set(xlim=(-1.05, 1.05), ylim=(-0.05, 1.05), xlabel="Re z = s", ylabel="Im z = √(1-s²)",
                      title="unit-circle projection")
        axs[1][j].set_aspect("equal")
        axs[1][j].legend(fontsize=7)
    fig.suptitle("Phase of sparse similarity (validation). A deterministic transform of s: no new information; "
                 "spread is not evidence of reconstruction gain", fontsize=9)
    _tag(fig, tag)
    _save(fig, path)


def fit_pod_stability(fit_rows, pod_rows, path: Path, tag: str):
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4), layout="constrained")
    for j, s in enumerate(("train", "val")):
        r = [x for x in fit_rows if x["split"] == s and x["K"] != "full" and "abs_dshift_median" in x]
        if r:
            ks = [x["K"] for x in r]
            axs[0].plot(ks, [x["abs_dshift_median"] for x in r], marker="o", color=SPLIT_COL[s], label=f"{s} median |Δτ|")
            axs[0].plot(ks, [x["abs_dshift_p90"] for x in r], marker="s", ls="--", color=SPLIT_COL[s], label=f"{s} p90 |Δτ|")
    axs[0].set(title="RES sparse fit: shift error vs full fit", xlabel="K", ylabel="|τ_sparse − τ_full| (samples)")
    axs[0].legend(fontsize=7)
    for d, col in ((3, DCOL["POD3"]), (8, DCOL["POD8"]), (16, DCOL["POD16"])):
        r = [x for x in pod_rows if x["d"] == d]
        ks = [x["K"] for x in r]
        axs[1].plot(ks, [x["condition"] for x in r], marker="o", color=col, label=f"d={d}")
        axs[2].plot(ks, [x["val_coef_relerr_median"] for x in r], marker="o", color=col, label=f"d={d} (val median)")
    axs[1].axhline(1e8, color=INK2, ls=":", lw=1, label="unreliable threshold 1e8")
    axs[1].set(yscale="log", title="POD: cond(U[Ω, :d])", xlabel="K", ylabel="condition number")
    axs[2].set(yscale="log", title="POD: sparse coefficient relative error", xlabel="K",
               ylabel="‖â − a_oracle‖ / ‖a_oracle‖")
    for ax in axs:
        ks_all = sorted({int(x["K"]) for x in pod_rows})
        _k_axis(ax, ks_all)
    axs[1].legend(fontsize=7)
    axs[2].legend(fontsize=7)
    _tag(fig, tag)
    _save(fig, path)


MAIN_ARMS = [("LIN", SLOTS[0], "-"), ("PCHIP", SLOTS[1], "-"), ("POD_RECON_8", SLOTS[6], "-"), ("CENTER", INK, "-"),
             ("LOCAL_MEAN_R1", SLOTS[2], "-"), ("RAND_MEAN_R1", SLOTS[2], "--"), ("LOCAL_MEAN_R2", SLOTS[5], "-"),
             ("RAND_MEAN_R2", SLOTS[5], "--")]


def probe_rmse(metrics, budgets, best_weighted, path: Path, tag: str):
    val = {(m["arm"], m["K"]): m["missing_rmse"] for m in metrics if m["split"] == "val" and m["stratum"] == "all"
           and m.get("n_waves", 0) > 0}
    arms = list(MAIN_ARMS)
    if best_weighted:
        rnd = "RAND_" + best_weighted[len("LOCAL_"):]
        arms += [(best_weighted, SLOTS[3], "-"), (rnd, SLOTS[3], "--")]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    for a, col, ls in arms:
        ks = [k for k in budgets if (a, k) in val]
        if ks:
            axs[0].plot(ks, [val[(a, k)] * 1e3 for k in ks], marker="o", color=col, ls=ls, label=a)
            if a not in ("CENTER", "LIN", "PCHIP") and not a.startswith("POD_RECON") \
                    and all(("CENTER", k) in val for k in ks):
                axs[1].plot(ks, [(val[("CENTER", k)] - val[(a, k)]) / val[("CENTER", k)] * 100 for k in ks],
                            marker="o", color=col, ls=ls, label=a)
    axs[0].set(yscale="log", title="Validation pooled missing RMSE (center waves, F+B)", xlabel="K",
               ylabel="missing RMSE (mV)")
    axs[1].axhline(0, color=INK2, lw=0.8)
    axs[1].set(title="Relative improvement vs CENTER ridge (ridge arms only)", xlabel="K",
               ylabel="(CENTER − arm)/CENTER (%)")
    for ax in axs:
        _k_axis(ax, budgets)
        ax.legend(fontsize=7, ncol=2)
    _tag(fig, tag)
    _save(fig, path)


def local_random_gain(ranking, primary, path: Path, tag: str):
    rk = {r["arm"]: r for r in ranking}
    names = ["MEAN"] + list(DESCRIPTORS)
    fig, axs = plt.subplots(1, len(primary), figsize=(5.2 * len(primary), 3.6), layout="constrained", squeeze=False)
    for ax, k in zip(axs[0], primary):
        x = np.arange(len(names))
        for off, pre, col in ((-0.2, "LOCAL", SLOTS[0]), (0.2, "RAND", INK2)):
            v = [rk.get(f"{pre}_{n}_R1", {}).get(f"K{k}_rel_gain_vs_CENTER") for n in names]
            ax.bar(x + off, [np.nan if a is None else a * 100 for a in v], width=0.38, color=col,
                   label=f"{pre}_*_R1", edgecolor="white", linewidth=1)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(x, names)
        ax.set(title=f"K={k}: validation gain vs CENTER (R1)", ylabel="(CENTER − arm)/CENTER (%)",
               xlabel="context weighting")
        ax.legend(fontsize=7)
    _tag(fig, tag)
    _save(fig, path)


def examples(preds, cen_true, Y, idx, rows_meta, k, ex_rows, path: Path, tag: str):
    fig, axs = plt.subplots(len(ex_rows), 1, figsize=(9, 2.3 * len(ex_rows)), layout="constrained", squeeze=False)
    i = np.arange(cen_true.shape[1])
    for ax, (r, lab) in zip(axs[:, 0], ex_rows):
        ax.plot(i, cen_true[r], color=GRID, lw=2.2, label="full-rate reference (ORACLE, not observed)")
        for a, col, ls in (("LIN", SLOTS[0], "-"), ("CENTER", INK, "-"), ("LOCAL_MEAN_R1", SLOTS[2], "--")):
            if (a, k) in preds:
                ax.plot(i, preds[(a, k)][rows_meta[r]], color=col, ls=ls, lw=1.1, label=a)
        ax.scatter(idx, Y[r], s=18, color=SLOTS[1], zorder=4, label=f"observed samples (K={k})")
        ax.set(title=lab, xlabel="sample index", ylabel="deflection (V)")
        ax.legend(fontsize=6.5, ncol=3)
    _tag(fig, tag)
    _save(fig, path)
