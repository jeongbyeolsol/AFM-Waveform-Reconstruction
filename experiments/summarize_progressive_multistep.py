#!/usr/bin/env python
"""Summarize a v0.3 intermediate-state supervision suite (P0 / U-F / U-M / D-M arms).

Reads existing run directories only (never trains, never touches test for selection).

  python experiments/summarize_progressive_multistep.py --out <dir> \
      --run P0=results/progressive/<id> --run U-F=... --run U-M=... \
      [--reeval P0=results/progressive/<id of best_refresh2 re-evaluation> ...]

Writes <out>/arms.csv, test_summary.csv, trajectory_near2.csv, checks.json,
step_rmse_near2.png (per-step RMSE on the training path rule, refresh) and
val_curves.png (both validation criteria per epoch).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import matplotlib.pyplot as plt  # noqa: E402

from src.progressive.plots import SLOTS, _save  # noqa: E402

ARM_ORDER = ["P0", "U-F", "U-M", "D-M"]
KEYS = ["rmse_missing", "mae_missing", "pp_err_mean_abs", "d_shift_mean_abs", "d_a_mean_abs", "group_agree"]


def _pairs(items):
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        if not v:
            raise SystemExit(f"expected ARM=DIR, got {it!r}")
        out[k] = Path(v)
    return out


def _arm_color(arm, arms):
    order = [a for a in ARM_ORDER if a in arms] + [a for a in arms if a not in ARM_ORDER]
    return SLOTS[order.index(arm) % len(SLOTS)]


def _load(run: Path) -> dict:
    rs = json.loads((run / "run_summary.json").read_text())
    th = json.loads((run / "train_history.json").read_text()) if (run / "train_history.json").exists() else None
    summ = list(csv.DictReader(open(run / "eval" / "summary.csv")))
    tp = run / "eval" / "trajectory_metrics.csv"
    traj = list(csv.DictReader(open(tp))) if tp.exists() and tp.stat().st_size else []
    return dict(rs=rs, th=th, summ=summ, traj=traj)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--run", action="append", required=True, help="ARM=run_dir (trained run, best.pt evaluated)")
    ap.add_argument("--reeval", action="append", help="ARM=run_dir (re-evaluation of best_refresh2.pt)")
    a = ap.parse_args()
    runs, reevals = _pairs(a.run), _pairs(a.reeval)
    arms = [k for k in ARM_ORDER if k in runs] + [k for k in runs if k not in ARM_ORDER]
    d = {arm: _load(runs[arm]) for arm in arms}
    r2 = {arm: _load(p) for arm, p in reevals.items()}
    a.out.mkdir(parents=True, exist_ok=True)

    # ---- per-arm settings and cost
    rows = []
    for arm in arms:
        th, rs = d[arm]["th"], d[arm]["rs"]
        c = th["cost"]
        rows.append(dict(arm=arm, run_dir=str(runs[arm]), state_mode=th["state_mode"], unroll=json.dumps(th.get("unroll")),
                         best_epoch_direct=th["best_epoch"], best_val_direct=th["best_val_score"],
                         best_epoch_refresh2=(th.get("best_refresh2") or {}).get("epoch"),
                         best_val_refresh2=(th.get("best_refresh2") or {}).get("val_score"),
                         epochs=len(th["history"]), train_seconds=th["train_seconds"],
                         optimizer_updates=c["optimizer_updates"], grad_forward_calls=c["grad_forward_calls"],
                         grad_forward_rows=c["grad_forward_rows"], unroll_rows_selected=c.get("unroll_rows_selected"),
                         unroll_rows_skipped_no_path=c.get("unroll_rows_skipped_no_path"),
                         unroll_step_calls=c.get("unroll_step_calls"), unroll_step_rows=c.get("unroll_step_rows"),
                         peak_memory_bytes=th.get("peak_memory_bytes"), train_device=th.get("train_device"),
                         n_params=th["n_params"], test_subset_hash=rs["subset_hashes"]["test_eval"][:12]))
    _write(rows, a.out / "arms.csv")

    # ---- protocol checks (training data order, init, paths, budget)
    def same(vals):
        return len({json.dumps(v, sort_keys=True) for v in vals}) <= 1
    un = [arm for arm in arms if d[arm]["th"]["state_mode"] == "unrolled"]
    cost_keys = ["optimizer_updates", "unroll_rows_selected", "unroll_rows_skipped_no_path", "unroll_step_calls",
                 "unroll_step_rows", "grad_forward_calls", "grad_forward_rows"]
    checks = dict(
        split_hash_equal=same([d[x]["rs"]["split_hash"] for x in arms]),
        test_subset_hash_equal=same([d[x]["rs"]["subset_hashes"]["test_eval"] for x in arms]),
        validation_subset_hash_equal=same([d[x]["rs"]["subset_hashes"]["validation"] for x in arms]),
        init_param_hash_equal=same([d[x]["th"].get("init_param_sha256") for x in arms]),
        batch_order_equal_every_epoch=same([[h.get("batch_order_sha256") for h in d[x]["th"]["history"]] for x in arms]),
        unrolled_arms=un,
        unroll_paths_equal=same([d[x]["th"].get("unroll_paths") for x in un]),
        unroll_settings_equal_except_supervision_detach=same(
            [{k: v for k, v in (d[x]["th"].get("unroll") or {}).items() if k not in ("supervision", "detach_between_steps")}
             for x in un]),
        unroll_cost_equal={k: same([d[x]["th"]["cost"].get(k) for x in un]) for k in cost_keys},
        note=("cost equality is expected between unrolled arms (same rows/paths); P0 has no trajectory calls. "
              "Single seed, 5 epochs: convergence and seed variance are NOT established."),
    )
    (a.out / "checks.json").write_text(json.dumps(checks, indent=2))

    # ---- test summary (same evaluation subset; best.pt = direct criterion, re-eval = refresh2 criterion)
    trows = []
    for crit, src in (("direct", d), ("refresh2", r2)):
        for arm, dd in src.items():
            for r in dd["summ"]:
                if r["method"] in ("linear", "pchip") and arm != arms[0]:
                    continue
                trows.append(dict(arm=("B" if r["method"] in ("linear", "pchip") else arm),
                                  selection=("-" if r["method"] in ("linear", "pchip") else crit),
                                  pattern=r["pattern"], method=r["method"], reverse_steps=r["reverse_steps"],
                                  nfe=r["nfe"], path=r["path"], K=r["K"], heldout=r["heldout"],
                                  **{k: r.get(k) for k in KEYS}))
    _write(trows, a.out / "test_summary.csv")

    # ---- trajectory metrics on the training path rule (near2), refresh + cold
    nrows = []
    for crit, src in (("direct", d), ("refresh2", r2)):
        for arm, dd in src.items():
            for r in dd["traj"]:
                if "near2" in r["path_labels"].split("|"):
                    nrows.append(dict(arm=arm, selection=crit, **r))
    _write(nrows, a.out / "trajectory_near2.csv")
    if nrows:
        trained = set(int(k) for k in d[arms[0]]["rs"]["train_budgets"])
        _step_plot([r for r in nrows if r["selection"] == "direct" and r["method"] == "refresh"], arms,
                   a.out / "step_rmse_near2.png", trained)
    _val_plot(d, arms, a.out / "val_curves.png")
    print(json.dumps(checks, indent=2))
    print(f"wrote {a.out}")


def _write(rows, path):
    if not rows:
        path.write_text("")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _step_plot(rows, arms, path, trained):
    ks = sorted({int(r["K_obs"]) for r in rows})
    ncol = min(4, len(ks))
    nrow = -(-len(ks) // ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(2.9 * ncol + 0.6, 2.8 * nrow + 0.6), layout="constrained",
                            squeeze=False)
    for ax in axs.flat[len(ks):]:
        ax.set_visible(False)
    unit = rows[0].get("unit", "V")
    for ax, k in zip(axs.flat, ks):
        steps = None
        for arm in arms:
            rr = sorted([r for r in rows if r["arm"] == arm and int(r["K_obs"]) == k], key=lambda r: int(r["step"]))
            if not rr:
                continue
            steps = [f"{r['K_active']}" for r in rr]
            ax.plot(range(1, len(rr) + 1), [float(r["rmse_mean"]) for r in rr], color=_arm_color(arm, arms),
                    marker="o", ms=5, lw=2, label=arm)
        if steps:
            ax.set_xticks(range(1, len(steps) + 1), [f"step {i}\nK={s}" for i, s in enumerate(steps, 1)])
            ax.set_xlim(0.7, len(steps) + 0.3)
        ax.set_title(f"K_obs={k}" + ("" if k in trained else " (held-out)"))
    for row in axs:
        row[0].set_ylabel(f"RMSE on active ∩ unobserved ({unit})")
    axs[0, 0].legend(fontsize=7)
    fig.suptitle("Refresh, training path rule [K_obs, next training K, N]; test subset; best.pt (direct criterion)",
                 fontsize=9)
    _save(fig, path)


def _val_plot(d, arms, path):
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained")
    for arm in arms:
        h = d[arm]["th"]["history"]
        ep = [r["epoch"] for r in h]
        col = _arm_color(arm, arms)
        axs[0].plot(ep, [r["val_missing_rmse_norm"] for r in h], color=col, marker="o", ms=5, lw=2, label=arm)
        if all("val_refresh2_missing_rmse_norm" in r for r in h):
            axs[1].plot(ep, [r["val_refresh2_missing_rmse_norm"] for r in h], color=col, marker="o", ms=5, lw=2,
                        label=arm)
    for ax in axs:
        ax.xaxis.get_major_locator().set_params(integer=True)
    axs[0].set(title="Validation: direct missing RMSE", xlabel="Epoch", ylabel="RMSE (normalized)")
    axs[1].set(title="Validation: 2-NFE refresh missing RMSE", xlabel="Epoch")
    axs[0].legend(fontsize=7)
    _save(fig, path)


if __name__ == "__main__":
    main()
