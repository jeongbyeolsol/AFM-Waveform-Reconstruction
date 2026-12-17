#!/usr/bin/env python
"""Summarize a v0.4 SPD suite (arms P0 / S0 / S1 / S2 / S3; instruction.md v0.4 §9).

Reads existing run directories only (never trains; test data is never used for selection;
every arm is evaluated at its own validation-selected best.pt).

  python experiments/summarize_progressive_spd.py --out <dir> --mode smoke|pilot \
      --run P0=results/progressive/<id> --run S0=... --run S1=... --run S2=... --run S3=...

Writes to <out>:
  arms.csv              per-arm settings, selection, cost, alpha (init / best epoch / last)
  test_summary.csv      every evaluated row (arm, selection, pattern, method, steps, NFE, K, held-out,
                        noise draw, metrics in the data unit, cost, pseudo-value counts)
  draw_summary.csv      stochastic arms: mean / std over noise draws (noise-draw variance only,
                        NOT training-seed variance)
  primary_endpoint.csv  direct missing RMSE by K (nested, independent) + unweighted means over
                        seen K, held-out K and all K (stochastic arms: draw mean)
  paired_differences.csv per-waveform paired direct missing-RMSE differences (S0-P0, S1-S0, S2-S1,
                        S3-S2), averaged within F/B position groups, group bootstrap 95% interval
  schedule_history.csv  per epoch: loss, validation, alpha, rho, raw rho-gradient statistics
  schedule_by_K.csv     per epoch and training K: t, effective g(t), fill magnitude on the val bank
  checks.json           invariants (split / subset hashes, decoder init, batch & K order, updates,
                        matched noise banks, exact DC, checkpoint alpha, param counts, pilot
                        expectations). Exit status 1 if any invariant fails (not for lack of gain).
  *.png                 direct RMSE vs K (seen / held-out, both patterns), cross-pattern means,
                        S2/S3 per draw, schedule curve, physical feature errors, progressive and
                        exposure gap (if evaluated)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from src.progressive.plots import INK, INK2, SLOTS, _save  # noqa: E402

ARM_ORDER = ["P0", "S0", "S1", "S2", "S3"]
PAIRS = [("S0", "P0"), ("S1", "S0"), ("S2", "S1"), ("S3", "S2")]
METRICS = ["rmse_all", "mae_all", "rmse_missing", "mae_missing", "obs_max_abs", "mean_err_mean_abs",
           "pp_err_mean_abs", "d_shift_mean_abs", "d_a_mean_abs", "d_b_nm_mean_abs", "d_fit_rmse_nm_mean_abs",
           "group_agree"]
PILOT_EXPECT = dict(counts={"train": 5734, "val": 1228, "test": 1228}, norm_mean=0.12985037723794798,
                    norm_std=1.0854406967788737, optimizer_updates=445,
                    split_hash="90886218b85caa76c9534ee690c766c2a0cd7d71ceb34ef3f9770fd302a6ab95",
                    test_subset_hash="d504757b9652c1e928f18e5dbaeb4dab62a37a46e51aeca01f2d9e6c548cff51")
BOOT = 2000
BOOT_SEED = 20261217


def _pairs(items):
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        if not v:
            raise SystemExit(f"expected ARM=DIR, got {it!r}")
        out[k] = Path(v)
    return out


def fnum(x):
    if x in (None, "", "NA", "None"):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _color(arm, arms):
    order = [a for a in ARM_ORDER if a in arms] + [a for a in arms if a not in ARM_ORDER]
    return SLOTS[order.index(arm) % len(SLOTS)]


def _load(run: Path) -> dict:
    rs = json.loads((run / "run_summary.json").read_text())
    th = json.loads((run / "train_history.json").read_text())
    summ = list(csv.DictReader(open(run / "eval" / "summary.csv")))
    sj = json.loads((run / "eval" / "summary.json").read_text())
    norm = json.loads((run / "data" / "normalization.json").read_text())
    ex = run / "eval" / "exposure_diagnostic.csv"
    exposure = list(csv.DictReader(open(ex))) if ex.exists() and ex.stat().st_size else []
    prov = json.loads((run / "provenance.json").read_text()) if (run / "provenance.json").exists() else {}
    return dict(rs=rs, th=th, summ=summ, sj=sj, norm=norm, exposure=exposure, dir=run, prov=prov)


def _write(rows, path):
    if not rows:
        path.write_text("")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("NA" if v is None else v) for k, v in r.items()})


def _draw(r):
    d = r.get("noise_draw")
    return "none" if d in (None, "", "NA") else d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--run", action="append", required=True, help="ARM=run_dir (trained run, best.pt evaluated)")
    ap.add_argument("--mode", choices=["smoke", "pilot"], required=True,
                    help="pilot also checks the instruction's expected counts / hashes / normalization / updates")
    ap.add_argument("--no-paired", action="store_true", help="skip the per-waveform paired bootstrap")
    a = ap.parse_args()
    runs = _pairs(a.run)
    arms = [k for k in ARM_ORDER if k in runs] + [k for k in runs if k not in ARM_ORDER]
    d = {arm: _load(runs[arm]) for arm in arms}
    a.out.mkdir(parents=True, exist_ok=True)
    unit = d[arms[0]]["sj"].get("unit", "V")
    source = d[arms[0]]["rs"].get("data_source")
    scope = d[arms[0]]["rs"].get("evaluation_scope")

    # ---------------------------------------------------------------- arms
    rows = []
    for arm in arms:
        th, rs = d[arm]["th"], d[arm]["rs"]
        spd = th.get("spd") or {}
        enc = (rs.get("encoding") or {})
        rows.append(dict(
            arm=arm, run_dir=str(runs[arm]), data_source=source, encoding_mode=enc.get("mode", "legacy"),
            schedule=enc.get("schedule"), selection="best.pt (validation direct_missing_rmse)",
            best_epoch=th["best_epoch"], best_val_missing_rmse_norm=th["best_val_score"], epochs=len(th["history"]),
            optimizer_updates=th["cost"]["optimizer_updates"], train_seconds=th["train_seconds"],
            train_device=th.get("train_device"), peak_memory_bytes=th.get("peak_memory_bytes"), n_params=th["n_params"],
            alpha_init=(spd.get("schedule_init") or {}).get("alpha"), alpha_best_epoch=spd.get("alpha_best_epoch"),
            alpha_last=spd.get("alpha_last"),
            alpha_loaded=(rs["train"].get("spd_schedule_loaded") or {}).get("alpha"),
            train_noise_seed=spd.get("train_noise_seed"), init_decoder_sha256=th.get("init_decoder_sha256"),
            test_subset_hash=rs["subset_hashes"]["test_eval"], n_test_waveforms=d[arm]["sj"]["n_test_waveforms"],
            eval_seconds_total=sum(fnum(r["seconds_total"]) or 0 for r in d[arm]["summ"]),
            commit=d[arm]["prov"].get("commit"), dirty=d[arm]["prov"].get("dirty")))
    _write(rows, a.out / "arms.csv")

    # ---------------------------------------------------------------- test summary
    trows = []
    for arm in arms:
        for r in d[arm]["summ"]:
            base = r["method"] in ("linear", "pchip")
            if base and arm != arms[0]:
                continue
            trows.append(dict(arm=("B" if base else arm), selection=("-" if base else "best.pt"),
                              pattern=r["pattern"], method=r["method"], reverse_steps=r["reverse_steps"], nfe=r["nfe"],
                              path=r["path"], K=int(r["K"]), heldout=r["heldout"] == "True",
                              draw=_draw(r), unit=unit, n_waveforms=r["n_waveforms"],
                              **{k: fnum(r.get(k)) for k in METRICS},
                              ms_per_waveform=fnum(r.get("ms_per_waveform")),
                              pseudo_generated=r.get("pseudo_generated"), pseudo_floored=r.get("pseudo_floored"),
                              pseudo_above_range=r.get("pseudo_above_range"), pseudo_by_step=r.get("pseudo_by_step")))
    _write(trows, a.out / "test_summary.csv")

    # draw mean / std (stochastic arms)
    grp = defaultdict(list)
    for r in trows:
        if r["draw"] != "none":
            grp[(r["arm"], r["pattern"], r["method"], r["reverse_steps"], r["K"])].append(r)
    drows = []
    for (arm, pat, meth, steps, k), rr in sorted(grp.items(), key=lambda x: (x[0][0], x[0][1], x[0][2], str(x[0][3]), x[0][4])):
        out = dict(arm=arm, pattern=pat, method=meth, reverse_steps=steps, K=k, heldout=rr[0]["heldout"],
                   draws=" ".join(str(r["draw"]) for r in rr), n_draws=len(rr), unit=unit)
        for m in ("rmse_missing", "rmse_all", "mae_missing", "pp_err_mean_abs"):
            v = [r[m] for r in rr if r[m] is not None]
            out[m + "_mean"] = float(np.mean(v)) if v else None
            out[m + "_std"] = float(np.std(v, ddof=1)) if len(v) > 1 else None
        drows.append(out)
    _write(drows, a.out / "draw_summary.csv")

    # ---------------------------------------------------------------- primary endpoint
    def direct_by_k(arm, pat):
        """{K: (rmse_missing averaged over draws, heldout)} for the arm's direct rows."""
        acc = defaultdict(list)
        ho = {}
        for r in trows:
            if r["arm"] == arm and r["pattern"] == pat and r["method"] == "direct" and r["rmse_missing"] is not None:
                acc[r["K"]].append(r["rmse_missing"])
                ho[r["K"]] = r["heldout"]
        return {k: (float(np.mean(v)), ho[k], len(v)) for k, v in acc.items()}

    def base_by_k(meth, pat):
        return {r["K"]: (r["rmse_missing"], r["heldout"], 1) for r in trows
                if r["arm"] == "B" and r["method"] == meth and r["pattern"] == pat and r["rmse_missing"] is not None}

    pats = list(dict.fromkeys(r["pattern"] for r in trows))
    prows = []
    for pat in pats:
        for name, tab in [(arm, direct_by_k(arm, pat)) for arm in arms] + \
                         [(f"B:{m}", base_by_k(m, pat)) for m in ("linear", "pchip")]:
            if not tab:
                continue
            seen = [v for v, h, _ in tab.values() if not h]
            held = [v for v, h, _ in tab.values() if h]
            row = dict(arm=name, pattern=pat, metric=f"direct missing RMSE ({unit})",
                       draws_averaged=max(n for _, _, n in tab.values()))
            for k in sorted(tab):
                row[f"K{k}{'_heldout' if tab[k][1] else ''}"] = tab[k][0]
            row.update(mean_seen=float(np.mean(seen)) if seen else None, mean_heldout=float(np.mean(held)) if held else None,
                       mean_all=float(np.mean(seen + held)) if seen + held else None)
            prows.append(row)
    _write(prows, a.out / "primary_endpoint.csv")

    # ---------------------------------------------------------------- paired differences (group bootstrap)
    paired = [] if a.no_paired else _paired(d, arms, unit)
    _write(paired, a.out / "paired_differences.csv")

    # ---------------------------------------------------------------- schedule history / by K
    srows, krows = [], []
    for arm in arms:
        th = d[arm]["th"]
        for h in th["history"]:
            s = h.get("spd") or {}
            g = s.get("rho_grad") or {}
            sch = s.get("schedule") or {}
            srows.append(dict(arm=arm, epoch=h["epoch"], selected=(h["epoch"] == th["best_epoch"]),
                              train_loss=h["train_loss"], val_missing_rmse_norm=h["val_missing_rmse_norm"],
                              alpha=sch.get("alpha"), rho=sch.get("rho"), rho_grad_n=g.get("n"),
                              rho_grad_nonzero_frac=g.get("nonzero_frac"), rho_grad_mean=g.get("mean"),
                              rho_grad_mean_abs=g.get("mean_abs"), rho_grad_rms=g.get("rms"),
                              rho_grad_max_abs=g.get("max_abs"), rho_grad_nonfinite=g.get("nonfinite"),
                              train_noise_sha256=s.get("train_noise_sha256"), batch_order_sha256=h["batch_order_sha256"]))
            for k, gv in (s.get("g_by_K") or {}).items():
                f = (s.get("fill_abs_val_bank_by_K") or {}).get(k) or {}
                krows.append(dict(arm=arm, epoch=h["epoch"], selected=(h["epoch"] == th["best_epoch"]), K=int(k),
                                  t=_t(int(k), s["g_by_K"]), g=gv, fill_abs_mean=f.get("mean"), fill_abs_std=f.get("std"),
                                  fill_abs_min=f.get("min"), fill_abs_max=f.get("max"),
                                  note=("val bank (draw 0)" if d[arm]["th"]["spd"]["encoding"]["mode"] == "negative_noise"
                                        else "constant fill (eps = 1)")))
    _write(srows, a.out / "schedule_history.csv")
    _write(krows, a.out / "schedule_by_K.csv")

    # ---------------------------------------------------------------- checks
    checks, ok = _checks(d, arms, trows, a.mode)
    (a.out / "checks.json").write_text(json.dumps(checks, indent=2))

    # ---------------------------------------------------------------- plots
    tag = f"{'SYNTHETIC — ' if source == 'synthetic' else ''}{a.mode}; {scope}"
    _plot_rmse_vs_k(trows, arms, pats, unit, a.out / "direct_rmse_vs_K.png", tag)
    _plot_cross_pattern(prows, arms, pats, unit, a.out / "cross_pattern_mean_rmse.png", tag)
    _plot_draws(trows, arms, unit, a.out / "s2_s3_per_draw.png", tag)
    _plot_schedule(d, arms, a.out / "schedule_curve.png", tag)
    _plot_physical(trows, arms, pats[0] if pats else None, a.out / "physical_errors.png", tag)
    _plot_progressive(trows, arms, unit, a.out / "progressive_nfe.png", tag)
    _plot_exposure(d, arms, unit, a.out / "exposure_gap.png", tag)
    print(json.dumps(checks, indent=2))
    print(f"wrote {a.out}")
    if not ok:
        print("INVARIANT CHECK FAILED (see checks.json)", file=sys.stderr)
        sys.exit(1)


def _t(k, g_by_k):
    """t(K) = log(N/K)/log(N/K_min); N and K_min = largest / smallest logged schedule budget."""
    ks = [int(x) for x in g_by_k]
    n, kmin = max(ks), min(ks)
    return math.log(n / k) / math.log(n / kmin)


# ---------------------------------------------------------------------------
def _paired(d, arms, unit):
    """Per-waveform direct missing RMSE, nested + independent, averaged over noise draws per
    waveform, differenced between arms, averaged within (file, block) F/B groups, bootstrapped
    over groups (percentile 95%)."""
    per = {}
    for arm in arms:
        p = d[arm]["dir"] / "eval" / "per_waveform_metrics.csv"
        if not p.exists():
            continue
        acc = defaultdict(list)
        with open(p) as fp:
            for r in csv.DictReader(fp):
                if r["method"] != "direct":
                    continue
                v = fnum(r["rmse_missing"])
                if v is not None:
                    acc[(r["pattern"], int(r["K"]), r["file"], r["block"], r["segment"])].append(v)
        per[arm] = {k: float(np.mean(v)) for k, v in acc.items()}
    rng = np.random.default_rng(BOOT_SEED)
    out = []
    for a1, a0 in PAIRS:
        if a1 not in per or a0 not in per:
            continue
        keys = sorted(set(per[a1]) & set(per[a0]))
        by = defaultdict(lambda: defaultdict(list))
        for (pat, k, f, b, s) in keys:
            by[(pat, k)][(f, b)].append(per[a1][(pat, k, f, b, s)] - per[a0][(pat, k, f, b, s)])
        for (pat, k), groups in sorted(by.items()):
            gm = np.array([np.mean(v) for v in groups.values()])
            idx = rng.integers(0, len(gm), size=(BOOT, len(gm)))
            bm = gm[idx].mean(axis=1)
            out.append(dict(comparison=f"{a1}-{a0}", pattern=pat, K=k, n_groups=len(gm),
                            n_waveforms=sum(len(v) for v in groups.values()), mean_diff=float(gm.mean()),
                            ci95_lo=float(np.quantile(bm, 0.025)), ci95_hi=float(np.quantile(bm, 0.975)),
                            frac_groups_better=float(np.mean(gm < 0)), unit=unit,
                            note=("direct per-waveform missing RMSE; stochastic arms averaged over draws per waveform; "
                                  "group = (file, block) F/B position; single training seed (exploratory)")))
    return out


def _same(vals):
    return len({json.dumps(v, sort_keys=True) for v in vals}) <= 1


def _checks(d, arms, trows, mode):
    th = {a: d[a]["th"] for a in arms}
    rs = {a: d[a]["rs"] for a in arms}
    spd = {a: (th[a].get("spd") or {}) for a in arms}
    noise = [a for a in arms if (spd[a].get("encoding") or {}).get("mode") == "negative_noise"]
    det_spd = [a for a in arms if spd[a] and a not in noise]
    c = dict(
        split_hash_equal=_same([rs[a]["split_hash"] for a in arms]),
        test_subset_hash_equal=_same([rs[a]["subset_hashes"]["test_eval"] for a in arms]),
        validation_subset_hash_equal=_same([rs[a]["subset_hashes"]["validation"] for a in arms]),
        counts_equal=_same([rs[a]["counts"] for a in arms]),
        normalization_equal=_same([d[a]["norm"] for a in arms]),
        train_budgets_equal=_same([rs[a]["train_budgets"] for a in arms]),
        init_decoder_hash_equal=_same([th[a].get("init_decoder_sha256") for a in arms]),
        batch_order_equal_every_epoch=_same([[h["batch_order_sha256"] for h in th[a]["history"]] for a in arms]),
        optimizer_updates_equal=_same([th[a]["cost"]["optimizer_updates"] for a in arms]),
        teacher_forced_only=all(th[a]["state_mode"] == "teacher_forced" for a in arms),
        n_test_waveforms_equal=_same([d[a]["sj"]["n_test_waveforms"] for a in arms]),
        noise_arms=noise,
        train_noise_matched=_same([spd[a].get("train_noise_sha256_by_epoch") for a in noise]) if noise else None,
        val_noise_bank_matched=_same([spd[a].get("val_eps_sha256") for a in noise]) if noise else None,
        eval_noise_bank_matched=_same([(d[a]["sj"].get("spd") or {}).get("eval_bank_sha256") for a in noise])
        if noise else None,
        eval_draws_equal=_same([(d[a]["sj"].get("spd") or {}).get("noise_draws") for a in noise]) if noise else None,
        deterministic_arms_draw_nothing=all(spd[a].get("train_noise_sha256_by_epoch") in (None, [None] * len(th[a]["history"]))
                                            for a in det_spd),
        hard_dc_exact=all((r["obs_max_abs"] or 0.0) == 0.0 for r in trows),
        metrics_finite=all(r["rmse_all"] is not None for r in trows),
    )
    pc = {a: th[a]["n_params"] for a in arms}
    if "P0" in pc:
        c["param_counts"] = pc
        c["param_counts_consistent"] = all(pc[a] == pc["P0"] + (1 if spd[a].get("learnable") else 0) for a in arms)
    ck = {}
    for a in arms:
        if spd[a].get("learnable"):
            loaded = (rs[a]["train"].get("spd_schedule_loaded") or {}).get("alpha")
            ck[a] = dict(alpha_init=(spd[a].get("schedule_init") or {}).get("alpha"),
                         alpha_best_epoch=spd[a].get("alpha_best_epoch"), alpha_last=spd[a].get("alpha_last"),
                         alpha_loaded_for_eval=loaded,
                         best_equals_loaded=(loaded is not None and abs(loaded - spd[a]["alpha_best_epoch"]) < 1e-6),
                         schedule_moved=abs(spd[a]["alpha_best_epoch"] - spd[a]["schedule_init"]["alpha"]) > 1e-6)
    c["learned_schedule"] = ck
    c["learned_alpha_checkpoint_consistent"] = all(v["best_equals_loaded"] for v in ck.values())
    c["best_epoch_is_min_validation"] = all(
        th[a]["best_epoch"] == 1 + int(np.argmin([h["val_missing_rmse_norm"] for h in th[a]["history"]])) for a in arms)
    if mode == "pilot":
        e = PILOT_EXPECT
        cnt = {s: rs[arms[0]]["counts"][s]["waveforms"] for s in ("train", "val", "test")}
        nm = d[arms[0]]["norm"]
        c["pilot_expectations"] = dict(
            counts=cnt, counts_ok=cnt == e["counts"],
            split_hash_ok=rs[arms[0]]["split_hash"] == e["split_hash"],
            test_subset_hash_ok=rs[arms[0]]["subset_hashes"]["test_eval"] == e["test_subset_hash"],
            norm_ok=abs(nm["mean"] - e["norm_mean"]) < 1e-9 and abs(nm["std"] - e["norm_std"]) < 1e-9,
            optimizer_updates_ok=all(th[a]["cost"]["optimizer_updates"] == e["optimizer_updates"] for a in arms))
    flags = [v for k, v in c.items() if isinstance(v, bool) and k != "teacher_forced_only"] + [c["teacher_forced_only"]]
    if mode == "pilot":
        flags += [v for k, v in c["pilot_expectations"].items() if k.endswith("_ok")]
    c["schedule_note"] = ("; ".join(f"{a}: alpha {'MOVED' if v['schedule_moved'] else 'DID NOT MOVE'} "
                                    f"(init {v['alpha_init']:.6f} -> best-epoch {v['alpha_best_epoch']:.6f}, "
                                    f"last {v['alpha_last']:.6f})" for a, v in ck.items()) or None)
    c["all_invariants_pass"] = all(f is True for f in flags if f is not None)
    c["note"] = ("Invariant checks only; a lack of improvement is not a failure. Single training seed: noise-draw "
                 "spread is not training-seed variance. Exploratory / in-file evaluation.")
    return c, c["all_invariants_pass"]


# ---------------------------------------------------------------------------
def _direct_series(trows, arm, pat):
    acc = defaultdict(list)
    ho = {}
    for r in trows:
        if r["arm"] == arm and r["pattern"] == pat and r["method"] == "direct" and r["rmse_missing"] is not None:
            acc[r["K"]].append(r["rmse_missing"])
            ho[r["K"]] = r["heldout"]
    ks = sorted(acc)
    return ks, [float(np.mean(acc[k])) for k in ks], [float(np.std(acc[k], ddof=1)) if len(acc[k]) > 1 else 0.0
                                                       for k in ks], [ho[k] for k in ks]


def _plot_rmse_vs_k(trows, arms, pats, unit, path, tag):
    fig, axs = plt.subplots(1, len(pats), figsize=(4.6 * len(pats) + 0.4, 3.6), layout="constrained", squeeze=False)
    for ax, pat in zip(axs[0], pats):
        for meth, ls in (("linear", "--"), ("pchip", ":")):
            rr = sorted([r for r in trows if r["arm"] == "B" and r["method"] == meth and r["pattern"] == pat
                         and r["rmse_missing"] is not None], key=lambda r: r["K"])
            if rr:
                ax.plot([r["K"] for r in rr], [r["rmse_missing"] for r in rr], color=INK2, ls=ls, lw=1.1, label=meth)
        for arm in arms:
            ks, mu, sd, ho = _direct_series(trows, arm, pat)
            if not ks:
                continue
            col = _color(arm, arms)
            ax.errorbar(ks, mu, yerr=sd, color=col, lw=1.4, capsize=2, label=arm)
            ax.scatter([k for k, h in zip(ks, ho) if not h], [m for m, h in zip(mu, ho) if not h], color=col, s=22, zorder=3)
            ax.scatter([k for k, h in zip(ks, ho) if h], [m for m, h in zip(mu, ho) if h], facecolors="white",
                       edgecolors=col, s=30, linewidths=1.2, zorder=3)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set(xlabel="Observed budget K (log2)", ylabel=f"Direct missing RMSE ({unit})", title=pat)
    axs[0][0].legend(fontsize=7, ncol=2)
    fig.suptitle(f"Direct reconstruction — filled: seen K, open: held-out K; bars: noise-draw std. [{tag}]", fontsize=8.5)
    _save(fig, path)


def _plot_cross_pattern(prows, arms, pats, unit, path, tag):
    names = [a for a in arms] + ["B:linear", "B:pchip"]
    fig, axs = plt.subplots(1, 3, figsize=(10, 0.35 * len(names) + 1.6), layout="constrained", sharey=True)
    for ax, key, lab in zip(axs, ("mean_seen", "mean_heldout", "mean_all"), ("seen K", "held-out K", "all K")):
        for j, pat in enumerate(pats):
            xs, ys = [], []
            for i, nm in enumerate(names):
                r = next((p for p in prows if p["arm"] == nm and p["pattern"] == pat), None)
                if r and r.get(key) is not None:
                    xs.append(r[key])
                    ys.append(i)
            ax.scatter(xs, ys, marker="o" if j == 0 else "s", s=28, color=SLOTS[j], label=pat)
        ax.set_yticks(range(len(names)), names)
        ax.invert_yaxis()
        ax.set(xlabel=f"Unweighted mean direct missing RMSE ({unit})", title=lab)
    axs[0].legend(fontsize=7)
    fig.suptitle(f"Cross-pattern aggregate (descriptive) [{tag}]", fontsize=8.5)
    _save(fig, path)


def _plot_draws(trows, arms, unit, path, tag):
    noise = [a for a in arms if any(r["arm"] == a and r["draw"] != "none" for r in trows)]
    if not noise:
        return
    pat = next(r["pattern"] for r in trows if r["arm"] in noise)
    ks = sorted({r["K"] for r in trows if r["arm"] in noise and r["method"] == "direct" and r["pattern"] == pat})
    fig, ax = plt.subplots(figsize=(7.5, 3.4), layout="constrained")
    w = 0.35
    for j, arm in enumerate(noise):
        col = _color(arm, arms)
        for i, k in enumerate(ks):
            rr = [r for r in trows if r["arm"] == arm and r["K"] == k and r["method"] == "direct" and r["pattern"] == pat]
            ys = [r["rmse_missing"] for r in rr]
            ax.scatter([i + (j - (len(noise) - 1) / 2) * w] * len(ys), ys, color=col, s=18,
                       label=arm if i == 0 else None)
    ax.set_xticks(range(len(ks)), [f"K={k}" for k in ks])
    ax.set_yscale("log")
    ax.set(ylabel=f"Direct missing RMSE ({unit})", title=f"{pat}: one point per evaluation noise draw")
    ax.legend(fontsize=7)
    fig.suptitle(f"Stochastic arms per draw (draw spread != training-seed variance) [{tag}]", fontsize=8.5)
    _save(fig, path)


def _plot_schedule(d, arms, path, tag):
    sp = {a: d[a]["th"].get("spd") for a in arms if d[a]["th"].get("spd")
          and d[a]["th"]["spd"]["encoding"].get("schedule") in ("fixed", "learned_power")}
    if not sp:
        return
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
    t = np.linspace(0, 1, 201)
    axs[0].plot(t, t, color=INK2, lw=1.1, ls="--", zorder=5, label="fixed g = t (S1, S2)")
    for a, s in sp.items():
        if s.get("learnable"):
            ab = s["alpha_best_epoch"]
            axs[0].plot(t, t ** ab, color=_color(a, arms), lw=1.6, label=f"{a} learned g = t^{ab:.4f} (best epoch)")
            ep = list(range(0, len(s["alpha_by_epoch"]) + 1))
            axs[1].plot(ep, [s["schedule_init"]["alpha"]] + s["alpha_by_epoch"], color=_color(a, arms), marker="o",
                        label=a)
            be = d[a]["th"]["best_epoch"]
            axs[1].scatter([be], [ab], s=80, facecolors="none", edgecolors=INK, linewidths=1.0, zorder=4,
                           label="selected epoch")
    axs[0].set(xlabel="t(K) = log(N/K)/log(N/K_min)", ylabel="Fill amplitude g(t) (encoded units)",
               title="Negative-fill amplitude schedule")
    axs[1].axhline(1.0, color=INK2, lw=0.8, ls=":")
    axs[1].set(xlabel="Epoch (0 = initialization)", ylabel="alpha", title="Learned exponent per epoch")
    axs[1].xaxis.set_major_locator(MaxNLocator(integer=True))
    axs[0].legend(fontsize=7)
    if axs[1].lines:
        axs[1].legend(fontsize=7)
    fig.suptitle(f"[{tag}]", fontsize=8.5)
    _save(fig, path)


def _plot_physical(trows, arms, pat, path, tag):
    if pat is None:
        return
    mets = [("pp_err_mean_abs", "Peak-to-peak |error| (V)"), ("d_shift_mean_abs", "Shift |error| (samples)"),
            ("d_a_mean_abs", "Amplitude-fit |error|"), ("d_b_nm_mean_abs", "Offset-fit |error| (nm)")]
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.2), layout="constrained")
    for ax, (m, lab) in zip(axs, mets):
        for arm in ["B:linear", "B:pchip"] + arms:
            if arm.startswith("B:"):
                rr = [r for r in trows if r["arm"] == "B" and r["method"] == arm[2:] and r["pattern"] == pat]
            else:
                rr = [r for r in trows if r["arm"] == arm and r["method"] == "direct" and r["pattern"] == pat]
            acc = defaultdict(list)
            for r in rr:
                if r[m] is not None:
                    acc[r["K"]].append(r[m])
            ks = sorted(acc)
            if not ks:
                continue
            col = INK2 if arm.startswith("B:") else _color(arm, arms)
            ax.plot(ks, [np.mean(acc[k]) for k in ks], color=col, ls=("--" if arm == "B:linear" else ":" if
                                                                     arm == "B:pchip" else "-"),
                    marker=None if arm.startswith("B:") else "o", ms=3.5, label=arm.replace("B:", ""))
        ax.set_xscale("log", base=2)
        ax.set(xlabel="K (log2)", ylabel=lab)
    axs[0].legend(fontsize=7, ncol=2)
    fig.suptitle(f"Physical feature errors vs reference fits (proxies, not material labels), {pat} direct [{tag}]",
                 fontsize=8.5)
    _save(fig, path)


def _plot_progressive(trows, arms, unit, path, tag):
    prog = [r for r in trows if r["method"] in ("cold", "refresh") and r["rmse_missing"] is not None]
    if not prog:
        return
    ks = sorted({r["K"] for r in prog})[:4]
    fig, axs = plt.subplots(2, len(ks), figsize=(3.0 * len(ks) + 0.5, 5.6), layout="constrained", squeeze=False)
    for row, meth in enumerate(("refresh", "cold")):
        for ax, k in zip(axs[row], ks):
            for arm in arms:
                acc = defaultdict(list)
                for r in prog:
                    if r["arm"] == arm and r["method"] == meth and r["K"] == k:
                        acc[(int(r["nfe"]), str(r["reverse_steps"]))].append(r["rmse_missing"])
                dr = [r["rmse_missing"] for r in trows if r["arm"] == arm and r["method"] == "direct"
                      and r["K"] == k and r["pattern"] == prog[0]["pattern"] and r["rmse_missing"] is not None]
                pts = sorted((nfe, float(np.mean(v))) for (nfe, _), v in acc.items())
                if dr:
                    pts = [(1, float(np.mean(dr)))] + pts
                if pts:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=_color(arm, arms), marker="o", ms=3,
                            label=arm)
            ax.set(title=f"{meth}, K={k}", xlabel="NFE (1 = direct)")
        axs[row][0].set_ylabel(f"Missing RMSE ({unit})")
    axs[0][0].legend(fontsize=7)
    fig.suptitle(f"Progressive reverse (draw mean; same eps at every step) [{tag}]", fontsize=8.5)
    _save(fig, path)


def _plot_exposure(d, arms, unit, path, tag):
    have = [a for a in arms if d[a]["exposure"]]
    if not have:
        return
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.3), layout="constrained", sharey=True)
    for ax, meth in zip(axs, ("refresh", "cold")):
        for arm in have:
            acc = defaultdict(list)
            for r in d[arm]["exposure"]:
                if r["method"] == meth:
                    acc[int(r["K_obs"])].append(float(r["gap_V"]))
            ks = sorted(acc)
            ax.plot(ks, [np.mean(acc[k]) for k in ks], color=_color(arm, arms), marker="o", ms=3, label=arm)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xscale("log", base=2)
        ax.set(title=f"{meth}: mean exposure gap over steps", xlabel="K_obs (log2)")
    axs[0].set_ylabel(f"State - teacher-forced missing RMSE ({unit})")
    axs[0].legend(fontsize=7)
    fig.suptitle(f"Exposure diagnostic (first noise draw; diagnostic subset) [{tag}]", fontsize=8.5)
    _save(fig, path)


if __name__ == "__main__":
    main()
