#!/usr/bin/env python
"""Summaries for the v0.4.1 SPD extended-training / amplitude suite (instruction.md v0.4.1 §4, §6).

Reads existing run directories only. Three sub-commands, used in this order by
scripts/run_progressive_spd_extended.sh:

  train     validation-only summary of train-only runs (no test metric is read or required)
            python experiments/summarize_progressive_spd_extended.py train --out <dir> --mode smoke|pilot \
                --epochs E --run P0=results/progressive/<id> ... [--reference P0=<v0.4 run dir> ...]
  lock      freeze selection_manifest.json BEFORE any test evaluation (best.pt of every listed
            train run: path, sha256, epoch, validation score, config; validation ranking; with
            --progressive also the arms for the optional reverse evaluation: P0 + the SPD arm
            with the lowest validation score)
            ... lock --out <dir> --run ARM=<train run> ... [--progressive] [--source-hash H]
  evaluate  test summary of --checkpoint evaluation runs; every run must have loaded exactly the
            manifest checkpoint (path + sha256)
            ... evaluate --out <dir> --manifest <selection_manifest.json> --eval ARM=<eval run> ... \
                [--prog ARM=<progressive eval run> ...]

Every sub-command writes checks.json and exits 1 if an invariant fails (never for a lack of
improvement). Validation values are NORMALIZED units (train-only affine), test values are V;
the two are never mixed in one table or figure.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from src.progressive.plots import INK, INK2, SLOTS, _save  # noqa: E402

_spec = importlib.util.spec_from_file_location("summarize_progressive_spd", REPO / "experiments" /
                                               "summarize_progressive_spd.py")
V04 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V04)
fnum, _write, _draw, _same = V04.fnum, V04._write, V04._draw, V04._same

CORE = ["P0", "S0", "S1", "S2", "S3", "A01", "A025"]
OPTIONAL = ["F05", "F2", "L10"]
ARM_ORDER = CORE + OPTIONAL
# expected effective configuration per arm label (checked against what each run actually used)
SPECS = {
    "P0": dict(mode="legacy", schedule_lr=None),
    "S0": dict(mode="positive_zero", schedule_lr=None),
    "S1": dict(mode="negative_constant", schedule="fixed", amplitude=1.0, schedule_lr=None),
    "S2": dict(mode="negative_noise", schedule="fixed", amplitude=1.0, schedule_lr=None),
    "S3": dict(mode="negative_noise", schedule="learned_power", amplitude=1.0, alpha_init=1.0, schedule_lr=None),
    "A01": dict(mode="negative_noise", schedule="fixed", amplitude=0.1, schedule_lr=None),
    "A025": dict(mode="negative_noise", schedule="fixed", amplitude=0.25, schedule_lr=None),
    "F05": dict(mode="negative_noise", schedule="fixed_power", alpha_fixed=0.5, amplitude=1.0, schedule_lr=None),
    "F2": dict(mode="negative_noise", schedule="fixed_power", alpha_fixed=2.0, amplitude=1.0, schedule_lr=None),
    "L10": dict(mode="negative_noise", schedule="learned_power", amplitude=1.0, alpha_init=1.0, schedule_lr=0.01),
}
# comparator for the >= 1 % validation heuristic and planned paired test comparisons (arm - reference)
COMPARATOR = {"S0": "P0", "S1": "P0", "S2": "P0", "S3": "P0", "A01": "S2", "A025": "S2", "F05": "S2", "F2": "S2",
              "L10": "S3"}
PLANNED_PAIRS = [("S0", "P0"), ("S1", "P0"), ("S2", "P0"), ("S3", "P0"), ("S1", "S0"), ("S2", "S1"), ("S3", "S2"),
                 ("A01", "S2"), ("A025", "S2"), ("F05", "S2"), ("F2", "S2"), ("L10", "S3")]
# fixed colours per entity (8 validated slots); F2 / L10 reuse a family colour with a dashed line
STYLE = {"P0": (SLOTS[0], "-", "o"), "S0": (SLOTS[1], "-", "s"), "S1": (SLOTS[2], "-", "D"), "S2": (SLOTS[3], "-", "o"),
         "S3": (SLOTS[4], "-", "v"), "A01": (SLOTS[5], "-", "^"), "A025": (SLOTS[6], "-", "<"),
         "F05": (SLOTS[7], "-", ">"), "F2": (SLOTS[7], "--", "x"), "L10": (SLOTS[4], "--", "P")}
PANELS = [("core: P0 / S0-S3", ["P0", "S0", "S1", "S2", "S3"]), ("amplitude: lambda 1 / 0.25 / 0.1", ["S2", "A025", "A01"]),
          ("schedule (optional)", ["S2", "S3", "F05", "F2", "L10"])]
PILOT = dict(counts={"train": 5734, "val": 1228, "test": 1228}, norm_mean=0.12985037723794798,
             norm_std=1.0854406967788737, norm_n_values=3509208, updates_per_epoch=89,
             split_hash="90886218b85caa76c9534ee690c766c2a0cd7d71ceb34ef3f9770fd302a6ab95",
             test_subset_hash="d504757b9652c1e928f18e5dbaeb4dab62a37a46e51aeca01f2d9e6c548cff51",
             val_subset_hash="758894ed4b2bd80790c496209f7a157f7bf4fa5fabcbfe4d3fa2fef339cd0623",
             decoder_init_hash="7faf00c7c58596f9652cc382149f5ea267fce472b7f02985f4ca37c9db372005",
             train_noise_seed=104771, val_noise_seed_base=155963, eval_noise_seed_base=130405)
PREFIX_TOL = 1e-6          # normalized validation RMSE / alpha tolerance of the v0.4 prefix reproduction
HEURISTIC = 0.01           # >= 1 % relative validation improvement: pre-set exploratory heuristic, not a test


def style(arm):
    return STYLE.get(arm, (INK2, ":", "o"))


def _pairs(items):
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        if not v:
            raise SystemExit(f"expected ARM=DIR, got {it!r}")
        if k in out:
            raise SystemExit(f"duplicate arm label {k!r}")
        out[k] = Path(v)
    return out


def _order(arms):
    return [a for a in ARM_ORDER if a in arms] + [a for a in arms if a not in ARM_ORDER]


def _json(p):
    return json.loads(Path(p).read_text())


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _yaml(p):
    import yaml
    return yaml.safe_load(Path(p).read_text())


def load_train(run: Path) -> dict:
    """A train-only (or trained+evaluated) run directory."""
    d = dict(dir=run, rs=_json(run / "run_summary.json"))
    th = run / "train_history.json"
    d["th"] = _json(th) if th.exists() else None
    pr = run / "train_progress.json"
    d["progress"] = _json(pr) if pr.exists() else None
    d["norm"] = _json(run / "data" / "normalization.json")
    d["prov"] = _json(run / "provenance.json") if (run / "provenance.json").exists() else {}
    d["cfg"] = _yaml(run / "resolved_config.yaml")["config"]
    return d


def effective_config(d) -> dict:
    """What the run actually used: resolved encoding + schedule lr + epochs."""
    enc = dict((d["rs"].get("model") or {}).get("cfg", {}).get("input_encoding") or dict(mode="legacy"))
    th = d["th"] or {}
    out = dict(mode=enc.get("mode", "legacy"), schedule=enc.get("schedule"), amplitude=enc.get("amplitude"),
               alpha_fixed=enc.get("alpha_fixed"), alpha_init=enc.get("alpha_init"),
               schedule_lr=th.get("schedule_lr"), epochs=int(d["cfg"]["train"]["epochs"]),
               lr=float(d["cfg"]["train"]["lr"]), batch_size=int(d["cfg"]["train"]["batch_size"]))
    if out["mode"] in ("negative_constant", "negative_noise") and out["amplitude"] is None:
        out["amplitude"] = 1.0                          # v0.4 description (canonical 1.0)
    return out


def spec_ok(arm, eff) -> bool | None:
    spec = SPECS.get(arm)
    if spec is None:
        return None
    return all((eff.get(k) == v) if not isinstance(v, float) else (eff.get(k) is not None and abs(eff[k] - v) < 1e-12)
               for k, v in spec.items())


# ---------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------
def cmd_train(a):
    runs = _pairs(a.run)
    arms = _order(list(runs))
    d = {arm: load_train(runs[arm]) for arm in arms}
    refs = {k: load_train(v) for k, v in _pairs(a.reference).items()}
    a.out.mkdir(parents=True, exist_ok=True)
    rows, mrows, hrows, srows = [], [], [], []
    for arm in arms:
        dd, th = d[arm], d[arm]["th"]
        eff = effective_config(dd)
        if th is None:
            rows.append(dict(arm=arm, run_dir=str(runs[arm]), status=(dd["progress"] or {}).get("status", "missing")))
            continue
        spd = th.get("spd") or {}
        hist = th["history"]
        rows.append(dict(
            arm=arm, run_dir=str(runs[arm]), status=(dd["progress"] or {}).get("status"), **eff,
            epochs_done=len(hist), best_epoch=th["best_epoch"], best_val_missing_rmse_norm=th["best_val_score"],
            exact_last_val=hist[-1]["val_missing_rmse_norm"], best_is_last_epoch=th["best_epoch"] == len(hist),
            optimizer_updates=th["cost"]["optimizer_updates"], batches_per_epoch=" ".join(str(h["batches"]) for h in hist[:1]),
            train_seconds=th["train_seconds"], peak_memory_bytes=th.get("peak_memory_bytes"),
            train_device=th.get("train_device"), n_params=th["n_params"],
            alpha_at_init=(spd.get("schedule_init") or {}).get("alpha"), alpha_best_epoch=spd.get("alpha_best_epoch"),
            alpha_last=spd.get("alpha_last"), seed=dd["cfg"]["seed"], init_decoder_sha256=th.get("init_decoder_sha256"),
            selection="best.pt = argmin over epochs of mean_K(pooled direct+DC missing RMSE, normalized), training K",
            evaluation_performed=dd["rs"].get("evaluation_performed"), commit=dd["prov"].get("commit"),
            dirty=dd["prov"].get("dirty")))
        for m in th.get("milestones") or []:
            mrows.append(dict(arm=arm, epoch_limit=m["epoch"], exact_val_score=m["exact_val_score"],
                              best_through_epoch=m["best_through_epoch"], best_through_val_score=m["best_through_val_score"],
                              exact_alpha=m["exact_alpha"], best_through_alpha=m["best_through_alpha"],
                              exact_sha256=m["exact_sha256"], best_through_sha256=m["best_through_sha256"],
                              exact_checkpoint=m["exact_checkpoint"], best_through_checkpoint=m["best_through_checkpoint"],
                              **{f"exact_val_K{k}": v for k, v in m["exact_val_per_budget"].items()},
                              **{f"best_through_val_K{k}": v for k, v in m["best_through_val_per_budget"].items()}))
        best_so_far = math.inf
        for h in hist:
            best_so_far = min(best_so_far, h["val_missing_rmse_norm"])
            s = h.get("spd") or {}
            g = s.get("rho_grad") or {}
            hrows.append(dict(arm=arm, epoch=h["epoch"], batches=h["batches"], train_loss=h["train_loss"],
                              val_mean=h["val_missing_rmse_norm"], best_so_far=best_so_far,
                              **{f"val_K{k}": v for k, v in h["val_per_budget"].items()},
                              alpha=(s.get("schedule") or {}).get("alpha"), rho=(s.get("schedule") or {}).get("rho"),
                              rho_grad_nonzero_frac=g.get("nonzero_frac"), rho_grad_mean_abs=g.get("mean_abs"),
                              rho_grad_max_abs=g.get("max_abs"), lr_by_group=" ".join(map(str, h.get("lr_by_group") or [])),
                              batch_order_sha256=h["batch_order_sha256"], train_noise_sha256=s.get("train_noise_sha256"),
                              epoch_seconds=h["epoch_seconds"]))
            gk = s.get("g_by_K") or {}
            ek = s.get("effective_amplitude_by_K") or gk
            for k in gk:
                f = (s.get("fill_abs_val_bank_by_K") or {}).get(k) or {}
                kk = [int(x) for x in gk]
                srows.append(dict(arm=arm, epoch=h["epoch"], K=int(k), t=math.log(max(kk) / int(k)) / math.log(max(kk) / min(kk)),
                                  g=gk[k], amplitude=s.get("amplitude", 1.0), effective_amplitude=ek.get(k),
                                  fill_abs_mean=f.get("mean"), fill_abs_std=f.get("std"), fill_abs_min=f.get("min"),
                                  fill_abs_max=f.get("max"), alpha=(s.get("schedule") or {}).get("alpha"),
                                  alpha_fixed=eff.get("alpha_fixed"), schedule=eff.get("schedule")))
    _write(rows, a.out / "arms.csv")
    _write(mrows, a.out / "milestones.csv")
    _write(hrows, a.out / "training_history.csv")
    _write(srows, a.out / "amplitude_schedule.csv")
    ranking = validation_ranking(d, arms)
    _write(ranking, a.out / "validation_ranking.csv")
    prefix = prefix_check(d, refs) if refs else None
    if prefix is not None:
        (a.out / "prefix_check.json").write_text(json.dumps(prefix, indent=2))
    checks = train_checks(d, arms, a.mode, a.epochs, prefix)
    (a.out / "checks.json").write_text(json.dumps(checks, indent=2))
    tag = f"{'SYNTHETIC — ' if d[arms[0]]['rs'].get('data_source') == 'synthetic' else ''}{a.mode}, cap {a.epochs} epochs"
    plot_val_curves(d, arms, a.out / "validation_curves.png", tag)
    plot_amplitude(d, arms, a.out / "amplitude_by_K.png", tag)
    plot_alpha(d, arms, a.out / "alpha_and_schedule.png", tag)
    print(json.dumps(checks, indent=2))
    return checks["all_invariants_pass"]


def validation_ranking(d, arms):
    best = {a: d[a]["th"]["best_val_score"] for a in arms if d[a]["th"]}
    order = sorted(best, key=lambda a: best[a])
    out = []
    for r, arm in enumerate(order, start=1):
        ref = COMPARATOR.get(arm)
        rel_p0 = (best["P0"] - best[arm]) / best["P0"] if "P0" in best else None
        rel_ref = (best[ref] - best[arm]) / best[ref] if ref in best else None
        out.append(dict(rank=r, arm=arm, best_val_missing_rmse_norm=best[arm], best_epoch=d[arm]["th"]["best_epoch"],
                        rel_improvement_vs_P0=rel_p0, comparator=ref, rel_improvement_vs_comparator=rel_ref,
                        heuristic_ge_1pct_vs_comparator=(rel_ref is not None and rel_ref >= HEURISTIC),
                        note="validation (normalized units); 1 % is a pre-set exploratory heuristic, not significance"))
    return out


def prefix_check(d, refs):
    """First min(E_ref, E) epochs of each arm vs its v0.4 5-epoch reference run."""
    out = {}
    for arm, ref in refs.items():
        if arm not in d or d[arm]["th"] is None or ref["th"] is None:
            out[arm] = dict(performed=False, reason="run or reference history missing")
            continue
        h, hr = d[arm]["th"]["history"], ref["th"]["history"]
        n = min(len(h), len(hr))
        val_diff = [abs(h[i]["val_missing_rmse_norm"] - hr[i]["val_missing_rmse_norm"]) for i in range(n)]
        sa = lambda x: ((x.get("spd") or {}).get("schedule") or {}).get("alpha")  # noqa: E731
        alpha_diff = [abs(sa(h[i]) - sa(hr[i])) for i in range(n) if sa(h[i]) is not None and sa(hr[i]) is not None]
        nh = lambda x: (x.get("spd") or {}).get("train_noise_sha256")  # noqa: E731
        res = dict(performed=True, reference=str(ref["dir"]), epochs_compared=n,
                   decoder_init_equal=d[arm]["th"].get("init_decoder_sha256") == ref["th"].get("init_decoder_sha256"),
                   batch_order_equal=all(h[i]["batch_order_sha256"] == hr[i]["batch_order_sha256"] for i in range(n)),
                   train_noise_equal=all(nh(h[i]) == nh(hr[i]) for i in range(n)),
                   val_max_abs_diff=max(val_diff) if val_diff else None, val_bitwise_equal=all(v == 0 for v in val_diff),
                   alpha_max_abs_diff=max(alpha_diff) if alpha_diff else None, tolerance=PREFIX_TOL)
        res["pass"] = (res["decoder_init_equal"] and res["batch_order_equal"] and res["train_noise_equal"]
                       and (res["val_max_abs_diff"] or 0.0) <= PREFIX_TOL and (res["alpha_max_abs_diff"] or 0.0) <= PREFIX_TOL)
        out[arm] = res
    return out


def train_checks(d, arms, mode, epochs, prefix):
    ths = {a: d[a]["th"] for a in arms}
    c = dict(scope="validation only (train-only runs); test checks are N/A here, not passed", epochs_cap=epochs)
    c["all_histories_present"] = all(ths[a] is not None for a in arms)
    if not c["all_histories_present"]:
        c["missing"] = [a for a in arms if ths[a] is None]
        c["all_invariants_pass"] = False
        return c
    c["all_runs_complete"] = all((d[a]["progress"] or {}).get("status") == "complete" and len(ths[a]["history"]) == epochs
                                 for a in arms)
    c["epoch_cap_equal"] = all(int(d[a]["cfg"]["train"]["epochs"]) == epochs for a in arms)
    c["no_test_evaluation"] = all(d[a]["rs"].get("evaluation_performed") is False and d[a]["rs"].get("n_summary_rows") == 0
                                  for a in arms)
    rs = {a: d[a]["rs"] for a in arms}
    c.update(split_hash_equal=_same([rs[a]["split_hash"] for a in arms]),
             validation_subset_hash_equal=_same([rs[a]["subset_hashes"]["validation"] for a in arms]),
             test_subset_manifest_hash_equal=_same([rs[a]["subset_hashes"]["test_eval"] for a in arms]),
             counts_equal=_same([rs[a]["counts"] for a in arms]),
             normalization_equal=_same([d[a]["norm"] for a in arms]),
             train_budgets_equal=_same([rs[a]["train_budgets"] for a in arms]),
             init_decoder_hash_equal=_same([ths[a].get("init_decoder_sha256") for a in arms]),
             batch_order_equal_every_epoch=_same([[h["batch_order_sha256"] for h in ths[a]["history"]] for a in arms]),
             decoder_lr_equal=_same([effective_config(d[a])["lr"] for a in arms]),
             teacher_forced_only=all(ths[a]["state_mode"] == "teacher_forced" for a in arms),
             source_commit_equal=_same([(d[a]["prov"].get("commit"), d[a]["prov"].get("dirty")) for a in arms]))
    # updates: actual batches per epoch must equal floor(n_train / batch) (or the smoke cap); updates = sum
    upd = {}
    for a in arms:
        n_tr = rs[a]["counts"]["train"]["waveforms"]
        bs = int(d[a]["cfg"]["train"]["batch_size"])
        mb = d[a]["cfg"]["train"].get("max_batches_per_epoch")
        per = n_tr // bs if n_tr >= bs else 1
        per = min(per, int(mb)) if mb else per
        hist = ths[a]["history"]
        upd[a] = dict(expected_per_epoch=per, actual_per_epoch=sorted({h["batches"] for h in hist}),
                      expected_total=per * epochs, actual_total=ths[a]["cost"]["optimizer_updates"])
    c["updates"] = upd
    c["updates_ok"] = all(u["actual_per_epoch"] == [u["expected_per_epoch"]] and u["actual_total"] == u["expected_total"]
                          for u in upd.values())
    eff = {a: effective_config(d[a]) for a in arms}
    c["effective_config"] = eff
    c["arm_config_matches_spec"] = {a: spec_ok(a, eff[a]) for a in arms}
    c["arm_configs_ok"] = all(v is not False for v in c["arm_config_matches_spec"].values())
    spd = {a: ths[a].get("spd") or {} for a in arms}
    noise = [a for a in arms if eff[a]["mode"] == "negative_noise"]
    det = [a for a in arms if spd[a] and a not in noise]
    c["noise_arms"] = noise
    if noise:
        c["train_noise_matched"] = _same([spd[a].get("train_noise_sha256_by_epoch") for a in noise])
        c["val_noise_bank_matched"] = _same([spd[a].get("val_eps_sha256") for a in noise])
    c["deterministic_arms_draw_nothing"] = all(
        spd[a].get("train_noise_sha256_by_epoch") == [None] * len(ths[a]["history"]) for a in det)
    # milestones
    mchk = {}
    for a in arms:
        h = ths[a]["history"]
        ms = ths[a].get("milestones") or []
        want = ths[a].get("save_epochs") or []
        ok = [m["epoch"] for m in ms] == want
        for m in ms:
            e = m["epoch"]
            vals = [x["val_missing_rmse_norm"] for x in h[:e]]
            ok &= m["exact_val_score"] == h[e - 1]["val_missing_rmse_norm"]
            ok &= m["best_through_epoch"] == 1 + int(np.argmin(vals)) and m["best_through_val_score"] == min(vals)
            ok &= Path(m["exact_checkpoint"]).exists() and sha256_file(m["exact_checkpoint"]) == m["exact_sha256"]
            ok &= Path(m["best_through_checkpoint"]).exists() and sha256_file(m["best_through_checkpoint"]) == m["best_through_sha256"]
        mchk[a] = dict(save_epochs=want, excluded_beyond_cap=ths[a].get("save_epochs_excluded"), ok=bool(ok))
    c["milestones"] = mchk
    c["milestones_ok"] = all(v["ok"] for v in mchk.values())
    c["best_epoch_is_min_validation"] = all(
        ths[a]["best_epoch"] == 1 + int(np.argmin([x["val_missing_rmse_norm"] for x in ths[a]["history"]])) for a in arms)
    lc = {}
    for a in arms:
        if spd[a].get("learnable"):
            loaded = (rs[a]["train"].get("spd_schedule_loaded") or {}).get("alpha")
            lc[a] = dict(alpha_best_epoch=spd[a]["alpha_best_epoch"], alpha_loaded=loaded,
                         ok=loaded is not None and abs(loaded - spd[a]["alpha_best_epoch"]) < 1e-6)
    c["learned_alpha_checkpoint"] = lc
    c["learned_alpha_checkpoint_ok"] = all(v["ok"] for v in lc.values())
    c["metrics_finite"] = all(np.isfinite(x["val_missing_rmse_norm"]) and np.isfinite(x["train_loss"])
                              for a in arms for x in ths[a]["history"])
    if "P0" in arms:
        pc = {a: ths[a]["n_params"] for a in arms}
        c["param_counts"] = pc
        c["param_counts_ok"] = all(pc[a] == pc["P0"] + (1 if spd[a].get("learnable") else 0) for a in arms)
    c["not_converged_flag"] = [a for a in arms if ths[a]["best_epoch"] == len(ths[a]["history"])]
    if mode == "pilot":
        a0 = arms[0]
        e = PILOT
        cnt = {s: rs[a0]["counts"][s]["waveforms"] for s in ("train", "val", "test")}
        nm = d[a0]["norm"]
        pe = dict(counts=cnt, counts_ok=cnt == e["counts"], split_hash_ok=rs[a0]["split_hash"] == e["split_hash"],
                  test_subset_hash_ok=rs[a0]["subset_hashes"]["test_eval"] == e["test_subset_hash"],
                  val_subset_hash_ok=rs[a0]["subset_hashes"]["validation"] == e["val_subset_hash"],
                  norm_ok=(abs(nm["mean"] - e["norm_mean"]) < 1e-9 and abs(nm["std"] - e["norm_std"]) < 1e-9
                           and nm.get("n_values") == e["norm_n_values"]),
                  updates_per_epoch_ok=all(u["actual_per_epoch"] == [e["updates_per_epoch"]] for u in upd.values()),
                  decoder_init_hash_ok=ths[a0].get("init_decoder_sha256") == e["decoder_init_hash"],
                  train_noise_seed_ok=all(spd[a].get("train_noise_seed") == e["train_noise_seed"] for a in noise))
        c["pilot_expectations"] = pe
    c["prefix_vs_v04"] = (None if prefix is None else {a: v.get("pass") for a, v in prefix.items()})
    flags = [v for k, v in c.items() if isinstance(v, bool)]
    if mode == "pilot":
        flags += [v for k, v in c["pilot_expectations"].items() if k.endswith("_ok")]
    if prefix is not None:
        flags += [v.get("pass") is True for v in prefix.values() if v.get("performed")]
    c["all_invariants_pass"] = all(flags)
    c["note"] = ("Invariant checks only. 50 epochs do not guarantee convergence (see not_converged_flag). Single "
                 "training seed, exploratory in-file data.")
    return c


# ---------------------------------------------------------------------------
# lock
# ---------------------------------------------------------------------------
def cmd_lock(a):
    runs = _pairs(a.run)
    arms = _order(list(runs))
    path = a.out / "selection_manifest.json"
    if path.exists():
        raise SystemExit(f"{path} exists; a selection manifest is never overwritten")
    d = {arm: load_train(runs[arm]) for arm in arms}
    entries, problems = {}, []
    for arm in arms:
        th = d[arm]["th"]
        if th is None or (d[arm]["progress"] or {}).get("status") != "complete":
            problems.append(f"{arm}: training incomplete")
            continue
        if d[arm]["rs"].get("evaluation_performed"):
            problems.append(f"{arm}: run already computed test metrics (not a train-only run)")
        ck = Path(th["best_checkpoint"])
        entries[arm] = dict(train_run=str(runs[arm]), best_checkpoint=str(ck), best_checkpoint_sha256=sha256_file(ck),
                            best_epoch=th["best_epoch"], best_val_missing_rmse_norm=th["best_val_score"],
                            epochs=len(th["history"]), effective_config=effective_config(d[arm]),
                            alpha_best_epoch=(th.get("spd") or {}).get("alpha_best_epoch"))
    if problems:
        raise SystemExit("cannot lock: " + "; ".join(problems))
    ranking = validation_ranking(d, arms)
    prog = None
    if a.progressive:
        spd_arms = [r["arm"] for r in ranking if r["arm"] != "P0"]
        prog = dict(arms=(["P0"] if "P0" in entries else []) + spd_arms[:1],
                    rule="P0 + the non-P0 arm with the lowest best validation score (validation only)")
    man = dict(locked_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), source_content_sha256=a.source_hash,
               selection_rule=("each arm: best.pt = epoch with the lowest validation direct missing RMSE (normalized, "
                               "mean over training K); test data never used"),
               arms=entries, validation_ranking=ranking, progressive=prog,
               test_protocol="direct (linear/pchip baselines), eval K + held-out K, nested + independent, draws 0/1/2")
    a.out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(man, indent=2))
    print(json.dumps(dict(locked=str(path), arms=list(entries), progressive=prog), indent=2))
    return True


# ---------------------------------------------------------------------------
# evaluate
# ---------------------------------------------------------------------------
def load_eval(run: Path) -> dict:
    return dict(dir=run, rs=_json(run / "run_summary.json"), summ=list(csv.DictReader(open(run / "eval" / "summary.csv"))),
                sj=_json(run / "eval" / "summary.json"))


def cmd_evaluate(a):
    man = _json(a.manifest)
    ev = _pairs(a.eval)
    pg = _pairs(a.prog)
    arms = _order(list(ev))
    a.out.mkdir(parents=True, exist_ok=True)
    d = {arm: load_eval(ev[arm]) for arm in arms}
    dp = {arm: load_eval(pg[arm]) for arm in pg}
    # ---- manifest consistency
    ck_ok = {}
    for lab, src in [(f"direct:{k}", (k, v)) for k, v in d.items()] + [(f"progressive:{k}", (k, v)) for k, v in dp.items()]:
        arm, dd = src
        ent = man["arms"].get(arm)
        tr = dd["rs"]["train"]
        ck_ok[lab] = bool(ent and tr.get("loaded_checkpoint_sha256") == ent["best_checkpoint_sha256"]
                          and Path(tr.get("loaded_checkpoint", "")).resolve() == Path(ent["best_checkpoint"]).resolve()
                          and dd["rs"].get("evaluation_performed") is True)
    missing = [arm for arm in man["arms"] if arm not in d]
    prog_expected = (man.get("progressive") or {}).get("arms") or []
    unit = d[arms[0]]["sj"].get("unit", "V")
    # ---- test rows (baselines from the first arm only)
    trows = []
    for arm in arms:
        for r in d[arm]["summ"]:
            base = r["method"] in ("linear", "pchip")
            if base and arm != arms[0]:
                continue
            trows.append(_trow("B" if base else arm, r, unit, "best.pt (manifest)"))
    prows_rev = [_trow(arm, r, unit, "best.pt (manifest), progressive eval")
                 for arm in dp for r in dp[arm]["summ"] if r["method"] in ("cold", "refresh")]
    _write(trows + prows_rev, a.out / "test_summary.csv")
    _write(V04_draw_summary(trows + prows_rev, unit), a.out / "draw_summary.csv")
    _write(primary(trows, arms, unit), a.out / "primary_endpoint.csv")
    paired, skipped = paired_planned(d, arms, unit)
    _write(paired, a.out / "paired_differences.csv")
    _write(skipped, a.out / "paired_not_performed.csv")
    # cost / feature summary per arm
    th_rows = []
    for arm in arms:
        ent = man["arms"][arm]
        th_rows.append(dict(arm=arm, train_run=ent["train_run"], best_epoch=ent["best_epoch"],
                            best_val_missing_rmse_norm=ent["best_val_missing_rmse_norm"], epochs=ent["epochs"],
                            eval_run=str(ev[arm]), eval_seconds_total=sum(fnum(r["seconds_total"]) or 0 for r in d[arm]["summ"]),
                            n_test_waveforms=d[arm]["sj"]["n_test_waveforms"],
                            noise_draws=" ".join(map(str, (d[arm]["sj"].get("spd") or {}).get("noise_draws") or ["none"]))))
    _write(th_rows, a.out / "arms.csv")
    # ---- checks
    rs = {k: v["rs"] for k, v in list(d.items()) + [(f"prog:{k}", v) for k, v in dp.items()]}
    noise = [arm for arm in arms if (man["arms"][arm]["effective_config"]["mode"] == "negative_noise")]
    c = dict(
        scope="test evaluation of manifest checkpoints",
        manifest=str(a.manifest), manifest_locked_utc=man.get("locked_utc"),
        checkpoint_matches_manifest=ck_ok, checkpoints_ok=all(ck_ok.values()),
        all_manifest_arms_evaluated=not missing, missing_arms=missing,
        progressive_arms_match_manifest=sorted(dp) == sorted(prog_expected),
        split_hash_equal=_same([r["split_hash"] for r in rs.values()]),
        test_subset_hash_equal=_same([r["subset_hashes"]["test_eval"] for r in rs.values()]),
        n_test_waveforms_equal=_same([v["sj"]["n_test_waveforms"] for v in list(d.values()) + list(dp.values())]),
        noise_arms=noise,
        eval_noise_bank_matched=(_same([(d[x]["sj"].get("spd") or {}).get("eval_bank_sha256") for x in noise])
                                 if noise else None),
        eval_draws_equal=_same([(d[x]["sj"].get("spd") or {}).get("noise_draws") for x in noise]) if noise else None,
        deterministic_arms_single_draw=all(
            {r["draw"] for r in trows if r["arm"] == arm} == {"none"} for arm in arms if arm not in noise),
        hard_dc_exact=all((r["obs_max_abs"] or 0.0) == 0.0 for r in trows + prows_rev),
        metrics_finite=all(r["rmse_all"] is not None for r in trows + prows_rev),
    )
    flags = [v for v in c.values() if isinstance(v, bool)]
    c["all_invariants_pass"] = all(f for f in flags if f is not None)
    c["note"] = ("Exploratory in-file test (already inspected in earlier experiments); single training seed; noise-draw "
                 "spread is not training-seed variance; paired CIs are F/B-group bootstraps without multiplicity "
                 "correction or spatial-correlation adjustment.")
    (a.out / "checks.json").write_text(json.dumps(c, indent=2))
    tag = f"{a.mode} test (exploratory in-file)"
    pats = list(dict.fromkeys(r["pattern"] for r in trows))
    for title, members in PANELS:
        sel = [x for x in members if x in arms]
        if len(sel) >= 2:
            plot_k(trows, sel, pats, unit, a.out / f"direct_rmse_vs_K_{title.split(':')[0].split(' ')[0]}.png",
                   f"{title} [{tag}]")
    if prows_rev:
        plot_prog(trows, prows_rev, list(dp), unit, a.out / "progressive_nfe.png", tag)
    print(json.dumps(c, indent=2))
    return c["all_invariants_pass"]


def _trow(arm, r, unit, selection):
    return dict(arm=arm, selection=("-" if arm == "B" else selection), pattern=r["pattern"], method=r["method"],
                reverse_steps=r["reverse_steps"], nfe=r["nfe"], path=r["path"], K=int(r["K"]),
                heldout=r["heldout"] == "True", draw=_draw(r), unit=unit, n_waveforms=r["n_waveforms"],
                **{k: fnum(r.get(k)) for k in V04.METRICS}, ms_per_waveform=fnum(r.get("ms_per_waveform")),
                pseudo_floored=r.get("pseudo_floored"), pseudo_generated=r.get("pseudo_generated"))


def V04_draw_summary(trows, unit):
    grp = defaultdict(list)
    for r in trows:
        if r["draw"] != "none":
            grp[(r["arm"], r["pattern"], r["method"], str(r["reverse_steps"]), r["K"])].append(r)
    out = []
    for (arm, pat, meth, steps, k), rr in sorted(grp.items()):
        row = dict(arm=arm, pattern=pat, method=meth, reverse_steps=steps, K=k, heldout=rr[0]["heldout"],
                   n_draws=len(rr), unit=unit)
        for m in ("rmse_missing", "rmse_all", "mae_missing", "pp_err_mean_abs"):
            v = [r[m] for r in rr if r[m] is not None]
            row[m + "_mean"] = float(np.mean(v)) if v else None
            row[m + "_std"] = float(np.std(v, ddof=1)) if len(v) > 1 else None
        out.append(row)
    return out


def primary(trows, arms, unit):
    out = []
    pats = list(dict.fromkeys(r["pattern"] for r in trows))
    for pat in pats:
        for name in arms + ["B:linear", "B:pchip"]:
            acc, ho = defaultdict(list), {}
            for r in trows:
                hit = (r["arm"] == "B" and name == f"B:{r['method']}") if name.startswith("B:") else \
                    (r["arm"] == name and r["method"] == "direct")
                if hit and r["pattern"] == pat and r["rmse_missing"] is not None:
                    acc[r["K"]].append(r["rmse_missing"])
                    ho[r["K"]] = r["heldout"]
            if not acc:
                continue
            tab = {k: float(np.mean(v)) for k, v in acc.items()}
            seen = [tab[k] for k in tab if not ho[k]]
            held = [tab[k] for k in tab if ho[k]]
            row = dict(arm=name, pattern=pat, metric=f"direct missing RMSE ({unit}); stochastic arms: mean over draws",
                       n_draws=max(len(v) for v in acc.values()))
            for k in sorted(tab):
                row[f"K{k}{'_heldout' if ho[k] else ''}"] = tab[k]
            row.update(mean_seen=float(np.mean(seen)) if seen else None, mean_heldout=float(np.mean(held)) if held else None,
                       mean_all=float(np.mean(seen + held)))
            out.append(row)
    return out


def paired_planned(d, arms, unit):
    """Planned comparisons (arm - reference), per-waveform direct missing RMSE (draw-averaged),
    averaged within (file, block) F/B groups, group bootstrap 95 % percentile interval."""
    per = {}
    for arm in arms:
        p = d[arm]["dir"] / "eval" / "per_waveform_metrics.csv"
        if not p.exists():
            continue
        acc = defaultdict(list)
        with open(p) as fp:
            for r in csv.DictReader(fp):
                if r["method"] == "direct":
                    v = fnum(r["rmse_missing"])
                    if v is not None:
                        acc[(r["pattern"], int(r["K"]), r["file"], r["block"], r["segment"])].append(v)
        per[arm] = {k: float(np.mean(v)) for k, v in acc.items()}
    rng = np.random.default_rng(V04.BOOT_SEED)
    out, skipped = [], []
    for a1, a0 in PLANNED_PAIRS:
        if a1 not in per or a0 not in per:
            absent = [x for x in (a1, a0) if x not in d]
            why = (f"not evaluated: {' '.join(absent)} (optional stage not run or not included in the manifest)"
                   if absent else "per_waveform_metrics.csv missing")
            skipped.append(dict(comparison=f"{a1}-{a0}", reason=why))
            continue
        by = defaultdict(lambda: defaultdict(list))
        for key in sorted(set(per[a1]) & set(per[a0])):
            pat, k, f, b, _ = key
            by[(pat, k)][(f, b)].append(per[a1][key] - per[a0][key])
        for (pat, k), groups in sorted(by.items()):
            gm = np.array([np.mean(v) for v in groups.values()])
            bm = gm[rng.integers(0, len(gm), size=(V04.BOOT, len(gm)))].mean(axis=1)
            out.append(dict(comparison=f"{a1}-{a0}", pattern=pat, K=k, n_groups=len(gm),
                            n_waveforms=sum(len(v) for v in groups.values()), mean_diff=float(gm.mean()),
                            ci95_lo=float(np.quantile(bm, 0.025)), ci95_hi=float(np.quantile(bm, 0.975)),
                            frac_groups_better=float(np.mean(gm < 0)), unit=unit))
    return out, skipped


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------
def plot_val_curves(d, arms, path, tag):
    panels = [(t, [x for x in m if x in arms]) for t, m in PANELS]
    panels = [(t, m) for t, m in panels if len(m) >= 2] or [("arms", arms)]
    fig, axs = plt.subplots(1, len(panels), figsize=(4.4 * len(panels) + 0.4, 3.5), layout="constrained", squeeze=False,
                            sharey=True)
    for ax, (title, members) in zip(axs[0], panels):
        for arm in members:
            h = d[arm]["th"]["history"]
            col, ls, mk = style(arm)
            ep = [x["epoch"] for x in h]
            v = [x["val_missing_rmse_norm"] for x in h]
            ax.plot(ep, v, color=col, ls=ls, lw=1.3, label=arm)
            ax.plot(ep, np.minimum.accumulate(v), color=col, ls=":", lw=0.9)
            be = d[arm]["th"]["best_epoch"]
            ax.scatter([be], [v[be - 1]], color=col, marker=mk, s=26, zorder=4)
        ax.set_yscale("log")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set(title=title, xlabel="Epoch")
        ax.legend(fontsize=7)
    axs[0][0].set_ylabel("Validation missing RMSE (normalized)")
    fig.suptitle(f"Validation per epoch (solid), best-so-far (dotted), selected epoch (marker) [{tag}]", fontsize=8.5)
    _save(fig, path)


def plot_amplitude(d, arms, path, tag):
    sel = [x for x in ["S1", "S2", "A025", "A01", "F05", "F2", "S3", "L10"] if x in arms]
    if not sel:
        return
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.5), layout="constrained")
    for arm in sel:
        th = d[arm]["th"]
        h = th["history"][th["best_epoch"] - 1]
        s = h.get("spd") or {}
        ek = s.get("effective_amplitude_by_K") or s.get("g_by_K") or {}
        ks = sorted(int(k) for k in ek if int(k) < max(int(x) for x in ek))
        col, ls, mk = style(arm)
        axs[0].plot(ks, [ek[str(k)] for k in ks], color=col, ls=ls, marker=mk, ms=3.5, label=arm)
        vk = h["val_per_budget"]
        kv = sorted(int(k) for k in vk)
        axs[1].plot(kv, [vk[str(k)] for k in kv], color=col, ls=ls, marker=mk, ms=3.5, label=arm)
    if "P0" in arms:
        th = d["P0"]["th"]
        vk = th["history"][th["best_epoch"] - 1]["val_per_budget"]
        kv = sorted(int(k) for k in vk)
        axs[1].plot(kv, [vk[str(k)] for k in kv], color=style("P0")[0], ls="-", marker="o", ms=3.5, label="P0")
    for ax in axs:
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Training budget K (log2)")
        ax.legend(fontsize=7, ncol=2)
    axs[0].set(ylabel="Effective fill amplitude lambda*g(t(K))", title="Fill amplitude at the selected epoch")
    axs[1].set(ylabel="Validation missing RMSE (normalized)", yscale="log", title="Validation per K at the selected epoch")
    fig.suptitle(f"[{tag}]", fontsize=8.5)
    _save(fig, path)


def plot_alpha(d, arms, path, tag):
    learn = [x for x in arms if (d[x]["th"].get("spd") or {}).get("learnable")]
    fixed = [x for x in arms if effective_config(d[x])["schedule"] in ("fixed", "fixed_power")]
    if not learn and not fixed:
        return
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.5), layout="constrained")
    t = np.linspace(0, 1, 201)
    for arm in fixed + learn:
        eff = effective_config(d[arm])
        spd = d[arm]["th"]["spd"]
        a_ = spd["alpha_best_epoch"] if arm in learn else (eff.get("alpha_fixed") or 1.0)
        col, ls, _ = style(arm)
        axs[0].plot(t, eff["amplitude"] * t ** a_, color=col, ls=ls, lw=1.4,
                    label=f"{arm}: {eff['amplitude']:g} * t^{a_:.4g}")
    for arm in learn:
        spd = d[arm]["th"]["spd"]
        col, ls, mk = style(arm)
        ep = list(range(len(spd["alpha_by_epoch"]) + 1))
        axs[1].plot(ep, [spd["schedule_init"]["alpha"]] + spd["alpha_by_epoch"], color=col, ls=ls, label=arm)
        be = d[arm]["th"]["best_epoch"]
        axs[1].scatter([be], [spd["alpha_best_epoch"]], s=70, facecolors="none", edgecolors=INK, zorder=4)
    axs[0].set(xlabel="t(K) = log(N/K)/log(N/K_min)", ylabel="Effective amplitude lambda*g(t)",
               title="Effective fill amplitude (selected epoch)")
    axs[0].legend(fontsize=7)
    axs[1].axhline(1.0, color=INK2, lw=0.8, ls=":")
    axs[1].xaxis.set_major_locator(MaxNLocator(integer=True))
    axs[1].set(xlabel="Epoch (0 = init)", ylabel="alpha", title="Learned exponent (circle: selected epoch)")
    if learn:
        axs[1].legend(fontsize=7)
    fig.suptitle(f"[{tag}]", fontsize=8.5)
    _save(fig, path)


def plot_k(trows, sel, pats, unit, path, title):
    fig, axs = plt.subplots(1, len(pats), figsize=(4.6 * len(pats) + 0.4, 3.6), layout="constrained", squeeze=False)
    for ax, pat in zip(axs[0], pats):
        for meth, ls in (("linear", "--"), ("pchip", ":")):
            rr = sorted([r for r in trows if r["arm"] == "B" and r["method"] == meth and r["pattern"] == pat
                         and r["rmse_missing"] is not None], key=lambda r: r["K"])
            ax.plot([r["K"] for r in rr], [r["rmse_missing"] for r in rr], color=INK2, ls=ls, lw=1.0, label=meth)
        for arm in sel:
            acc, ho = defaultdict(list), {}
            for r in trows:
                if r["arm"] == arm and r["method"] == "direct" and r["pattern"] == pat and r["rmse_missing"] is not None:
                    acc[r["K"]].append(r["rmse_missing"])
                    ho[r["K"]] = r["heldout"]
            ks = sorted(acc)
            if not ks:
                continue
            col, ls, mk = style(arm)
            mu = [float(np.mean(acc[k])) for k in ks]
            sd = [float(np.std(acc[k], ddof=1)) if len(acc[k]) > 1 else 0.0 for k in ks]
            ax.errorbar(ks, mu, yerr=sd, color=col, ls=ls, lw=1.3, capsize=2, label=arm)
            ax.scatter([k for k in ks if not ho[k]], [m for k, m in zip(ks, mu) if not ho[k]], color=col, marker=mk, s=20,
                       zorder=3)
            hk = [k for k in ks if ho[k]]
            hm = [m for k, m in zip(ks, mu) if ho[k]]
            if mk in ("x", "+"):            # unfilled markers: no face; held-out shown smaller + white halo
                ax.scatter(hk, hm, color="white", marker="o", s=34, zorder=3)
                ax.scatter(hk, hm, color=col, marker=mk, s=22, linewidths=1.0, zorder=4)
            else:
                ax.scatter(hk, hm, facecolors="white", edgecolors=col, marker=mk, s=28, zorder=3)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set(xlabel="Observed budget K (log2)", ylabel=f"Direct missing RMSE ({unit})", title=pat)
    axs[0][0].legend(fontsize=7, ncol=2)
    fig.suptitle(f"{title} — filled: seen K, open: held-out K, bars: noise-draw std", fontsize=8.5)
    _save(fig, path)


def plot_prog(trows, prows, parms, unit, path, tag):
    ks = sorted({r["K"] for r in prows})[:4]
    fig, axs = plt.subplots(2, len(ks), figsize=(3.0 * len(ks) + 0.5, 5.6), layout="constrained", squeeze=False)
    for row, meth in enumerate(("refresh", "cold")):
        for ax, k in zip(axs[row], ks):
            for arm in parms:
                acc = defaultdict(list)
                for r in prows:
                    if r["arm"] == arm and r["method"] == meth and r["K"] == k and r["pattern"] == prows[0]["pattern"]:
                        acc[int(r["nfe"])].append(r["rmse_missing"])
                dr = [r["rmse_missing"] for r in trows if r["arm"] == arm and r["method"] == "direct" and r["K"] == k
                      and r["pattern"] == prows[0]["pattern"] and r["rmse_missing"] is not None]
                pts = ([(1, float(np.mean(dr)))] if dr else []) + sorted((n, float(np.mean(v))) for n, v in acc.items())
                col, ls, mk = style(arm)
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, ls=ls, marker=mk, ms=3, label=arm)
            ax.set(title=f"{meth}, K={k}", xlabel="NFE (1 = direct)")
        axs[row][0].set_ylabel(f"Missing RMSE ({unit})")
    axs[0][0].legend(fontsize=7)
    fig.suptitle(f"Optional progressive evaluation (manifest arms; draw mean) [{tag}]", fontsize=8.5)
    _save(fig, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--mode", choices=["smoke", "pilot"], required=True)
    t.add_argument("--epochs", type=int, required=True, help="common epoch cap every run must have completed")
    t.add_argument("--run", action="append", required=True)
    t.add_argument("--reference", action="append", help="ARM=v0.4 run dir for the 5-epoch prefix reproduction check")
    lk = sub.add_parser("lock")
    lk.add_argument("--out", type=Path, required=True)
    lk.add_argument("--run", action="append", required=True)
    lk.add_argument("--progressive", action="store_true")
    lk.add_argument("--source-hash")
    e = sub.add_parser("evaluate")
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--mode", choices=["smoke", "pilot"], required=True)
    e.add_argument("--manifest", type=Path, required=True)
    e.add_argument("--eval", action="append", required=True)
    e.add_argument("--prog", action="append")
    a = ap.parse_args(argv)
    ok = dict(train=cmd_train, lock=cmd_lock, evaluate=cmd_evaluate)[a.cmd](a)
    if not ok:
        print("INVARIANT CHECK FAILED (see checks.json)", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
