#!/usr/bin/env python
"""Progressive (Cold/Dirac-inspired) AFM waveform reconstruction benchmark (track `progressive`).

Pipeline: inspect + split (before any statistics) -> train-only normalization ->
forward masks/checks -> train shared model (or load --checkpoint) -> evaluate
B0 linear, B1 pchip, B2 direct, C1 cold-inspired, C2 refresh+DC with identical
test waveforms / masks / units -> CSV + JSON + figures under
results/progressive/<run_id>/.

v0.2: evaluation / validation / diagnostic subsets are seeded whole F/B position
groups (data/subsets/*); checkpoints carry metadata and are rejected with reasons if
training settings differ (conditioning always uses the checkpoint's N / K_min);
eval.reverse_budgets / eval.device are evaluation-only. Options (default off):
train.state_mode=rollout, model.name=interpolation_residual.
v0.4: model.input_encoding.mode=positive_zero|negative_constant|negative_noise (SPD,
src/progressive/spd.py; teacher forcing only). Stochastic arms are evaluated for every
eval.spd_noise_draws draw (keyed eps bank), deterministic SPD arms once (noise_draw=none).
v0.4.1: --train-only trains (validation-based selection only) and skips every test metric
(run_eval / exposure / trajectory); model.input_encoding.amplitude, schedule fixed_power,
train.save_epochs and train.schedule_lr are opt-in.

Run inside the `microscopy` env (`conda activate microscopy` or `conda run -n
microscopy ...`); without activation HSA_OVERRIDE_GFX_VERSION is unset and the ROCm
GPU ('cuda') kernel fails -> CPU fallback.

Examples (from the repository root):
  python experiments/01_progressive_benchmark.py --synthetic            # synthetic smoke
  python experiments/01_progressive_benchmark.py                        # real NHF smoke (train.smoke: true)
  python experiments/01_progressive_benchmark.py --no-smoke             # configured 5-epoch pilot
  python experiments/01_progressive_benchmark.py --no-smoke --checkpoint results/progressive/<run>/checkpoints/best.pt
  python experiments/01_progressive_benchmark.py --set train.loss=incremental --set run.tag=inc
  python experiments/01_progressive_benchmark.py --set train.state_mode=rollout --set run.tag=roll
  python experiments/01_progressive_benchmark.py --set model.name=interpolation_residual --set run.tag=resid
  python experiments/01_progressive_benchmark.py --set model.name=interpolation_residual \
      --set model.input_encoding.mode=negative_noise --set model.input_encoding.schedule=learned_power  # S3
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.progressive import __version__  # noqa: E402
from src.progressive import plots  # noqa: E402
from src.progressive.checkpoint import build_meta, check_compat, check_spd_schedule, load_meta  # noqa: E402
from src.progressive.data import (AffineNorm, load_nhf_waveforms, load_subset_manifest,  # noqa: E402
                                  select_group_subset, synthetic_waveform_set)
from src.progressive.evaluation import (INTERPOLATORS, FeatureEvaluator, apply_dc_np,  # noqa: E402
                                        summarize_rows, waveform_metrics)
from src.progressive.forward import (ForwardProcess, UnrealizableNFE, build_forward, degrade,  # noqa: E402
                                     is_nested_sequence, mask_at_budget, reverse_budget_path)
from src.progressive.model import build_model, count_parameters, resolve_model_cfg  # noqa: E402
from src.progressive.reverse import cold, direct, refresh  # noqa: E402
from src.progressive.spd import (EVAL_NOISE_SEED_OFFSET, RNG_ALGORITHM, VAL_NOISE_SEED_OFFSET,  # noqa: E402
                                 bind_predict, check_bounds, describe_encoding, merge_counts, noise_bank,
                                 resolve_encoding_cfg, schedule_state, spd_encoder_of, tensor_sha256, ws_keys)
from src.progressive.train import make_predict_fn, resolve_device, train_model, training_budgets  # noqa: E402
from src.progressive.unroll import unroll_path  # noqa: E402
from src.progressive.utils import (_clean, apply_overrides, apply_smoke, get_logger, load_config,  # noqa: E402
                                   make_run_dir, progress, provenance, save_csv, save_json, save_yaml,
                                   seed_everything, set_progress)

METRIC_KEYS = ["rmse_all", "mae_all", "rmse_missing", "mae_missing", "obs_max_abs", "mean_err", "pp_err",
               "d_shift", "d_a", "d_b_nm", "d_fit_rmse_nm", "group_agree"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=REPO / "configs" / "progressive.yaml")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="dotted override (YAML value)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--smoke", dest="smoke", action="store_true", default=None)
    g.add_argument("--no-smoke", dest="smoke", action="store_false")
    p.add_argument("--synthetic", action="store_true", help="use synthetic waveforms (pipeline test only)")
    p.add_argument("--checkpoint", type=Path, help="evaluate an existing checkpoint (no training)")
    p.add_argument("--run-id", help="explicit run id (must not exist)")
    p.add_argument("--train-only", action="store_true",
                   help="v0.4.1: train + validation only; no test metrics, overlays, exposure or trajectory "
                        "(run_summary.evaluation_performed = false). Not allowed with --checkpoint")
    a = p.parse_args()
    if a.train_only and a.checkpoint:
        p.error("--train-only trains a model; it cannot be combined with --checkpoint (evaluation only)")
    return a


def split_hash(ws) -> str:
    h = hashlib.sha256()
    for f, s, b, sp in zip(ws.file, ws.segment, ws.block, ws.split):
        h.update(f"{f}|{s}|{int(b)}|{sp}\n".encode())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Forward artefacts and invariant checks
# ---------------------------------------------------------------------------
def forward_artifacts(cfg, n, fwd: ForwardProcess, ws, eval_ks, run_dir, logger) -> dict:
    out = run_dir / "forward"
    out.mkdir()
    pats = [fwd.pattern] + [p for p in cfg["eval"].get("extra_patterns", []) if p != fwd.pattern]
    checks = {}
    masks_by_pattern = {}
    for pat in pats:
        f = fwd if pat == fwd.pattern else build_forward(cfg["forward"], n, pat)
        ks = sorted(set(f.schedule.budgets) | set(eval_ks), reverse=True)
        masks = {k: f.mask(k) for k in ks}
        all_k = [mask_at_budget(n, k, pat, f.order) for k in range(n, 0, -1)]
        exact = all(int(m.sum()) == k and m.dtype == np.bool_ for m, k in zip(all_k, range(n, 0, -1)))
        nested_all = is_nested_sequence(all_k)
        ends = all(m[0] and m[-1] for m, k in zip(all_k, range(n, 0, -1)) if k >= 2)
        checks[pat] = dict(exact_k_binary_all_budgets=exact, nested_over_all_K=nested_all,
                           claimed_nested=f.nested, endpoints_kept_for_K_ge_2=ends,
                           full_rate_mask_all_ones=bool(f.mask(n).all()),
                           schedule_masks_nested=is_nested_sequence(list(f.schedule_masks())))
        if f.nested and not nested_all:
            raise AssertionError(f"{pat}: claimed nested but nesting fails")
        np.savez_compressed(out / f"masks_{pat}.npz", budgets=np.array(ks), masks=np.stack([masks[k] for k in ks]),
                            order=f.order if f.order is not None else np.array([], dtype=np.int64))
        save_csv([dict(K=k, indices=" ".join(map(str, np.flatnonzero(masks[k])))) for k in ks],
                 out / f"mask_indices_{pat}.csv")
        masks_by_pattern[pat] = masks
        logger.info(f"forward {pat}: {checks[pat]}")
    save_json(dict(primary=fwd.to_dict(), checks=checks, eval_budgets=eval_ks), out / "forward.json")
    # figures
    plots.schedule_plot(list(fwd.schedule.budgets), out / "schedule_K_vs_t.png", n)
    plots.forward_masks({k: masks_by_pattern[fwd.pattern][k] for k in fwd.schedule.budgets},
                        out / f"masks_schedule_{fwd.pattern}.png", f"{fwd.pattern}: observed indices per budget")
    show = sorted([k for k in eval_ks if k <= 64], reverse=True)[:3] or sorted(eval_ks)[:3]
    plots.pattern_comparison({p: {k: m[k] for k in show} for p, m in masks_by_pattern.items()},
                             out / "pattern_comparison.png")
    if fwd.order is not None:
        plots.nesting_plot(fwd.order, list(fwd.schedule.budgets), out / f"nesting_{fwd.pattern}.png", fwd.pattern)
    ex_idx = ws.idx("test")[0]
    plots.degraded_examples(ws.x[ex_idx], {k: masks_by_pattern[fwd.pattern][k] for k in
                                           sorted(set(cfg["eval"]["budgets"]) | {n}, reverse=True)},
                            out / "degraded_example.png", unit=ws.unit)
    return checks


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def reverse_paths(ecfg, rev_budgets, train_budgets, k, n):
    """Reverse paths evaluated for K_obs = k: [(label, path_ks | None, reason | None)].

    eval.reverse_steps (2 / 4 / all): forward.reverse_budget_path over rev_budgets (evenly spaced).
    eval.nearest_path_nfe (v0.3, e.g. [2]): label 'near<q>' = the TRAINING path rule of
    unroll.unroll_path over the training budgets (< N), e.g. [K, next larger training K, N].
    """
    out = []
    for steps in ecfg.get("reverse_steps", ["all"]):
        try:
            out.append((steps, reverse_budget_path(rev_budgets, k, steps), None))
        except UnrealizableNFE as e:
            out.append((steps, None, str(e)))
    allowed = [int(b) for b in train_budgets if int(b) < n]
    for q in ecfg.get("nearest_path_nfe") or []:
        pks = unroll_path(allowed, k, n, q)
        out.append((f"near{q}", pks, None if pks else f"no nearest-{q} path over training budgets {allowed}"))
    return out


def _spd_bind(spd, predict, eps, m_obs, counter=None):
    """Legacy (spd None): the predict function unchanged. SPD: fixed eps rows + original mask."""
    if spd is None:
        return predict
    return bind_predict(predict, eps=eps, m_obs=m_obs, encoder=spd["encoder"], counter=counter)


def _spd_extra(spd, draw, counts):
    if spd is None:
        return {}
    tot = {key: sum(v[key] for v in counts.values()) for key in ("generated", "floored", "above")}
    return dict(noise_draw=("none" if draw is None else int(draw)), pseudo_generated=tot["generated"],
                pseudo_floored=tot["floored"], pseudo_above_range=tot["above"],
                pseudo_by_step=";".join(f"K{k}:{v['floored']}/{v['generated']}" for k, v in counts.items()))


def run_eval(cfg, ws, norm, fwd, predict, train_budgets, train_pattern, test_idx, rev_budgets, run_dir, logger,
             spd=None):
    """test_idx: group-wise evaluation subset (shared by every method / K / mask).

    spd (v0.4, None for legacy): dict(encoder, draws, eps_for). Every model method is run once
    per noise draw with a keyed eps bank (same eps for a waveform across K / method / step);
    rows carry noise_draw and pseudo-value counts (floored / generated per active budget)."""
    ecfg = cfg["eval"]
    out = run_dir / "eval"
    out.mkdir()
    n = ws.n
    if len(test_idx) == 0:
        raise ValueError("empty test set")
    x0_v = ws.x[test_idx].astype(np.float64)
    files = ws.file[test_idx]
    x0_n = torch.as_tensor(norm.apply(ws.x[test_idx]).astype(np.float32))
    fe = FeatureEvaluator(ws.file_meta, int(ecfg.get("feature_max_shift", 40)))
    f_ref = fe.features(x0_v, files)
    bs = int(ecfg.get("batch_size", 512))
    methods = list(ecfg["methods"])
    ks_eval = sorted({int(k) for k in ecfg["budgets"]} | {int(k) for k in ecfg.get("heldout_budgets") or []})
    pats = [fwd.pattern] + [p for p in ecfg.get("extra_patterns", []) if p != fwd.pattern]
    keep_plot = min(int(ecfg.get("plot_waveforms", 2)), len(test_idx))
    rows, summary, skipped, recon_store = [], [], [], {}
    draws = spd["draws"] if spd is not None else [None]
    banks = {d: spd["eps_for"](test_idx, d) for d in draws} if spd is not None else {}
    bank_hashes = {str(d): (None if b is None else tensor_sha256(b)) for d, b in banks.items()}

    def model_recon(alg, mask_np, k, path_ks=None, draw=None):
        m = torch.as_tensor(mask_np)
        parts, nfe, counters = [], None, []
        eps_all = banks.get(draw)
        for i in range(0, len(x0_n), bs):
            y = degrade(x0_n[i:i + bs], m)
            cnt = {}
            counters.append(cnt)
            pf = _spd_bind(spd, predict, None if eps_all is None else eps_all[i:i + bs], m, cnt)
            if alg == "direct":
                res = direct(pf, y, m, k)
            else:
                path = [(kk, torch.as_tensor(fwd.mask(kk))) for kk in path_ks]
                res = (cold if alg == "cold" else refresh)(pf, y, m, path)
            parts.append(res.x_hat)
            nfe = res.nfe
        xh = norm.invert(torch.cat(parts).double().numpy())
        # final hard DC in original units (exact copies)
        return apply_dc_np(xh, x0_v, mask_np), nfe, merge_counts(counters)

    def record(pattern, method, k, steps, nfe, path, xh, seconds, mask_np, extra=None, full_path=True):
        met = waveform_metrics(xh, x0_v, mask_np)
        met.update(FeatureEvaluator.compare(fe.features(xh, files), f_ref))
        heldout = k not in train_budgets
        base = dict(pattern=pattern, method=method, K=k, K_over_N=k / n, reverse_steps=str(steps), nfe=nfe,
                    full_path=full_path, heldout=heldout, **(extra or {}))
        for j, wi in enumerate(test_idx):
            rows.append(dict(base, waveform=int(wi), file=str(ws.file[wi]), segment=str(ws.segment[wi]),
                             block=int(ws.block[wi]), **{kk: float(v[j]) for kk, v in met.items()}))
        agg = summarize_rows([{kk: float(v[j]) for kk, v in met.items()} for j in range(len(test_idx))], METRIC_KEYS)
        flat = dict(base, path=" ".join(map(str, path)) if path else "", n_waveforms=len(test_idx),
                    seconds_total=seconds, ms_per_waveform=1000 * seconds / len(test_idx))
        for kk in ("rmse_all", "mae_all", "rmse_missing", "mae_missing"):
            flat[kk] = agg[kk]["mean"] if agg[kk] else None
        flat["obs_max_abs"] = float(np.nanmax(met["obs_max_abs"]))
        for kk in ("mean_err", "pp_err", "d_shift", "d_a", "d_b_nm", "d_fit_rmse_nm"):
            flat[kk + "_mean_abs"] = agg[kk]["mean_abs"] if agg[kk] else None
        flat["group_agree"] = agg["group_agree"]["mean"] if agg["group_agree"] else None
        flat["stats"] = agg
        summary.append(flat)
        if keep_plot and (extra or {}).get("noise_draw", "none") in ("none", draws[0]):
            recon_store[(pattern, k, f"{method}@{steps}" if method in ("cold", "refresh") else method)] = xh[:keep_plot]
        dtag = f" draw={extra['noise_draw']}" if extra and "noise_draw" in extra else ""
        logger.info(f"  {pattern:20s} K={k:4d} {method:8s} steps={str(steps):4s} nfe={nfe}{dtag} "
                    f"rmse_all={flat['rmse_all']:.5f} rmse_miss={flat['rmse_missing'] or float('nan'):.5f} "
                    f"obs_max={flat['obs_max_abs']:.2e} {flat['ms_per_waveform']:.3f} ms/wf")

    bar = progress(total=len(pats) * len(ks_eval), desc="eval", unit="K")
    for pat in pats:
        f = fwd if pat == fwd.pattern else build_forward(cfg["forward"], n, pat)
        for k in ks_eval:
            mask_np = f.mask(k)
            for meth in methods:
                bar.set_postfix_str(f"{pat} K={k} {meth}")
                if meth in INTERPOLATORS:
                    t0 = time.perf_counter()
                    xh = apply_dc_np(INTERPOLATORS[meth](x0_v * mask_np, mask_np), x0_v, mask_np)
                    record(pat, meth, k, 0, 0, [k], xh, time.perf_counter() - t0, mask_np)
                    continue
                if predict is None:
                    skipped.append(dict(pattern=pat, K=k, method=meth, reason="no model"))
                    continue
                if meth == "direct":
                    for draw in draws:
                        t0 = time.perf_counter()
                        xh, nfe, cnt = model_recon("direct", mask_np, k, draw=draw)
                        record(pat, meth, k, 1, nfe, [k], xh, time.perf_counter() - t0, mask_np,
                               dict(mask_pattern_differs_from_training=(pat != train_pattern),
                                    **_spd_extra(spd, draw, cnt)))
                    continue
                if meth not in ("cold", "refresh"):
                    raise ValueError(f"unknown method {meth}")
                if not f.nested or pat != train_pattern:
                    skipped.append(dict(pattern=pat, K=k, method=meth,
                                        reason="non-nested pattern" if not f.nested else
                                        "progressive only evaluated on the training pattern"))
                    continue
                seen_paths = {}
                full = reverse_budget_path(rev_budgets, k, "all")
                for steps, pks, why in reverse_paths(ecfg, rev_budgets, train_budgets, k, n):
                    if pks is None:
                        skipped.append(dict(pattern=pat, K=k, method=meth, reverse_steps=str(steps), reason=why))
                        continue
                    if tuple(pks) in seen_paths:
                        skipped.append(dict(pattern=pat, K=k, method=meth, reverse_steps=str(steps),
                                            reason=f"identical path to reverse_steps={seen_paths[tuple(pks)]}"))
                        continue
                    seen_paths[tuple(pks)] = str(steps)
                    for draw in draws:
                        t0 = time.perf_counter()
                        xh, nfe, cnt = model_recon(meth, mask_np, k, pks, draw=draw)
                        record(pat, meth, k, steps, nfe, pks, xh, time.perf_counter() - t0, mask_np,
                               _spd_extra(spd, draw, cnt) or None, full_path=(pks == full))
            bar.update(1)
    bar.close()
    save_csv(rows, out / "per_waveform_metrics.csv")
    save_csv([{k: v for k, v in r.items() if k != "stats"} for r in summary], out / "summary.csv")
    save_json(dict(summary=summary, skipped=skipped, n_test_waveforms=len(test_idx), unit=ws.unit,
                   spd=(None if spd is None else dict(noise_draws=[("none" if d is None else d) for d in draws],
                                                     eval_bank_sha256=bank_hashes,
                                                     pseudo_value_policy="q-only floor max(u, delta) on m & ~m_obs")),
                   feature_na=fe.na_reason, train_budgets=train_budgets, eval_budgets=ks_eval,
                   reverse_budgets=list(rev_budgets),
                   timing_note=(f"wall clock per (method, K, steps) over the whole evaluation subset, batch {bs}: "
                                "includes degradation, model calls (eval device), inverse normalization and the "
                                "final DC; excludes metrics, feature fits and plotting. Interpolation runs in "
                                f"NumPy/SciPy on CPU. torch CPU threads {torch.get_num_threads()}.")),
              out / "summary.json")
    # figures (SPD stochastic arms: first noise draw only; all draws are in the CSV)
    plot_rows = [r for r in summary if r.get("noise_draw", "none") in ("none", draws[0])]
    for pat in pats:
        plots.error_vs_budget(plot_rows, out / f"rmse_vs_K_{pat}.png", pat, ws.unit)
        plots.nfe_vs_error(plot_rows, out / f"nfe_vs_error_{pat}.png", pat, ws.unit)
    for k in ecfg.get("plot_budgets", []):
        mask_np = fwd.mask(int(k))
        for j in range(keep_plot):
            rec = {name: v[j] for (p, kk, name), v in recon_store.items()
                   if p == fwd.pattern and kk == int(k) and (name in ("linear", "pchip", "direct")
                                                             or name.endswith("@all"))}
            if rec:
                plots.overlay(x0_v[j], mask_np, rec, out / f"overlay_K{k}_wf{j}.png",
                              f"{ws.file[test_idx[j]][:40]} {ws.segment[test_idx[j]]} block {ws.block[test_idx[j]]}"
                              f" — K={k}, pattern {fwd.pattern}", ws.unit)
    return summary, skipped, bank_hashes


def exposure_diagnostic(cfg, ws, norm, fwd, predict, diag_idx, rev_budgets, run_dir, logger, spd=None):
    """Per reverse step: error of predictions from synthetic states vs from teacher-forced true states.

    Uses x0 to build teacher-forced inputs: analysis only, never part of inference.
    SPD: first noise draw; the SAME eps for the generated-state and teacher-forced calls.
    """
    if diag_idx is None or len(diag_idx) == 0 or predict is None or not fwd.nested:
        return []
    idx = diag_idx
    x0 = torch.as_tensor(norm.apply(ws.x[idx]).astype(np.float32))
    rows = []
    for k in progress(sorted(int(k) for k in cfg["eval"]["budgets"]), desc="exposure diagnostic", unit="K",
                      leave=False):
        m_obs = torch.as_tensor(fwd.mask(k))
        pks = reverse_budget_path(rev_budgets, k, "all")
        if len(pks) < 2:
            continue
        path = [(kk, torch.as_tensor(fwd.mask(kk))) for kk in pks]
        y = degrade(x0, m_obs)
        eps = None if spd is None else spd["eps_for"](idx, spd["draws"][0])
        for name, alg in (("cold", cold), ("refresh", refresh)):
            res = alg(_spd_bind(spd, predict, eps, m_obs), y, m_obs, path, return_trajectory=True)
            for step, st in enumerate(res.trajectory):
                m_t = torch.as_tensor(fwd.mask(st["k_t"]))
                # teacher-forced oracle: every active value is a true sample (m_obs=None -> all genuine)
                tf = _spd_bind(spd, predict, eps, None)(degrade(x0, m_t), m_t.expand_as(x0), st["k_t"])
                # error on positions still missing in BOTH inputs (~m_t): isolates the effect of
                # synthetic vs true values at m_t \ m_obs on the remaining predictions
                miss = ~m_t
                e_state = float(torch.sqrt(((st["pred"] - x0)[:, miss] ** 2).mean())) * norm.std
                e_tf = float(torch.sqrt(((tf - x0)[:, miss] ** 2).mean())) * norm.std
                rows.append(dict(method=name, K_obs=k, step=step + 1, k_t=st["k_t"], k_s=st["k_s"],
                                 rmse_missing_at_t_from_state_V=e_state, rmse_missing_at_t_teacher_forced_V=e_tf,
                                 gap_V=e_state - e_tf, n_waveforms=len(idx)))
    save_csv(rows, run_dir / "eval" / "exposure_diagnostic.csv")
    logger.info(f"exposure diagnostic: {len(rows)} rows on {len(idx)} test waveforms")
    return rows


def trajectory_diagnostic(cfg, ws, norm, fwd, predict, test_idx, rev_budgets, train_budgets, train_pattern,
                          run_dir, logger, spd=None):
    """v0.3 evaluation-only metric on the actual reverse trajectory (uses x0: analysis, not inference).

    For every K_obs (eval budgets + held-out), reverse path (eval.reverse_steps and
    eval.nearest_path_nfe), method (refresh, cold) and step j with active budget K_j:
    per-waveform RMSE / MAE over a_j = m_j & ~m_obs (active AND originally unobserved), in
    the data unit, averaged over waveforms; denominator |a_j|, waveform count and the
    max |z_j - y| on m_obs (DC check). Separate from exposure_diagnostic (which scores
    currently INACTIVE positions).
    """
    ecfg = cfg["eval"]
    if not ecfg.get("trajectory_metrics") or predict is None or not fwd.nested:
        return []
    n = ws.n
    x0 = torch.as_tensor(norm.apply(ws.x[test_idx]).astype(np.float32))
    ks = sorted({int(k) for k in ecfg["budgets"]} | {int(k) for k in ecfg.get("heldout_budgets") or []})
    bs = int(ecfg.get("batch_size", 512))
    eps_all = None if spd is None else spd["eps_for"](test_idx, spd["draws"][0])   # SPD: first draw
    rows = []
    for k in progress(ks, desc="trajectory metrics", unit="K", leave=False):
        m_obs = torch.as_tensor(fwd.mask(k))
        seen = {}
        for label, pks, _ in reverse_paths(ecfg, rev_budgets, train_budgets, k, n):
            if pks is None or len(pks) < 2:
                continue
            if tuple(pks) in seen:
                seen[tuple(pks)].append(str(label))
                continue
            seen[tuple(pks)] = [str(label)]
        for pks, labels in seen.items():
            path = [(kk, torch.as_tensor(fwd.mask(kk))) for kk in pks]
            for name, alg in (("refresh", refresh), ("cold", cold)):
                acc = None
                for i in range(0, len(x0), bs):
                    xb = x0[i:i + bs]
                    y = degrade(xb, m_obs)
                    pf = _spd_bind(spd, predict, None if eps_all is None else eps_all[i:i + bs], m_obs)
                    res = alg(pf, y, m_obs, path, return_trajectory=True)
                    per = []
                    for st in res.trajectory:
                        m_j = torch.as_tensor(fwd.mask(st["k_s"]))
                        a = m_j & ~m_obs
                        d = (st["z_s"] - xb)[:, a] * norm.std
                        dc = float((st["z_s"] - y)[:, m_obs].abs().max()) * norm.std if bool(m_obs.any()) else 0.0
                        per.append((st["k_t"], st["k_s"], int(a.sum()), torch.sqrt((d ** 2).mean(dim=1)),
                                    d.abs().mean(dim=1), dc))
                    if acc is None:
                        acc = [[kt, ks_, cnt, [r], [m], dc] for kt, ks_, cnt, r, m, dc in per]
                    else:
                        for slot, (_, _, _, r, m, dc) in zip(acc, per):
                            slot[3].append(r)
                            slot[4].append(m)
                            slot[5] = max(slot[5], dc)
                for step, (kt, ks_, cnt, r, m, dc) in enumerate(acc, start=1):
                    r = torch.cat(r)
                    m = torch.cat(m)
                    rows.append(dict(pattern=train_pattern, method=name, K_obs=k, path=" ".join(map(str, pks)),
                                     path_labels="|".join(labels), nfe=len(pks) - 1, step=step, k_t=kt, K_active=ks_,
                                     final_step=(step == len(pks) - 1), denominator_positions=cnt,
                                     n_waveforms=int(len(r)), rmse_mean=float(r.mean()), rmse_std=float(r.std()),
                                     mae_mean=float(m.mean()), dc_max_abs_err=dc, unit=ws.unit))
    save_csv(rows, run_dir / "eval" / "trajectory_metrics.csv")
    logger.info(f"trajectory metrics: {len(rows)} rows on {len(test_idx)} test waveforms")
    return rows


# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    cfg = load_config(args.config)
    # precedence: config file < smoke block (if train.smoke) < --set overrides < --smoke/--synthetic flags
    probe = copy.deepcopy(cfg)
    apply_overrides(probe, args.set)
    if args.smoke is not None:
        cfg["train"]["smoke"] = bool(args.smoke)
    else:
        cfg["train"]["smoke"] = bool(probe["train"].get("smoke", False))
    smoke_applied = apply_smoke(cfg)
    overrides = apply_overrides(cfg, args.set)
    if args.smoke is not None:
        cfg["train"]["smoke"] = bool(args.smoke)
    if args.synthetic:
        cfg["data"]["source"] = "synthetic"
    tag = f"{cfg['run'].get('tag', 'run')}_{cfg['data']['source']}"
    run_dir = make_run_dir(REPO / cfg["run"]["output"], tag, args.run_id)
    logger = get_logger(run_dir)
    progress_info = set_progress(cfg["run"].get("progress", "auto"), cfg["run"].get("progress_interval", 30))
    t_run = time.perf_counter()
    seed = int(cfg["seed"])
    seed_info = seed_everything(seed, bool(cfg["train"].get("deterministic", True)))
    device, dev_info = resolve_device(cfg["train"].get("device", "auto"))  # TRAINING device
    if cfg["train"].get("cpu_threads"):
        torch.set_num_threads(int(cfg["train"]["cpu_threads"]))
    dev_info["torch_cpu_threads"] = torch.get_num_threads()
    logger.info(f"run_dir={run_dir} device={dev_info} smoke={cfg['train'].get('smoke')} source={cfg['data']['source']}")
    save_yaml(dict(config=cfg, cli_overrides=overrides, smoke_overrides_applied=smoke_applied,
                   checkpoint=str(args.checkpoint) if args.checkpoint else None, track_version=__version__),
              run_dir / "resolved_config.yaml")
    save_json(dict(provenance(REPO), seeds=seed_info, device=dev_info, progress_bars=progress_info),
              run_dir / "provenance.json")

    # ---- data: split first, then train-only statistics ----
    dcfg = copy.deepcopy(cfg["data"])
    if dcfg["source"] == "synthetic":
        ws = synthetic_waveform_set(dcfg, seed)
    else:
        dcfg["root"] = str((REPO / dcfg["root"]) if not Path(dcfg["root"]).is_absolute() else dcfg["root"])
        ws = load_nhf_waveforms(dcfg, seed, logger)
    shash = split_hash(ws)
    (run_dir / "data").mkdir()
    save_csv(ws.manifest_rows(), run_dir / "data" / "split_manifest.csv")
    save_json(dict(ws.report, split_hash=shash, counts=ws.counts(), n_samples=ws.n, unit=ws.unit,
                   file_meta={k: {kk: vv for kk, vv in v.items() if kk != "free_wave_nm"}
                              for k, v in ws.file_meta.items()}), run_dir / "data" / "data_report.json")
    logger.info(f"split counts {ws.counts()} hash={shash[:12]}")
    ti = ws.idx("test")[0]
    same = np.flatnonzero((ws.file == ws.file[ti]) & (ws.block == ws.block[ti]))
    plots.representative_waveforms(ws.x[same], [f"{ws.segment[i]}" for i in same],
                                   run_dir / "data" / "representative_waveform.png",
                                   f"{ws.file[ti][:48]} block {ws.block[ti]} (row {ws.row[ti]}, col {ws.col[ti]})"
                                   + (" [SYNTHETIC]" if dcfg["source"] == "synthetic" else ""), ws.unit)
    norm = AffineNorm.fit(ws.x[ws.idx("train")])
    save_json(norm.to_dict(), run_dir / "data" / "normalization.json")
    n = ws.n
    # v0.4 SPD input encoding (legacy -> None everywhere; P0 code path unchanged)
    enc_cfg = resolve_encoding_cfg(cfg["model"].get("input_encoding"))
    spd_bounds = None
    if enc_cfg["mode"] != "legacy":
        if cfg["train"].get("state_mode", "teacher_forced") != "teacher_forced" and not args.checkpoint:
            raise ValueError("SPD input encoding is implemented for train.state_mode=teacher_forced only")
        spd_bounds = check_bounds(ws, enc_cfg, dcfg["source"])
        logger.info(f"SPD encoding {enc_cfg}; bounds check {spd_bounds}")

    # ---- evaluation / validation / diagnostic subsets: whole F/B position groups, seeded ----
    segs = list(dict.fromkeys(str(s) for s in ws.segment))
    seg_order = [s for s in (cfg["data"].get("segments") or segs) if s in segs] or segs
    subset_infos = {}
    ecfg = cfg["eval"]
    if ecfg.get("subset_manifest"):
        test_idx, tinfo = load_subset_manifest(ws, REPO / ecfg["subset_manifest"]
                                               if not Path(ecfg["subset_manifest"]).is_absolute()
                                               else ecfg["subset_manifest"])
        if set(ws.split[test_idx]) != {"test"}:
            raise ValueError("eval.subset_manifest contains non-test rows")
    else:
        test_idx, tinfo = select_group_subset(ws, ws.idx("test"), ecfg.get("max_test_waveforms"),
                                              int(ecfg.get("subset_seed", seed)), seg_order, "test_eval")
    subset_infos["test_eval"] = tinfo
    val_idx, vinfo = select_group_subset(ws, ws.idx("val"), cfg["train"].get("val_max_waveforms"),
                                         int(cfg["train"].get("subset_seed", seed)), seg_order, "validation")
    subset_infos["validation"] = vinfo
    dcap = ecfg.get("diagnostic_max_waveforms")
    diag_idx = None
    if dcap:  # diagnostic: groups drawn from the evaluation subset only
        diag_idx, dinfo = select_group_subset(ws, test_idx, int(dcap), int(ecfg.get("subset_seed", seed)),
                                              seg_order, "diagnostic")
        subset_infos["diagnostic"] = dinfo
    (run_dir / "data" / "subsets").mkdir()
    for name, info in subset_infos.items():
        save_csv(info["rows"], run_dir / "data" / "subsets" / f"{name}.csv")
        logger.info(f"subset {name}: {info['n_waveforms']} waveforms segments={info.get('segment_counts')} "
                    f"files={info.get('file_counts')} hash={info['hash'][:12]}")
    save_json(dict(split_hash=shash, segments=seg_order,
                   policy=("whole position groups (file, storage block) with every segment; n_groups = "
                           "floor(cap / n_segments), remainder dropped; seeded choice without replacement over "
                           "groups sorted by (file, block); cap=null -> all complete groups"),
                   subsets={k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in subset_infos.items()}),
              run_dir / "data" / "subsets.json")

    # ---- forward ----
    fwd = build_forward(cfg["forward"], n)
    eval_ks = sorted({int(k) for k in ecfg["budgets"]} | {int(k) for k in ecfg.get("heldout_budgets") or []})
    fchecks = forward_artifacts(cfg, n, fwd, ws, eval_ks, run_dir, logger)
    rev_budgets = sorted({int(k) for k in (ecfg.get("reverse_budgets") or fwd.schedule.budgets)} | {n},
                         reverse=True)
    if rev_budgets[-1] < 1:
        raise ValueError("eval.reverse_budgets must be positive")

    # ---- model: train or load ----
    model_methods = {"direct", "cold", "refresh"} & set(ecfg["methods"])
    if args.train_only:
        model_methods = model_methods or {"train_only"}     # always train in --train-only
    predict, train_info, train_budgets, train_pattern = None, None, training_budgets(fwd, cfg["train"]), fwd.pattern
    ckpt_meta, eval_dev_info = None, None
    if model_methods:
        cond_mode = cfg["model"].get("cond", "log_budget")
        if args.checkpoint:
            ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            ckpt_meta = load_meta(ck)
            # every mismatch (N, split, norm, model cfg, pattern, schedule/K_min, cond, same-K mask/c(K)) -> error
            check_compat(ckpt_meta, n=n, fwd=fwd, cond_mode=cond_mode, model_cfg=cfg["model"], norm=norm,
                         split_hash=shash, eval_budgets=sorted(set(eval_ks) | set(rev_budgets)))
            model = build_model(ckpt_meta["model"]["cfg"], n)
            model.load_state_dict(ck["model_state"])
            enc_m = spd_encoder_of(model)
            if enc_m is not None and not (np.isclose(float(enc_m.norm_mean), norm.mean)
                                          and np.isclose(float(enc_m.norm_std), norm.std)):
                raise ValueError("SPD encoder normalization in the checkpoint differs from the train statistics")
            spd_sched_loaded = check_spd_schedule(ck, model)   # learned alpha comes from the weights
            train_budgets = [int(k) for k in ckpt_meta["train"]["budgets"]]
            train_pattern = ckpt_meta["forward"]["pattern"]
            train_info = dict(loaded_checkpoint=str(args.checkpoint),
                              loaded_checkpoint_sha256=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
                              epoch=ck["epoch"], val_score=ck["val_score"],
                              checkpoint_meta=ckpt_meta, n_params=count_parameters(model),
                              spd_schedule_loaded=spd_sched_loaded)
            logger.info(f"loaded checkpoint {args.checkpoint} (epoch {ck['epoch']}, {ckpt_meta['ckpt_version']})")
        else:
            model = build_model(cfg["model"], n).to(device)
            if spd_encoder_of(model) is not None:
                spd_encoder_of(model).set_norm(norm.mean, norm.std)   # train-only statistics
            val_eps = None
            if enc_cfg["mode"] == "negative_noise":   # fixed validation bank (draw 0, separate seed)
                val_eps = noise_bank(ws_keys(ws, val_idx), n, seed + VAL_NOISE_SEED_OFFSET, 0, enc_cfg["eps_floor"])
            data_prov = dict(source=cfg["data"]["source"], files=sorted(set(str(f) for f in ws.file)),
                             segments=seg_order, counts=ws.counts(), validation_subset_hash=vinfo["hash"])
            prov = provenance(REPO)
            meta = build_meta(model, cfg["model"], n, fwd, train_budgets, cfg["train"], cond_mode, norm.to_dict(),
                              shash, data_prov, seed, {k: prov.get(k) for k in ("commit", "dirty", "branch")})
            logger.info(f"model {resolve_model_cfg(cfg['model'])} params={count_parameters(model):,}")
            train_info = train_model(model, norm.apply(ws.x[ws.idx("train")]).astype(np.float32),
                                     norm.apply(ws.x[val_idx]).astype(np.float32), fwd, cfg["train"],
                                     cond_mode, run_dir, device, seed, _clean(dict(meta=meta)), logger,
                                     val_eps=val_eps)
            save_json(train_info, run_dir / "train_history.json")
            plots.training_curve(train_info["history"], run_dir / "training_curve.png")
            ck = torch.load(train_info["best_checkpoint"], map_location="cpu", weights_only=True)
            ckpt_meta = load_meta(ck)
            model.load_state_dict(ck["model_state"])
            train_info["spd_schedule_loaded"] = check_spd_schedule(ck, model)
            logger.info(f"selected best checkpoint epoch {ck['epoch']} by validation only"
                        + (f" (alpha={train_info['spd_schedule_loaded']['alpha']:.6f})"
                           if train_info["spd_schedule_loaded"] else ""))
        model.eval()
        eval_device, eval_dev_info = resolve_device(ecfg.get("device", "cpu"))
        model = model.to(eval_device)
        # conditioning ALWAYS from the checkpoint metadata (training N, K_min, mode)
        cnd = ckpt_meta["cond"]
        predict = make_predict_fn(model, cnd["n"], cnd["k_min"], cnd["mode"])
        save_yaml(dict(checkpoint_effective=dict(model=ckpt_meta["model"], cond=cnd,
                                                  encoding=ckpt_meta.get("encoding"),
                                                  forward={k: v for k, v in ckpt_meta["forward"].items()
                                                           if k != "order"},
                                                  train=ckpt_meta["train"], split_hash=ckpt_meta["split_hash"]),
                       eval_reverse_budgets=rev_budgets), run_dir / "effective_model_config.yaml")

    # ---- evaluation (skipped entirely with --train-only: no test metric is computed) ----
    spd, spd_summary = None, None
    enc_eval = spd_encoder_of(model) if predict is not None else None
    if args.train_only:
        spd_summary = None if enc_eval is None else dict(encoding=describe_encoding(enc_eval.cfg, seed),
                                                         bounds_check=spd_bounds,
                                                         schedule_effective=schedule_state(enc_eval))
        save_json(dict(run_dir=str(run_dir), seconds=time.perf_counter() - t_run, train_device=dev_info,
                       evaluation_performed=False, metric_scope="none (--train-only: validation-based training only)",
                       data_source=cfg["data"]["source"], smoke=cfg["train"].get("smoke"), counts=ws.counts(),
                       split_hash=shash, subset_hashes={k: v["hash"] for k, v in subset_infos.items()},
                       subset_counts={k: dict(n_waveforms=v["n_waveforms"], segments=v.get("segment_counts"),
                                              files=v.get("file_counts")) for k, v in subset_infos.items()},
                       forward_checks=fchecks, train=train_info, train_budgets=train_budgets,
                       model=ckpt_meta["model"], encoding=ckpt_meta.get("encoding", dict(mode="legacy")),
                       spd=spd_summary, n_summary_rows=0, n_skipped=0, n_exposure_rows=0, n_trajectory_rows=0,
                       rerun_command=("git checkout <commit> && conda run -n microscopy python "
                                      "experiments/01_progressive_benchmark.py " + " ".join(sys.argv[1:])),
                       evaluation_scope="not evaluated"), run_dir / "run_summary.json")
        logger.info(f"train-only: no test evaluation. done in {time.perf_counter() - t_run:.1f}s -> {run_dir}")
        return
    if enc_eval is not None:
        e_cfg = enc_eval.cfg
        draws = [int(d) for d in (ecfg.get("spd_noise_draws") or [0])] if enc_eval.needs_eps else [None]
        base = seed + EVAL_NOISE_SEED_OFFSET

        def eps_for(idx, draw, _floor=e_cfg.get("eps_floor"), _n=n):
            return None if draw is None else noise_bank(ws_keys(ws, idx), _n, base, draw, _floor)
        spd = dict(encoder=enc_eval, draws=draws, eps_for=eps_for)
        spd_summary = dict(encoding=describe_encoding(e_cfg, seed), bounds_check=spd_bounds,
                           schedule_effective=schedule_state(enc_eval), noise_draws=draws,
                           eval_noise_seed_base=base if enc_eval.needs_eps else None, rng_algorithm=RNG_ALGORITHM,
                           eval_bank_key="sha256('spd-eps-v1|base|draw|file|segment|block')[:8] per test row",
                           diagnostics_draw=draws[0])
    summary, skipped, bank_hashes = run_eval(cfg, ws, norm, fwd, predict, train_budgets, train_pattern, test_idx,
                                             rev_budgets, run_dir, logger, spd)
    if spd_summary is not None:
        spd_summary["eval_bank_sha256"] = bank_hashes
    exposure = exposure_diagnostic(cfg, ws, norm, fwd, predict, diag_idx, rev_budgets, run_dir, logger, spd)
    traj = trajectory_diagnostic(cfg, ws, norm, fwd, predict, test_idx, rev_budgets, train_budgets, train_pattern,
                                 run_dir, logger, spd)
    rerun = ("git checkout <commit> && conda run -n microscopy python experiments/01_progressive_benchmark.py "
             + " ".join(sys.argv[1:]))
    save_json(dict(run_dir=str(run_dir), seconds=time.perf_counter() - t_run, train_device=dev_info,
                   evaluation_performed=True, metric_scope="test evaluation subset",
                   eval_device=eval_dev_info, data_source=cfg["data"]["source"], smoke=cfg["train"].get("smoke"),
                   counts=ws.counts(), split_hash=shash,
                   subset_hashes={k: v["hash"] for k, v in subset_infos.items()},
                   subset_counts={k: dict(n_waveforms=v["n_waveforms"], segments=v.get("segment_counts"),
                                          files=v.get("file_counts")) for k, v in subset_infos.items()},
                   forward_checks=fchecks, train=train_info, train_budgets=train_budgets,
                   eval_reverse_budgets=rev_budgets,
                   model=None if ckpt_meta is None else ckpt_meta["model"],
                   encoding=None if ckpt_meta is None else ckpt_meta.get("encoding", dict(mode="legacy")),
                   spd=spd_summary,
                   n_summary_rows=len(summary), n_skipped=len(skipped), n_exposure_rows=len(exposure),
                   n_trajectory_rows=len(traj),
                   rerun_command=rerun,
                   comparability_note=("v0.2 evaluation subsets are seeded whole-position groups; numbers are "
                                       "not comparable with v0.1 runs that used test_idx[:cap]"),
                   evaluation_scope=("synthetic pipeline test" if cfg["data"]["source"] == "synthetic" else
                                     "exploratory / in-file (spatial block split of an explored file)"
                                     if cfg["data"]["split"]["mode"] == "spatial_block" else "file holdout")),
              run_dir / "run_summary.json")
    logger.info(f"done in {time.perf_counter() - t_run:.1f}s -> {run_dir}")


if __name__ == "__main__":
    main()
