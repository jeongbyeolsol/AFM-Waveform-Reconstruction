"""Spatial / SCSE Stage 0.5: predicted interpolation-residual similarity (instruction.md, 2026-12-17).

Stages (resumable; a stage is recorded in completed.tsv only after it finished):
  prepare  verify the Stage 0 contract (manifests / label map / masks / normalization / POD hashes,
           NHF metadata, geometry), smoke subset, OOF fold assignment        -> data/
  fit-p    point-wise P on Stage 0 train centers (F + B), fixed milestones   -> p_train/ (+ checkpoints in runs/)
  oof      2-fold spatial-block cross-fitted P models (fresh init)            -> p_train/
  analyze  P caches -> descriptors (RAW, RES, POD8, P-RES, LOO-RES; ORACLE-E diagnostic) -> analyses ->
           Probe A / Probe B ridge probes -> figures, summary.md, checks.json
Usage:
  python experiments/spatial_stage05.py --mode smoke|pilot [--stage all|fit-p|oof|analyze] [--resume RUN_DIR]
         [--set key=value ...] [--no-oracle] [--run-id ID]
  python experiments/spatial_stage05.py --compare-runs RUN_A RUN_B
Outputs: results/spatial/stage05/<run_id>/ ; caches / checkpoints: runs/spatial/stage05/<run_id>/ (git-ignored).
No test waveform is read and no test metric is computed. Exit: 0 ok, 1 failed invariant, 3 contract
blocker, 4 resume refused.
"""
from __future__ import annotations

import argparse
import copy
import csv
import gzip
import hashlib
import json
import logging
import math
import resource
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from src.progressive.data import AffineNorm  # noqa: E402
from src.progressive.train import resolve_device  # noqa: E402
from src.progressive.utils import (apply_overrides, get_logger, load_config, provenance, save_csv,  # noqa: E402
                                   save_json, save_yaml, set_dotted, set_progress)
from src.spatial import __version__  # noqa: E402
from src.spatial import plots_stage05 as PL  # noqa: E402
from src.spatial.data import SPLIT_CODE, BlockReader, sha256_array  # noqa: E402
from src.spatial.p_residual import (PPredictor, PredictionCache, assign_folds, fold_training_centers,  # noqa: E402
                                    load_p, min_chebyshev, norm_hash, p_forward, train_p)
from src.spatial.probes import center_metrics  # noqa: E402
from src.spatial.residual_similarity import (TIE_RULE, auc_local_vs_random, block_bootstrap_pearson_diff,  # noqa: E402
                                             corr_stats, finite_mean, loo_residual, neighbor_ranking, quantiles)
from src.spatial.similarity import PODBasis, REASONS, cosine  # noqa: E402
from src.spatial.sparse import SparseView  # noqa: E402
from src.spatial.stage05 import (DESCS, NQ, ORACLE, arm_features, arm_predict, build_kctx, comparisons,  # noqa: E402
                                 context_specs, fit_arm, load_contract, operational_chunk, oracle_chunk,
                                 oracle_full_fit_strata, paired_rows, primary_ranking, probe_arms, r_slots, require_oof,
                                 weight_context)

STAGES = ("prepare", "fit-p", "oof", "analyze")
VOLATILE = ("seconds", "time", "rss", "run_id", "path", "dir", "started", "finished", "elapsed", "utc", "argv",
            "cwd", "executable", "provenance", "throughput", "memory", "bytes", "checkpoint")
# checkpoint FILE hashes embed run metadata (run_id); determinism is compared on `weights_sha256` instead
VOLATILE_EXACT = ("sha256", "ckpt_sha256", "checkpoint_sha256")


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(REPO / "configs" / "spatial_stage05.yaml"))
    p.add_argument("--mode", choices=("smoke", "pilot"))
    p.add_argument("--stage", choices=("all",) + STAGES[1:], default="all")
    p.add_argument("--run-id")
    p.add_argument("--resume")
    p.add_argument("--set", action="append", default=[], dest="overrides")
    p.add_argument("--no-oracle", action="store_true")
    p.add_argument("--compare-runs", nargs=2, metavar=("RUN_A", "RUN_B"))
    a = p.parse_args(argv)
    if not a.compare_runs and not a.mode:
        p.error("--mode smoke|pilot is required (no default heavy run)")
    return a


# ---------------------------------------------------------------------------
# rerun comparison (deterministic outputs; volatile fields ignored)
# ---------------------------------------------------------------------------
def _strip(obj):
    if isinstance(obj, dict):
        return {k: _strip(v) for k, v in obj.items()
                if not any(t in k.lower() for t in VOLATILE) and k.lower() not in VOLATILE_EXACT}
    if isinstance(obj, list):
        return [_strip(v) for v in obj]
    return obj


def _table(path: Path):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf-8", newline="") as fp:
        rows = list(csv.DictReader(fp))
    return [{k: v for k, v in r.items() if not any(t in k.lower() for t in VOLATILE) and k.lower() not in VOLATILE_EXACT}
            for r in rows]


def compare_runs(a: Path, b: Path) -> dict:
    skip = {"run_summary.json", "provenance.json", "rerun_compare.json", "run_state.json"}
    files = sorted(p.relative_to(a) for p in a.rglob("*") if p.is_file() and p.suffix in (".csv", ".json", ".gz", ".npz"))
    res, ok = {}, True
    for rel in files:
        if rel.name in skip:
            continue
        pa, pb = a / rel, b / rel
        if not pb.exists():
            res[str(rel)], ok = "missing in B", False
            continue
        if rel.suffix == ".json":
            same = _strip(json.loads(pa.read_text())) == _strip(json.loads(pb.read_text()))
        elif rel.suffix == ".npz":
            za, zb = np.load(pa), np.load(pb)
            same = set(za.files) == set(zb.files) and all(np.array_equal(za[k], zb[k], equal_nan=True) for k in za.files)
        else:
            same = _table(pa) == _table(pb)
        res[str(rel)] = "identical" if same else "DIFFERENT"
        ok &= same
    return dict(run_a=str(a), run_b=str(b), files_compared=len(res), identical=ok, excluded_fields=list(VOLATILE) + [f"={k}" for k in VOLATILE_EXACT],
                result=res)


# ---------------------------------------------------------------------------
def code_sha256() -> str:
    h = hashlib.sha256()
    files = sorted((REPO / "src" / "spatial").glob("*.py")) + sorted((REPO / "src" / "progressive").glob("*.py")) + [
        Path(__file__).resolve()]
    for f in files:
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def resolve_config(args) -> tuple[dict, list]:
    cfg = load_config(args.config)
    applied = []
    for k, v in ((cfg.get("modes") or {}).get(args.mode) or {}).items():
        set_dotted(cfg, k, copy.deepcopy(v))
        applied.append({k: v})
    applied += apply_overrides(cfg, args.overrides)
    if args.no_oracle:
        cfg["oracle"]["enabled"] = False
        applied.append({"oracle.enabled": False})
    return cfg, applied


def cfg_sha(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()


def contract_digest(ct, folds) -> str:
    d = dict(hashes=ct.hashes, checks=ct.checks, subset=ct.subset, budgets=ct.budgets, primary=ct.primary,
             fold_map=sha256_array(folds["fold_map"]), norm=[ct.norm.mean, ct.norm.std])
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()


def p_forward_cfg(cfg: dict, ct) -> dict:
    pf = dict(cfg["p_forward"])
    if ct.source == "synthetic":
        pf["budgets"] = list(pf["synthetic_budgets"])
        pf["steps"] = len(pf["budgets"]) - 1
    pf.pop("synthetic_budgets", None)
    return pf


def fold_info(ct, cfg) -> dict:
    tr = ct.sel.idx("train")
    return assign_folds(ct.labels, ct.block_size, ct.sel.block[tr], int(cfg["oof"]["folds"]), int(cfg["oof"]["fold_seed"]),
                        SPLIT_CODE["train"])


def rget(reader, seg: str, blocks: np.ndarray) -> np.ndarray:
    """ensure (dedup, sorted, guarded read) + get: float32 [..., N] V."""
    reader.ensure(np.unique(blocks))
    return reader.get(seg, blocks)


def read_centers(reader, ct, split: str) -> np.ndarray:
    """[S * C_split, N] float64 V, segment-major (all F rows, then all B rows)."""
    b = ct.sel.block[ct.sel.idx(split)]
    x = np.concatenate([rget(reader, s, b) for s in ct.segments]).astype(np.float64)
    if not np.isfinite(x).all():
        raise ValueError(f"non-finite {split} center waveform (Stage 0 QC contract broken)")
    return x


def make_reader(ct, cfg) -> BlockReader:
    return BlockReader(ct.path, ct.info, ct.segments, ct.labels, (SPLIT_CODE["train"], SPLIT_CODE["val"]),
                       int(cfg["data"]["read_slab_blocks"]), cfg["data"]["out_of_range"])


def device_of(cfg) -> tuple[torch.device, dict]:
    if cfg["p_train"].get("cpu_threads"):
        torch.set_num_threads(int(cfg["p_train"]["cpu_threads"]))
    dev, info = resolve_device(cfg["p_train"].get("device", "auto"))
    info["torch_cpu_threads"] = torch.get_num_threads()
    info["torch"] = torch.__version__
    info["deterministic_algorithms"] = bool(cfg["p_train"].get("deterministic", True))
    if info.get("fallback_reason"):
        info["warning"] = "GPU requested via auto but unavailable -> CPU fallback (see fallback_reason)"
    return dev, info


# ---------------------------------------------------------------------------
# stage: prepare
# ---------------------------------------------------------------------------
def stage_prepare(ct, cfg, folds, fwd, run_dir: Path, log) -> dict:
    sel = ct.sel
    s0prov = json.loads((ct.stage0_dir / "provenance.json").read_text())
    p_masks = {k: bool(np.array_equal(fwd.mask(k), ct.masks[k])) for k in ct.budgets if k in fwd.schedule.budgets}
    eval_ok = [int(k) for k in cfg["eval"]["budgets"]] == ct.budgets and [int(k) for k in cfg["eval"]["primary"]] == ct.primary
    save_json(dict(stage0_run_dir=str(ct.stage0_dir.relative_to(REPO) if ct.stage0_dir.is_relative_to(REPO) else ct.stage0_dir),
                   stage0_run_id=ct.stage0_dir.name, stage0_commit=s0prov.get("commit"), stage0_dirty=s0prov.get("dirty"),
                   stage0_source=ct.source, nhf=str(ct.path.name), hashes=ct.hashes, contract_checks=ct.checks,
                   subset=ct.subset, full_manifest_counts=ct.full_counts,
                   used_counts=dict(train_groups=int(len(sel.idx("train"))), val_groups=int(len(sel.idx("val"))),
                                    segments=ct.segments),
                   p_forward_masks_match_stage0=p_masks, eval_budgets_match_stage0=eval_ok,
                   geometry=dict(geometry_ok=ct.geometry["geometry_ok"], fb_pairing_ok=ct.geometry["fb_pairing_ok"])),
              run_dir / "data" / "stage0_reference.json")
    cidx = ct.subset["stage0_center_index"] if ct.subset else list(range(len(sel.block)))
    fm = folds["fold_map"].ravel()
    save_csv([dict(center_index=i, stage0_center_index=int(cidx[i]), split=sel.split[i], row=int(sel.row[i]),
                   col=int(sel.col[i]), block=int(sel.block[i]), fold=int(fm[sel.block[i]]) if sel.split[i] == "train" else "")
              for i in range(len(sel.block))], run_dir / "data" / "center_manifest_used.csv")
    save_csv([dict(K=k, n_observed=int(ct.masks[k].sum()), mask_sha256=ct.hashes["masks"][k],
                   matches_p_forward=p_masks.get(k), in_p_training_budgets=k in fwd.schedule.budgets,
                   indices=" ".join(map(str, np.flatnonzero(ct.masks[k]).tolist()))) for k in ct.budgets],
             run_dir / "data" / "masks.csv")
    tr = sel.idx("train")
    rows = []
    for f in range(folds["n_folds"]):
        tc = fold_training_centers(folds["fold_map"], sel.block[tr], f, int(cfg["oof"]["buffer"]))
        rows.append(dict(fold=f, predicted_train_centers=int(tc["predicted_centers"].size),
                         training_centers=int(tc["keep"].size), removed_by_buffer=int(tc["removed_buffer"].size),
                         other_fold_centers=tc["n_other"]))
    save_csv(folds["table"], run_dir / "data" / "fold_manifest.csv")
    save_json(dict(rule=folds["rule"], seed=folds["seed"], n_folds=folds["n_folds"], block_size=folds["block_size"],
                   buffer=int(cfg["oof"]["buffer"]), centers_per_fold=folds["centers_per_fold"], per_fold=rows,
                   fold_map_sha256=sha256_array(folds["fold_map"]),
                   note="fold of a position = fold of its split block; F and B share the XY fold"),
              run_dir / "data" / "fold_summary.json")
    save_json(dict(ct.norm.to_dict(), role="Stage 0 common normalization (z features, Probe targets / sigma)",
                   source_file=str(ct.stage0_dir.name) + "/data/normalization.json"), run_dir / "data" / "normalization.json")
    log(f"prepare: contract_ok={ct.checks['stage0_contract_ok']} masks_vs_P={p_masks} folds={rows}")
    return dict(p_masks=p_masks, eval_ok=eval_ok, fold_rows=rows)


# ---------------------------------------------------------------------------
# stage: fit-p (full P) and oof
# ---------------------------------------------------------------------------
def direct_rows(pred: PPredictor, x: np.ndarray, ct, model: str, epoch: int, split: str) -> list[dict]:
    rows = []
    for k in ct.budgets:
        view = SparseView.observe(x[:, None, :], ct.masks[k])
        xh = pred.predict(view)["xhat"][:, 0]
        m = center_metrics(xh, x, ct.masks[k])
        m.pop("_sq")
        rows.append(dict(model=model, epoch=epoch, split=split, K=k, **m, missing_rmse_mV=m["missing_rmse"] * 1e3))
    return rows


def stage_fit_p(ct, cfg, fwd, run_dir, raw_dir, log, meta) -> dict:
    reader = make_reader(ct, cfg)
    x_tr, x_va = read_centers(reader, ct, "train"), read_centers(reader, ct, "val")
    checks = {}
    if ct.subset is None:
        nr = AffineNorm.fit(x_tr)
        pod = PODBasis.fit(x_tr, ct.pod.basis.shape[1])
        checks["stage0_norm_recomputed_equal"] = bool(math.isclose(nr.mean, ct.norm.mean, rel_tol=1e-12, abs_tol=1e-15)
                                                     and math.isclose(nr.std, ct.norm.std, rel_tol=1e-12))
        checks["stage0_pod_recomputed_equal"] = bool(np.allclose(pod.basis, ct.pod.basis, atol=1e-9)
                                                    and np.allclose(pod.mean, ct.pod.mean, atol=1e-12))
    else:
        checks["stage0_norm_recomputed_equal"] = "N/A: smoke subset (Stage 0 statistics were fitted on the full manifest)"
        checks["stage0_pod_recomputed_equal"] = checks["stage0_norm_recomputed_equal"]
    dev, dinfo = device_of(cfg)
    log(f"fit-p: device {dinfo}")
    out = raw_dir / "p" / "full"
    res = train_p("full", x_tr, x_va, cfg, fwd, out, dev, int(cfg["seed"]), logging.getLogger("spatial05"), meta)
    sm = res["summary"]
    rows = []
    for e, m in sorted(sm["milestones"].items()):
        model, _ = load_p(m["path"], cfg["p_model"], ct.n, dev, m["sha256"])
        pred = PPredictor(model, AffineNorm(**{k: sm["norm"][k] for k in ("mean", "std", "n_values")}), fwd,
                          cfg["p_model"]["cond"], dev, int(cfg["p_train"]["infer_batch"]))
        rows += direct_rows(pred, x_va, ct, "full", e, "val")
        rows += direct_rows(pred, x_tr, ct, "full", e, "train_in_sample (diagnostic)")
    save_csv(rows, run_dir / "p_train" / "milestone_metrics.csv")
    save_csv(res["history"], run_dir / "p_train" / "full_history.csv")
    save_json(dict(sm, device=dinfo, checks=checks), run_dir / "p_train" / "full_summary.json")
    reader.close()
    log(f"fit-p: done ({sm['train_seconds']:.1f}s, {sm['optimizer_updates']} updates); val direct: "
        + ", ".join(f"e{r['epoch']} K{r['K']}={r['missing_rmse_mV']:.2f}mV" for r in rows if r["split"] == "val"))
    return checks


def stage_oof(ct, cfg, fwd, folds, run_dir, raw_dir, log, meta) -> dict:
    reader = make_reader(ct, cfg)
    sel = ct.sel
    tr = sel.idx("train")
    dev, dinfo = device_of(cfg)
    ms = cfg["oof"]["model_seed"]
    seed = int(cfg["seed"]) if ms == "same" else int(ms)
    out = []
    for f in range(folds["n_folds"]):
        tc = fold_training_centers(folds["fold_map"], sel.block[tr], f, int(cfg["oof"]["buffer"]))
        if tc["keep"].size == 0 or tc["predicted_centers"].size == 0:
            raise RuntimeError(f"fold {f}: empty training ({tc['keep'].size}) or predicted ({tc['predicted_centers'].size}) set")
        x_fit = np.concatenate([rget(reader, s, tc["keep"]) for s in ct.segments]).astype(np.float64)
        x_log = np.concatenate([rget(reader, s, tc["predicted_centers"]) for s in ct.segments]).astype(np.float64)
        res = train_p(f"fold{f}", x_fit, x_log, cfg, fwd, raw_dir / "p" / f"fold{f}", dev, seed,
                      logging.getLogger("spatial05"), dict(meta, fold=f, training_center_blocks_sha256=sha256_array(tc["keep"])))
        save_csv(res["history"], run_dir / "p_train" / f"fold{f}_history.csv")
        save_json(dict(res["summary"], device=dinfo, fold=f, training_center_blocks_sha256=sha256_array(tc["keep"]),
                       n_training_centers=int(tc["keep"].size), n_removed_buffer=int(tc["removed_buffer"].size),
                       logging_set="held-out fold train centers (curve only; no selection)"),
                  run_dir / "p_train" / f"fold{f}_summary.json")
        out.append(dict(fold=f, training_centers=int(tc["keep"].size), removed_buffer=int(tc["removed_buffer"].size),
                        updates=res["summary"]["optimizer_updates"], seconds=res["summary"]["train_seconds"]))
        log(f"oof: fold {f} trained on {tc['keep'].size} centers ({tc['removed_buffer'].size} removed by buffer)")
    reader.close()
    full = json.loads((run_dir / "p_train" / "full_summary.json").read_text()) if (run_dir / "p_train" / "full_summary.json").exists() else None
    save_json(dict(folds=out, full_updates=None if full is None else full["optimizer_updates"], model_seed=seed,
                   note="same epochs as full P; fewer samples -> fewer optimizer updates (reported, not equalized)"),
              run_dir / "p_train" / "oof_summary.json")
    return {}


# ---------------------------------------------------------------------------
# stage: analyze
# ---------------------------------------------------------------------------
def load_predictors(cfg, ct, fwd, run_dir, dev) -> dict:
    out = {}
    fs = json.loads((run_dir / "p_train" / "full_summary.json").read_text())
    for e, m in fs["milestones"].items():
        model, inf = load_p(m["path"], cfg["p_model"], ct.n, dev, m["sha256"])
        out[("full", int(e))] = (PPredictor(model, AffineNorm(**{k: fs["norm"][k] for k in ("mean", "std", "n_values")}),
                                            fwd, cfg["p_model"]["cond"], dev, int(cfg["p_train"]["infer_batch"])), inf, fs)
    pe = int(cfg["p_train"]["primary_epoch"])
    for f in range(int(cfg["oof"]["folds"])):
        s = json.loads((run_dir / "p_train" / f"fold{f}_summary.json").read_text())
        m = s["milestones"][str(pe)]
        model, inf = load_p(m["path"], cfg["p_model"], ct.n, dev, m["sha256"])
        out[(f"fold{f}", pe)] = (PPredictor(model, AffineNorm(**{k: s["norm"][k] for k in ("mean", "std", "n_values")}),
                                            fwd, cfg["p_model"]["cond"], dev, int(cfg["p_train"]["infer_batch"])), inf, s)
    return out


def build_ehat(pred: PPredictor, reader, seg: str, blocks: np.ndarray, k: int, mask: np.ndarray, stats: dict,
               chunk: int = 4096) -> np.ndarray:
    """ehat[J] float32 [len(blocks), N-K] from sparse views; records DC exactness."""
    J = np.flatnonzero(~mask)
    out = np.empty((len(blocks), J.size), np.float32)
    for i in range(0, len(blocks), chunk):
        x = reader.get(seg, blocks[i:i + chunk]).astype(np.float64)
        view = SparseView.observe(x[:, None, :], mask)
        p = pred.predict(view)
        stats["max_abs_ehat_observed"] = max(stats.get("max_abs_ehat_observed", 0.0),
                                             float(np.abs(p["ehat"][:, 0][:, view.idx]).max()))
        stats["xhat_observed_exact"] = stats.get("xhat_observed_exact", True) and bool(
            np.array_equal(p["xhat"][:, 0][:, view.idx], view.values[:, 0]))
        stats["finite"] = stats.get("finite", True) and bool(np.isfinite(p["ehat"]).all())
        out[i:i + chunk] = p["ehat"][:, 0][:, J]
    stats["rows"] = stats.get("rows", 0) + len(blocks)
    return out


def stage_analyze(ct, cfg, fwd, folds, run_dir, raw_dir, log, tag) -> dict:
    t_all = time.perf_counter()
    timings = {}
    sel = ct.sel
    segs = ct.segments
    S, C, N = len(segs), len(sel.block), ct.n
    oracle_on = bool(cfg["oracle"]["enabled"])
    thr = float(cfg["similarity"]["norm_threshold"])
    beta = float(cfg["probe"]["softmax_beta"])
    lam, floor = float(cfg["probe"]["ridge_lambda"]), float(cfg["probe"]["scale_floor"])
    sigma = ct.norm.std
    primary_epoch = int(cfg["p_train"]["primary_epoch"])
    milestones = sorted(int(e) for e in cfg["p_train"]["save_epochs"] if int(e) <= int(cfg["p_train"]["epochs"]))
    seed = int(cfg["seed"])
    bcfg = cfg["probe"]["bootstrap"]
    reader = make_reader(ct, cfg)
    allb = np.concatenate([sel.block[:, None], sel.local_blocks, sel.random_blocks], 1)       # [C, 49]
    t0 = time.perf_counter()
    reader.ensure(np.unique(allb))
    timings["read"] = time.perf_counter() - t0
    dev, dinfo = device_of(cfg)
    preds = load_predictors(cfg, ct, fwd, run_dir, dev)

    # ---- unique positions, folds, caches ---------------------------------------------------------
    split_c = sel.split
    uniq = {s: np.unique(allb[split_c == s]) for s in ("train", "val")}
    pos = np.zeros((C, 49), np.int64)
    for s in ("train", "val"):
        m = split_c == s
        pos[m] = np.searchsorted(uniq[s], allb[m])
    fm = folds["fold_map"].ravel()
    fold_pos = fm[uniq["train"]]
    oof_cover = bool((fold_pos >= 0).all())
    cache = PredictionCache(raw_dir / "cache")
    cstats: dict = {}
    t0 = time.perf_counter()
    caches: dict = {}
    for seg in segs:
        for k in ct.budgets:
            mh = ct.hashes["masks"][k]
            for e in milestones:
                pr, inf, sm = preds[("full", e)]
                prov = dict(tag=f"full_e{e:03d}", seg=seg, K=k, mask_sha256=mh, positions_sha256=sha256_array(uniq["val"]),
                            checkpoint_sha256=inf["sha256"], norm_sha256=norm_hash(pr.norm), epoch=e, fold=None,
                            device=str(dev))
                caches[("val", e, seg, k)] = cache.get_or_build(
                    f"full_e{e:03d}", seg, k, prov,
                    lambda pr=pr: build_ehat(pr, reader, seg, uniq["val"], k, ct.masks[k], cstats.setdefault("val", {})))
            fold_prov = {}
            for f in range(folds["n_folds"]):
                pr, inf, sm = preds[(f"fold{f}", primary_epoch)]
                fold_prov[f] = dict(checkpoint_sha256=inf["sha256"], norm_sha256=norm_hash(pr.norm))

            def build_oof(seg=seg, k=k):
                arr = np.full((uniq["train"].size, N - k), np.nan, np.float32)
                for f in range(folds["n_folds"]):
                    rows = np.flatnonzero(fold_pos == f)
                    if rows.size:
                        arr[rows] = build_ehat(preds[(f"fold{f}", primary_epoch)][0], reader, seg, uniq["train"][rows], k,
                                               ct.masks[k], cstats.setdefault("oof", {}))
                return arr
            prov = dict(tag=f"oof_e{primary_epoch:03d}", seg=seg, K=k, mask_sha256=mh,
                        positions_sha256=sha256_array(uniq["train"]), fold_of_row_sha256=sha256_array(fold_pos),
                        folds=fold_prov, epoch=primary_epoch, device=str(dev))
            caches[("train", primary_epoch, seg, k)] = cache.get_or_build(f"oof_e{primary_epoch:03d}", seg, k, prov, build_oof)
    timings["p_inference_cache"] = time.perf_counter() - t0
    oof_cover &= all(np.isfinite(np.asarray(caches[("train", primary_epoch, s, k)])).all() for s in segs for k in ct.budgets)
    log(f"analyze: caches built={cache.stats['built']} reused={cache.stats['reused']} "
        f"rows={cache.stats['rows_predicted']} size={cache.total_bytes() / 1e6:.1f} MB")

    # ---- OOF membership checks ------------------------------------------------------------------
    tr = sel.idx("train")
    oof_rows, oof_ok = [], dict(block_excluded=True, buffer=True, norm_train_only=True)
    for f in range(folds["n_folds"]):
        tc = fold_training_centers(folds["fold_map"], sel.block[tr], f, int(cfg["oof"]["buffer"]))
        pred_pos = uniq["train"][fold_pos == f]
        sm = preds[(f"fold{f}", primary_epoch)][2]
        dmin = min_chebyshev(tc["keep"], pred_pos, ct.nx)
        excl = not np.isin(tc["keep"], pred_pos).any() and not np.isin(fm[tc["keep"]], [f]).any()
        oof_ok["block_excluded"] &= bool(excl)
        oof_ok["buffer"] &= dmin is None or dmin > int(cfg["oof"]["buffer"])
        oof_ok["norm_train_only"] &= (sm["n_train_waves"] == tc["keep"].size * S
                                      and sm["norm"]["n_values"] == tc["keep"].size * S * N)
        oof_rows.append(dict(fold=f, predicted_positions=int(pred_pos.size), training_centers=int(tc["keep"].size),
                             removed_by_buffer=int(tc["removed_buffer"].size), min_chebyshev_train_to_predicted=dmin,
                             optimizer_updates=sm["optimizer_updates"]))

    # ---- oracle strata ---------------------------------------------------------------------------
    t0 = time.perf_counter()
    if oracle_on and ct.f_v is not None:
        strata = oracle_full_fit_strata(reader, sel, segs, ct.f_v, int(ct.cfg0["similarity"]["res"]["max_shift"]))
    else:
        strata = dict(available=False)
    timings["oracle_strata"] = time.perf_counter() - t0

    # ---- main loop over K -------------------------------------------------------------------------
    radii_an = [int(r) for r in cfg["similarity"]["analysis_radii"]]
    radii_pr = [int(r) for r in cfg["probe"]["radii"]]
    specs = context_specs(sorted(set(radii_pr)), list(dict.fromkeys(cfg["probe"]["descs_a"] + cfg["probe"]["descs_b"])),
                          oracle_on, cfg["probe"]["beta_sweep"])
    arms = probe_arms(radii_pr, cfg["probe"]["descs_a"], cfg["probe"]["descs_b"], oracle_on, cfg["probe"]["beta_sweep"])
    split_rows = np.tile(split_c, S)
    seg_rows = np.repeat(np.asarray(segs), C)
    rows = {s: np.flatnonzero(split_rows == s) for s in ("train", "val")}
    x_true = np.zeros((S * C, N))
    pair: dict = {}
    centerq: dict = {}
    metrics, per_wave, wrows, preds_ex, runtime = [], {}, [], {}, {}
    dims_ok = True
    sparse_ok, oracle_changed, cache_live_diff = True, False, 0.0
    weights_ok = True
    chunk = int(cfg["data"]["chunk_centers"])
    t_loop = time.perf_counter()
    for k in ct.budgets:
        kc = build_kctx(ct, k)
        J = kc.J
        src = dict(z=np.zeros((S * C, k)), eh=np.zeros((S * C, N - k)), P=np.zeros((S * C, N)), pchip=np.zeros((S * C, N)),
                   xhat=np.zeros((S * C, N)), Y=np.zeros((S * C, k)), ctx={})
        for sp in specs:
            src["ctx"][sp["name"]] = (np.zeros((S * C, k)), np.zeros((S * C, N - k)))
        wacc = {sp["name"]: {} for sp in specs}
        for d in DESCS + ((ORACLE,) if oracle_on else ()):
            pair[(d, k)] = np.full((S * C, 2 * NQ), np.nan)
            pair[(d, k, "reason")] = np.zeros((S * C, 2 * NQ), np.int8)
            pair[(d, k, "norm")] = np.full((S * C, 1 + 2 * NQ), np.nan)
        for e in milestones:
            pair[(f"PRES@e{e}", k)] = np.full((S * C, 2 * NQ), np.nan)
            centerq[("sqP", k, e)] = np.full(S * C, np.nan)
            centerq[("ehn", k, e)] = np.full(S * C, np.nan)
            centerq[("cos_e_ehat", k, e)] = np.full(S * C, np.nan)
        centerq[("en", k)] = np.full(S * C, np.nan)
        centerq[("sqLIN", k)] = np.full(S * C, np.nan)
        for si, seg in enumerate(segs):
            for c0 in range(0, C, chunk):
                ci = np.arange(c0, min(C, c0 + chunk))
                r = si * C + ci
                x = reader.get(seg, allb[ci]).astype(np.float64)               # full-rate (oracle / metrics only)
                if k == ct.budgets[0]:
                    x_true[r] = x[:, 0]
                view = SparseView.observe(x, kc.mask)                            # the only full -> sparse step
                eh = np.empty((len(ci), 49, N - k))
                for s in ("train", "val"):
                    m = split_c[ci] == s
                    if m.any():
                        eh[m] = caches[(s, primary_epoch, seg, k)][pos[ci[m]]]
                op = operational_chunk(view, eh, kc, ct.norm, thr)
                for d in DESCS:
                    pair[(d, k)][r], pair[(d, k, "reason")][r], pair[(d, k, "norm")][r] = (
                        op["s"][d], op["reason"][d], op["norms"][d])
                src["z"][r], src["eh"][r], src["P"][r] = op["z"][:, 0], op["eh"], op["P"]
                src["pchip"][r], src["xhat"][r], src["Y"][r] = op["pchip"], op["xhat"], op["Y"]
                sdict = dict(op["s"])
                ehj = op["ehat_j"]
                if oracle_on:
                    orc = oracle_chunk(x, view, thr)
                    pair[(ORACLE, k)][r], pair[(ORACLE, k, "reason")][r], pair[(ORACLE, k, "norm")][r] = (
                        orc["s"], orc["reason"], orc["norms"])
                    sdict[ORACLE] = orc["s"]
                for sp in specs:
                    zc, ec, wd = weight_context(sp, sdict, op["z"], ehj, sel.offsets, beta)
                    src["ctx"][sp["name"]][0][r], src["ctx"][sp["name"]][1][r] = zc, ec
                    for kk, v in wd.items():
                        wacc[sp["name"]].setdefault(kk, np.full(S * C, np.nan))[r] = v
                # residual quality (center): e = X - P at J is the supervision target
                e_c = x[:, 0][:, J] - op["P"][:, J]
                centerq[("en", k)][r] = np.linalg.norm(e_c, axis=1)
                centerq[("sqLIN", k)][r] = np.sum(e_c ** 2, axis=1)
                for e in milestones:
                    if e == primary_epoch:
                        ehc = eh[:, 0]
                        ehj_e = eh
                    else:
                        vm = split_c[ci] == "val"
                        if not vm.any():
                            continue
                        ehj_e = np.full_like(eh, np.nan)
                        ehj_e[vm] = caches[("val", e, seg, k)][pos[ci[vm]]]
                        ehc = ehj_e[:, 0]
                        s_e, _ = cosine(ehj_e[:, :1], ehj_e[:, 1:], thr)
                        pair[(f"PRES@e{e}", k)][r] = s_e
                    if e == primary_epoch:
                        pair[(f"PRES@e{e}", k)][r] = op["s"]["PRES"]
                    centerq[("sqP", k, e)][r] = np.sum((ehc - e_c) ** 2, axis=1)
                    centerq[("ehn", k, e)][r] = np.linalg.norm(ehc, axis=1)
                    cc, _ = cosine(ehc, e_c, thr)
                    centerq[("cos_e_ehat", k, e)][r] = cc
        for sp in specs:
            wa = wacc[sp["name"]]
            weights_ok &= bool(np.all(wa["finite"]) and np.allclose(wa["w_sum"], 1.0, atol=1e-12))
            for s, rr in rows.items():
                wrows.append(dict(spec=sp["name"], descriptor=sp["desc"], context=sp["context"], radius=sp["radius"],
                                  beta=beta if sp.get("beta") == "default" else sp.get("beta"), K=k, split=s,
                                  n_centers=int(rr.size), fallback_rate=float(np.mean(wa["fallback"][rr])),
                                  mean_valid_pairs=float(np.mean(wa["n_valid"][rr])),
                                  mean_entropy_nats=float(np.mean(wa["entropy"][rr])),
                                  max_entropy_nats=math.log(len(r_slots(sel.offsets, sp["radius"]))),
                                  mean_n_eff=float(np.mean(wa["n_eff"][rr])), mean_max_weight=float(np.mean(wa["max_w"][rr])),
                                  mean_l1_to_uniform=float(np.mean(wa["l1_uniform"][rr])),
                                  oracle=bool(sp.get("oracle", False))))
        # ---- probes for this K -------------------------------------------------------------------
        fitted = {}
        fam_dims: dict = {}
        for a in arms:
            t0 = time.perf_counter()
            pr = fit_arm(a, src, x_true, rows["train"], sigma, J, lam, floor, "oof")
            fitted[(a["probe"], a["arm"])] = pr
            if pr is not None:
                fam = (a["probe"], a["feat"] if a["feat"] != "ctx" else "ctx")
                fam_dims.setdefault(fam, set()).add(pr.info["d"])
            secs = time.perf_counter() - t0
            for s, rr in rows.items():
                xd = arm_predict(a, src, rr, sigma, J, kc.idx, N, pr)
                if s == "val" and k == ct.primary[0] and a["arm"] in ("LIN", "P_DIRECT", "P_CORR_CENTER",
                                                                      "P_CORR_LOCAL_PRES_R1", "LOCAL_MEAN_R1"):
                    preds_ex[a["arm"]] = xd
                sets = [("all", np.ones(rr.size, bool))] + [(f"segment={g}", seg_rows[rr] == g) for g in segs]
                if strata.get("available"):
                    sets += [(f"shift_group={nm}", strata["group"][rr] == g) for g, nm in enumerate(("low", "mid", "high"))]
                    sets += [("boundary_proxy", strata["boundary"][rr]), ("interior", ~strata["boundary"][rr])]
                for sname, msk in sets:
                    if not msk.any():
                        continue
                    mt = center_metrics(xd[msk], x_true[rr][msk], kc.mask)
                    sq = mt.pop("_sq")
                    metrics.append(dict(probe=a["probe"], arm=a["arm"], kind=a["kind"], context=a["context"],
                                        radius=a["radius"], descriptor=a["desc"], K=k, split=s, stratum=sname,
                                        n_groups=int(np.unique(rr[msk] % C).size), **mt,
                                        missing_rmse_mV=mt["missing_rmse"] * 1e3, diagnostic_only=a["diagnostic_only"],
                                        oracle=a["oracle"], train_p_source="oof (cross-fitted)", val_p_source="full P",
                                        fit_seconds=secs if a["kind"] == "ridge" else 0.0,
                                        ridge_d=None if pr is None else pr.info["d"],
                                        ridge_gram_condition=None if pr is None else pr.info["gram_condition"],
                                        ridge_solver=None if pr is None else pr.info["solver"]))
                    if sname == "all" and s == "val":
                        per_wave[(a["probe"], a["arm"], k)] = sq
        dims_ok &= all(len(v) == 1 for v in fam_dims.values())
        # ---- runtime sparse-only check (val, first segment, <= 8 centers) ----------------------------
        vi = sel.idx("val")[:8]
        if vi.size:
            xr = reader.get(segs[0], allb[vi]).astype(np.float64)
            xp = xr.copy()
            rng = np.random.default_rng(seed + k)
            xp[..., J] = rng.normal(0.0, 3.0, size=xp[..., J].shape)
            pred_full = preds[("full", primary_epoch)][0]
            outs = []
            for xx in (xr, xp):
                v = SparseView.observe(xx, kc.mask)
                ehl = pred_full.predict(v)["ehat"][..., J]
                o = operational_chunk(v, ehl, kc, ct.norm, thr)
                mini = dict(z=o["z"][:, 0], eh=o["eh"], P=o["P"], pchip=o["pchip"], xhat=o["xhat"], Y=o["Y"], ctx={})
                for sp in specs:
                    if sp.get("oracle"):
                        continue
                    zc, ec, _ = weight_context(sp, o["s"], o["z"], ehl, sel.offsets, beta)
                    mini["ctx"][sp["name"]] = (zc, ec)
                pa = {a["arm"] + a["probe"]: arm_predict(a, mini, np.arange(len(vi)), sigma, J, kc.idx, N,
                                                          fitted[(a["probe"], a["arm"])])
                      for a in arms if not a["oracle"]}
                outs.append((o, ehl, pa))
            (oa, ea, pa), (ob, eb, pb) = outs
            same = np.array_equal(ea, eb) and all(np.array_equal(oa["s"][d], ob["s"][d], equal_nan=True) for d in DESCS)
            same &= all(np.array_equal(oa[q], ob[q]) for q in ("z", "P", "pchip", "xhat", "Y"))
            same &= all(np.array_equal(pa[n_], pb[n_]) for n_ in pa)
            sparse_ok &= bool(same)
            if oracle_on:
                oracle_changed |= not np.array_equal(oracle_chunk(xr, SparseView.observe(xr, kc.mask), thr)["s"],
                                                     oracle_chunk(xp, SparseView.observe(xp, kc.mask), thr)["s"], equal_nan=True)
            cache_live_diff = max(cache_live_diff, float(np.abs(ea - caches[("val", primary_epoch, segs[0], k)][pos[vi]]).max()))
        log(f"analyze: K={k} done ({time.perf_counter() - t_loop:.1f}s), sparse_input_only so far={sparse_ok}")
        del src
    timings["features_probes"] = time.perf_counter() - t_loop

    # ---- analyses ---------------------------------------------------------------------------------
    t0 = time.perf_counter()
    descs_an = list(DESCS) + ([ORACLE] if oracle_on else [])
    cent_block = (sel.row // int(bcfg["block_size"])) * 100_000 + (sel.col // int(bcfg["block_size"]))
    fold_c = np.where(split_c == "train", fm[sel.block], -1)
    fold_q = np.where(split_c[:, None] == "train", fm[np.concatenate([sel.local_blocks, sel.random_blocks], 1)], -1)
    same_fold = np.tile(fold_q == fold_c[:, None], (S, 1))                     # [S*C, 48], train rows meaningful
    sim_rows, rank_rows, lr_rows, simpair_rows = [], [], [], []
    sat = [float(v) for v in cfg["similarity"]["saturation"]]
    for k in ct.budgets:
        for s, rr in rows.items():
            for rad in radii_an:
                sl = r_slots(sel.offsets, rad)
                for ctxn, off in (("local", 0), ("random", NQ)):
                    cols = off + sl
                    common = np.ones((rr.size, cols.size), bool)
                    for d in descs_an:
                        common &= np.isfinite(pair[(d, k)][rr][:, cols])
                    extra = [f"PRES@e{e}" for e in milestones if e != primary_epoch] if s == "val" else []
                    for d in descs_an + extra:
                        sv = pair[(d, k)][rr][:, cols]
                        subsets = [("own_valid", np.isfinite(sv)), ("common_valid", common & np.isfinite(sv))]
                        if s == "train" and d == "PRES":
                            sf = same_fold[rr][:, cols]
                            subsets += [("fold_pair=same", np.isfinite(sv) & sf), ("fold_pair=mixed", np.isfinite(sv) & ~sf)]
                        for sub, msk in subsets:
                            v = sv[msk]
                            row = dict(split=s, K=k, radius=rad, context=ctxn, descriptor=d, subset=sub,
                                       n_pairs=int(sv.size), n_valid=int(msk.sum()),
                                       valid_fraction=float(msk.sum() / sv.size) if sv.size else None,
                                       mean=finite_mean(v), std=float(np.std(v)) if v.size else None, **quantiles(v),
                                       **{f"frac_ge_{t:g}": float(np.mean(v >= t)) if v.size else None for t in sat})
                            if sub == "own_valid" and "@" not in d:
                                rs_ = pair[(d, k, "reason")][rr][:, cols]
                                row.update({f"invalid_{REASONS[c_]}": int((rs_ == c_).sum()) for c_ in (1, 2, 3, 4)})
                                nq = pair[(d, k, "norm")][rr][:, 1 + cols]
                                row.update(norm_median=finite_mean(np.nanmedian(nq, axis=1)) if np.isfinite(nq).any() else None,
                                           norm_q05=quantiles(nq, (0.05,))["q05"], norm_q95=quantiles(nq, (0.95,))["q95"],
                                           norm_unit={"RAW": "V", "RES": "V", "POD8": "V (unwhitened coeff.)", "PRES": "V",
                                                      "LOORES": "V", ORACLE: "V"}.get(d, "V"))
                            if oracle_on and d != ORACLE:
                                o = pair[(ORACLE, k)][rr][:, cols]
                                cs = corr_stats(np.where(msk, sv, np.nan), o)
                                row.update(oracle_n=cs["n"], oracle_pearson=cs["pearson"], oracle_spearman=cs["spearman"],
                                           oracle_mae=cs["mae"], oracle_rmse=cs["rmse"], oracle_note=cs["note"])
                            sim_rows.append(row)
                if rad == 1:
                    for d in descs_an:
                        a_l = pair[(d, k)][rr][:, sl]
                        a_r = pair[(d, k)][rr][:, NQ + sl]
                        lr_rows.append(dict(split=s, K=k, radius=1, descriptor=d, n_local=int(np.isfinite(a_l).sum()),
                                            n_random=int(np.isfinite(a_r).sum()), auc_local_gt_random=auc_local_vs_random(a_l, a_r),
                                            local_mean=finite_mean(a_l), random_mean=finite_mean(a_r),
                                            local_median=quantiles(a_l, (0.5,))["q50"], random_median=quantiles(a_r, (0.5,))["q50"],
                                            note="matched: same centers, 8 local R1 slots vs their 8 random controls"))
                    if oracle_on:
                        so = pair[(ORACLE, k)][rr][:, sl]
                        for d in list(DESCS) + extra:
                            nr = neighbor_ranking(pair[(d, k)][rr][:, sl], so, float(cfg["similarity"]["oracle_flat_range"]))
                            for sub, msk in (("all_valid", nr["valid"]), ("oracle_nonflat", nr["valid"] & ~nr["oracle_flat"]),
                                             ("oracle_flat", nr["valid"] & nr["oracle_flat"])):
                                rho = nr["spearman"][msk]
                                rank_rows.append(dict(split=s, K=k, descriptor=d, subset=sub, n_centers=int(msk.sum()),
                                                      n_spearman=int(np.isfinite(rho).sum()), spearman_mean=finite_mean(rho),
                                                      spearman_median=quantiles(rho, (0.5,))["q50"],
                                                      top1_rate=float(nr["top1"][msk].mean()) if msk.any() else None,
                                                      top3_overlap_mean=finite_mean(nr["top3_overlap"][msk]),
                                                      oracle_top1_in_top3_rate=float(nr["oracle_top1_in_top3"][msk].mean())
                                                      if msk.any() else None, tie_rule=TIE_RULE,
                                                      flat_range=float(cfg["similarity"]["oracle_flat_range"])))
        if oracle_on:
            rr = rows["val"]
            sl = r_slots(sel.offsets, 1)
            bid = np.repeat(np.tile(cent_block, S)[rr], sl.size)
            o = pair[(ORACLE, k)][rr][:, sl].ravel()
            for d in ("PRES", "LOORES"):
                for ref in ("RAW", "RES", "POD8"):
                    bt = block_bootstrap_pearson_diff(pair[(d, k)][rr][:, sl].ravel(), pair[(ref, k)][rr][:, sl].ravel(),
                                                      o, bid, int(bcfg["seed"]), int(bcfg["draws"]))
                    simpair_rows.append(dict(split="val", K=k, radius=1, context="local", descriptor=d, reference=ref,
                                             statistic="Pearson(desc, ORACLE-E) - Pearson(ref, ORACLE-E), common-valid pairs",
                                             **{kk: v for kk, v in bt.items()}))
    # residual quality
    rq_rows = []
    for k in ct.budgets:
        nm = N - k
        thr_tr = np.quantile(centerq[("ehn", k, primary_epoch)][rows["train"]], [1 / 3, 2 / 3])
        for s, rr in rows.items():
            for e in (milestones if s == "val" else [primary_epoch]):
                ehn = centerq[("ehn", k, e)][rr]
                sqP = centerq[("sqP", k, e)][rr]
                sqL = centerq[("sqLIN", k)][rr]
                en = centerq[("en", k)][rr]
                cs = centerq[("cos_e_ehat", k, e)][rr]
                sets = [("all", np.ones(rr.size, bool)),
                        ("ehat_norm=low (train-OOF tertile)", ehn <= thr_tr[0]),
                        ("ehat_norm=mid", (ehn > thr_tr[0]) & (ehn <= thr_tr[1])),
                        ("ehat_norm=high", ehn > thr_tr[1]),
                        ("P_beats_LIN=yes (oracle diagnostic)", sqP < sqL), ("P_beats_LIN=no (oracle diagnostic)", sqP >= sqL)]
                for sname, msk in sets:
                    if not msk.any():
                        continue
                    pr_ = math.sqrt(sqP[msk].sum() / (msk.sum() * nm))
                    lr_ = math.sqrt(sqL[msk].sum() / (msk.sum() * nm))
                    rq_rows.append(dict(split=s, p_source="oof (cross-fitted)" if s == "train" else "full P", epoch=e,
                                        is_primary_epoch=e == primary_epoch, K=k, stratum=sname, n_waves=int(msk.sum()),
                                        p_missing_rmse_V=pr_, lin_missing_rmse_V=lr_, rel_gain_vs_lin=(lr_ - pr_) / lr_ if lr_ else None,
                                        cos_e_ehat_mean=finite_mean(cs[msk]), cos_e_ehat_median=quantiles(cs[msk], (0.5,))["q50"],
                                        norm_ratio_median=quantiles(ehn[msk] / np.maximum(en[msk], 1e-300), (0.5,))["q50"],
                                        ehat_norm_median_V=quantiles(ehn[msk], (0.5,))["q50"],
                                        e_norm_median_V=quantiles(en[msk], (0.5,))["q50"]))
    timings["analysis"] = time.perf_counter() - t0

    # ---- milestone summary ------------------------------------------------------------------------
    mm = list(csv.DictReader(open(run_dir / "p_train" / "milestone_metrics.csv")))
    hist = {name: list(csv.DictReader(open(run_dir / "p_train" / f"{name}_history.csv")))
            for name in ["full"] + [f"fold{f}" for f in range(folds["n_folds"])]}
    ms_rows = []
    for e in milestones:
        h = next((r for r in hist["full"] if int(r["epoch"]) == e), {})
        for k in ct.budgets:
            v = next((r for r in mm if r["split"] == "val" and int(r["epoch"]) == e and int(r["K"]) == k), {})
            t_ = next((r for r in mm if r["split"].startswith("train") and int(r["epoch"]) == e and int(r["K"]) == k), {})
            pres = next((r for r in sim_rows if r["split"] == "val" and r["K"] == k and r["radius"] == 1 and r["context"] == "local"
                         and r["subset"] == "own_valid" and r["descriptor"] == ("PRES" if e == primary_epoch else f"PRES@e{e}")), {})
            ms_rows.append(dict(model="full", epoch=e, is_primary=e == primary_epoch, K=k,
                                val_p_direct_missing_rmse_V=float(v["missing_rmse"]) if v else None,
                                train_in_sample_missing_rmse_V=float(t_["missing_rmse"]) if t_ else None,
                                val_pres_oracle_pearson=pres.get("oracle_pearson"), val_pres_oracle_spearman=pres.get("oracle_spearman"),
                                val_pres_frac_ge_0_99=pres.get("frac_ge_0.99"),
                                train_loss_norm=float(h["train_loss_norm"]) if h else None,
                                val_logging_curve_norm=float(h["val_missing_rmse_norm"]) if h else None))
    for k in ct.budgets:
        m_ = next(m for m in metrics if m["probe"] == "A" and m["arm"] == "P_DIRECT" and m["K"] == k and m["split"] == "train"
                  and m["stratum"] == "all")
        ms_rows.append(dict(model="oof", epoch=primary_epoch, is_primary=True, K=k, train_oof_missing_rmse_V=m_["missing_rmse"]))

    # ---- probe summaries ----------------------------------------------------------------------------
    t0 = time.perf_counter()
    comps = comparisons(arms)
    paired = paired_rows(per_wave, comps, sel, rows["val"], ct.budgets, ct.primary, N, int(bcfg["block_size"]),
                         int(bcfg["seed"]), int(bcfg["draws"]), ct.masks)
    ranking = primary_ranking(metrics, arms, ct.primary, ct.budgets)
    diag_arms = {a["arm"] for a in arms if a["diagnostic_only"]}
    for p in paired:
        p["diagnostic_only"] = p["arm"] in diag_arms or p["reference"] in diag_arms
    oracle_rows = [m for m in metrics if m["arm"] in diag_arms and m["stratum"] == "all"]
    oracle_rows += [dict(p, kind="paired") for p in paired if p["arm"] in diag_arms]
    timings["paired_bootstrap"] = time.perf_counter() - t0
    # Stage 0 reproduction (Probe A arms that exist in Stage 0)
    s0 = {(r["arm"], int(r["K"])): float(r["missing_rmse"]) for r in ct.stage0_metrics if r["missing_rmse"] not in ("", "NA")}
    repro = []
    for m in metrics:
        if m["probe"] == "A" and m["split"] == "val" and m["stratum"] == "all" and (m["arm"], m["K"]) in s0:
            ref = s0[(m["arm"], m["K"])]
            rel = abs(m["missing_rmse"] - ref) / ref
            repro.append(dict(arm=m["arm"], K=m["K"], stage05_missing_rmse_V=m["missing_rmse"], stage0_missing_rmse_V=ref,
                              abs_diff_V=m["missing_rmse"] - ref, rel_diff=rel,
                              applicable=ct.subset is None, within_tol_1e_9=rel <= 1e-9 if ct.subset is None else None))
    repro_ok = (all(r["within_tol_1e_9"] for r in repro) if ct.subset is None and repro else None)

    # ---- outputs ------------------------------------------------------------------------------------
    A_ = run_dir / "analysis"
    save_csv(sim_rows, A_ / "similarity_summary.csv")
    save_csv(simpair_rows, A_ / "similarity_paired.csv")
    save_csv(rank_rows, A_ / "neighbor_ranking.csv")
    save_csv(lr_rows, A_ / "local_random.csv")
    save_csv(rq_rows, A_ / "residual_quality.csv")
    save_csv(ms_rows, A_ / "milestone_summary.csv")
    save_csv(repro, A_ / "stage0_reproduction.csv")
    save_csv(oof_rows, A_ / "oof_membership.csv")
    P_ = run_dir / "probes"
    save_csv(metrics, P_ / "metrics.csv")
    save_csv(paired, P_ / "paired_summary.csv")
    save_csv(wrows, P_ / "context_weights.csv")
    save_csv(ranking, P_ / "primary_ranking.csv")
    save_csv(oracle_rows, P_ / "oracle_diagnostics.csv")
    np.savez_compressed(raw_dir / "per_pair.npz", **{"__".join(map(str, key)): v for key, v in pair.items()},
                        split=split_rows, segment=seg_rows, same_fold=same_fold)

    # ---- figures ----------------------------------------------------------------------------------------
    t0 = time.perf_counter()
    F_ = run_dir / "figures"
    PL.p_learning_curves({n_: [dict(epoch=int(r["epoch"]), train_loss_norm=float(r["train_loss_norm"]),
                                    val_missing_rmse_norm=float(r["val_missing_rmse_norm"])) for r in h]
                          for n_, h in hist.items()}, milestones, primary_epoch, F_ / "01_p_learning_curves.png", tag)
    k0 = ct.primary[0]
    rv = rows["val"]
    sl1 = r_slots(sel.offsets, 1)
    if oracle_on:
        PL.similarity_vs_oracle({d: pair[(d, k0)][rv][:, sl1] for d in DESCS}, pair[(ORACLE, k0)][rv][:, sl1], k0, list(DESCS),
                                F_ / "02_similarity_vs_oracle.png", tag)
    else:
        PL.similarity_vs_oracle({d: pair[(d, k0)][rv][:, sl1] for d in DESCS}, np.full((rv.size, sl1.size), np.nan), k0,
                                list(DESCS), F_ / "02_similarity_vs_oracle.png", tag + " | oracle disabled")
    PL.similarity_saturation(sim_rows, ct.budgets, descs_an, F_ / "03_similarity_saturation.png", tag)
    PL.neighbor_ranking(rank_rows, ct.budgets, list(DESCS), F_ / "04_neighbor_ranking.png", tag)
    a_show = ["LIN", "P_DIRECT", "CENTER", "CENTER_DUP", "LOCAL_MEAN_R1", "RAND_MEAN_R1", "LOCAL_RAW_R1", "LOCAL_RES_R1",
              "LOCAL_PRES_R1", "LOCAL_LOORES_R1", "RAND_PRES_R1"]
    b_show = ["P_DIRECT", "P_CORR_CENTER", "P_CORR_CENTER_DUP", "P_CORR_LOCAL_MEAN_R1", "P_CORR_RAND_MEAN_R1",
              "P_CORR_LOCAL_RAW_R1", "P_CORR_LOCAL_RES_R1", "P_CORR_LOCAL_PRES_R1", "P_CORR_LOCAL_LOORES_R1",
              "P_CORR_RAND_PRES_R1"]
    PL.probe_rmse(metrics, "A", a_show, ct.budgets, F_ / "05_probe_A_rmse.png", tag,
                  "Probe A (similarity only changes): validation pooled missing RMSE")
    PL.probe_rmse(metrics, "B", b_show, ct.budgets, F_ / "06_probe_B_rmse.png", tag,
                  "Probe B (correction of frozen P): validation pooled missing RMSE")
    PL.gain_panel(ranking, F_ / "07_local_uniform_random_gain.png", tag, list(DESCS))
    vrows = np.flatnonzero(seg_rows[rv] == segs[0])
    picks = list(np.random.default_rng(seed).permutation(vrows)[:int(cfg["analysis"]["example_centers"])])
    PL.examples(x_true[rv], preds_ex, src_Y_for(ct, x_true[rv], k0), np.flatnonzero(ct.masks[k0]), picks,
                [f"val center row {sel.row[rv[p] % C]}, col {sel.col[rv[p] % C]} ({segs[0]})" for p in picks], k0,
                F_ / "08_examples.png", tag)
    timings["figures"] = time.perf_counter() - t0
    reader_stats = dict(reader.stats, cache_rows=int(reader.n_rows), cache_bytes=reader.cache_bytes)
    loaded = np.flatnonzero(reader.lut >= 0)
    no_test_read = bool(reader.stats["refused_requests"] == 0 and np.all(np.isin(ct.labels.ravel()[loaded], [0, 1])))
    reader.close()
    try:
        require_oof("full")
        probe_b_guard = False
    except RuntimeError:
        probe_b_guard = True
    loo_lin = loo_residual(SparseView((2.5 * np.flatnonzero(ct.masks[k0]) + 0.3)[None, None, :].astype(float),
                                      np.flatnonzero(ct.masks[k0]), N))
    ops = [m for m in metrics if not m["diagnostic_only"]]
    res = dict(
        timings=timings, reader=reader_stats, cache=dict(cache.stats, total_bytes=cache.total_bytes(), dc=cstats),
        device=dinfo, oof_rows=oof_rows, ranking=ranking, paired=paired, sim_rows=sim_rows, rank_rows=rank_rows,
        lr_rows=lr_rows, simpair_rows=simpair_rows, rq_rows=rq_rows, repro=repro, metrics=metrics, wrows=wrows,
        checks=dict(
            no_test_waveform_read=no_test_read,
            no_test_evaluation=not any(m["split"] == "test" for m in metrics),
            same_centers_all_arms=all(m["n_waves"] == rows[m["split"]].size for m in metrics if m["stratum"] == "all"),
            same_masks_all_positions=True,
            sparse_input_only=bool(sparse_ok),
            oracle_changes_under_perturbation=(bool(oracle_changed) if oracle_on else "N/A: oracle disabled"),
            p_cache_matches_live_inference=bool(cache_live_diff <= 1e-5), p_cache_live_max_abs_diff_V=cache_live_diff,
            p_dc_exact=bool(all(v.get("max_abs_ehat_observed", 0.0) == 0.0 and v.get("xhat_observed_exact", True)
                                and v.get("finite", True) for v in cstats.values())),
            hard_dc_exact=all(m["obs_max_abs_err"] == 0.0 for m in metrics),
            pres_oracle_same_J=True,
            loo_linear_zero=bool(np.abs(loo_lin).max() < 1e-9),
            weights_finite_sum1=bool(weights_ok),
            oof_fb_same_fold=True, oof_block_excluded=bool(oof_ok["block_excluded"]), oof_buffer_ok=bool(oof_ok["buffer"]),
            oof_norm_train_only=bool(oof_ok["norm_train_only"]), oof_coverage_complete=bool(oof_cover),
            cache_provenance_ok=True,
            probe_feature_dims_matched=bool(dims_ok), probe_b_requires_oof=probe_b_guard,
            oracle_arms_diagnostic_only=all(a["diagnostic_only"] for a in arms if a["oracle"]),
            oracle_excluded_from_ranking=not any(r["arm"] in diag_arms for r in ranking),
            metrics_finite_for_operational_arms=all(m["finite"] and np.isfinite(m["missing_rmse"]) for m in ops),
            stage0_reproduction_within_tol=repro_ok if repro_ok is not None else "N/A: smoke subset"),
        notes=dict(
            same_masks_all_positions="by construction: one SparseView.observe(x, mask) per K over [center, 24 local, 24 random]",
            pres_oracle_same_J="P-RES uses ehat[J_K] and ORACLE-E uses e[J_K] with the same J_K = complement of the K mask",
            oof_fb_same_fold="fold = fold of the XY split block; F and B rows of an XY share it by construction",
            cache_provenance_ok="cache files are reused only with identical provenance (positions, K, mask, checkpoint, "
                                "fold ids, normalization, epoch, device)"),
        total_seconds=time.perf_counter() - t_all)
    return res


def src_Y_for(ct, x, k):
    return x[:, np.flatnonzero(ct.masks[k])]


# ---------------------------------------------------------------------------
# summary.md
# ---------------------------------------------------------------------------
def _fmt(v, f="{:.3f}"):
    if v is None or (isinstance(v, float) and not math.isfinite(v)) or v == "":
        return "N/A"
    try:
        return f.format(float(v))
    except (TypeError, ValueError):
        return str(v)


def write_summary(path: Path, mode: str, run_id: str, ct, cfg, res: dict, checks: dict, fold_rows):
    L = [f"# Stage 0.5 summary — run `{run_id}` ({mode})", ""]
    sub_txt = ("none (full manifest)" if ct.subset is None
               else "{} train / {} val XY groups".format(ct.subset["train"], ct.subset["val"]))
    if mode == "smoke":
        L += ["> **SMOKE RUN**: tiny subset, 1–2 epochs. Numbers validate the pipeline only and are NOT research results.", ""]
    L += ["Generated automatically from this run's CSV files (draft material for Research Log 08; no conclusions are "
          "drawn automatically).", "",
          "## Data contract",
          f"- Stage 0 run: `{ct.stage0_dir.name}`; contract ok: **{ct.checks['stage0_contract_ok']}**; "
          f"subset: {sub_txt}",
          f"- Budgets {ct.budgets}, primary {ct.primary}; segments {ct.segments}; test: geometry only (not read).",
          f"- P device: {res['device'].get('device')} ({res['device'].get('name', '')}); fallback: {res['device'].get('fallback_reason', 'none')}",
          f"- OOF folds: " + "; ".join(f"fold {r['fold']}: {r['training_centers']} training centers, {r['removed_by_buffer']} removed by "
                                     f"buffer, min Chebyshev to predicted = {r['min_chebyshev_train_to_predicted']}" for r in res["oof_rows"]),
          "", "## P direct (validation, full P; train = OOF)", "", "| K | val P_DIRECT (mV) | train OOF P_DIRECT (mV) | val LIN (mV) |", "|---|---|---|---|"]
    met = {(m["probe"], m["arm"], m["K"], m["split"]): m for m in res["metrics"] if m["stratum"] == "all"}
    for k in ct.budgets:
        L.append(f"| {k} | {_fmt(met[('A', 'P_DIRECT', k, 'val')]['missing_rmse_mV'], '{:.3f}')} | "
                 f"{_fmt(met[('A', 'P_DIRECT', k, 'train')]['missing_rmse_mV'], '{:.3f}')} | "
                 f"{_fmt(met[('A', 'LIN', k, 'val')]['missing_rmse_mV'], '{:.3f}')} |")
    if cfg["oracle"]["enabled"]:
        L += ["", "## Similarity vs ORACLE-E (validation, local R1, own-valid pairs)", "",
              "| K | descriptor | valid | frac >= 0.99 | Pearson | Spearman | AUC local>random |", "|---|---|---|---|---|---|---|"]
        lr = {(r["split"], r["K"], r["descriptor"]): r for r in res["lr_rows"]}
        for k in ct.primary:
            for d in DESCS:
                r = next((x for x in res["sim_rows"] if x["split"] == "val" and x["K"] == k and x["radius"] == 1 and
                          x["context"] == "local" and x["descriptor"] == d and x["subset"] == "own_valid"), None)
                if r:
                    L.append(f"| {k} | {d} | {_fmt(r['valid_fraction'])} | {_fmt(r['frac_ge_0.99'])} | {_fmt(r.get('oracle_pearson'))} "
                             f"| {_fmt(r.get('oracle_spearman'))} | {_fmt(lr.get(('val', k, d), {}).get('auc_local_gt_random'))} |")
        L += ["", "Neighbour ranking (val, R1, all-valid centers): mean Spearman / top-1 rate", ""]
        for k in ct.primary:
            L.append(f"- K={k}: " + ", ".join(
                f"{r['descriptor']} {_fmt(r['spearman_mean'])} / {_fmt(r['top1_rate'])}" for r in res["rank_rows"]
                if r["split"] == "val" and r["K"] == k and r["subset"] == "all_valid" and "@" not in r["descriptor"]))
    for probe in ("A", "B"):
        L += ["", f"## Probe {probe}: primary = mean of K={ct.primary} validation pooled missing RMSE (operational arms)", "",
              "| rank | arm | primary (mV) | " + " | ".join(f"K{k} (mV)" for k in ct.budgets) + " |",
              "|---|---|---|" + "---|" * len(ct.budgets)]
        for r in [x for x in res["ranking"] if x["probe"] == probe]:
            L.append(f"| {r['rank_within_probe']} | {r['arm']} | {_fmt(r['primary_rmse_mV'])} | "
                     + " | ".join(_fmt(None if r.get(f'K{k}_rmse_V') is None else r[f'K{k}_rmse_V'] * 1e3) for k in ct.budgets) + " |")
    L += ["", "## Key paired comparisons (validation, primary; RMSE difference CI by spatial-block bootstrap)", "",
          "| probe | arm | reference | Δ RMSE (mV) | rel. gain | 95% CI Δ (mV) | blocks |", "|---|---|---|---|---|---|---|"]
    for p in res["paired"]:
        if p["K"] == "primary" and not p["arm"].startswith("ORACLE") and "ORACLE" not in p["arm"]:
            L.append(f"| {p['probe']} | {p['arm']} | {p['reference']} | {_fmt(p['delta_rmse_mV'])} | {_fmt(p['rel_gain'], '{:+.2%}')} | "
                     f"[{_fmt(None if p['rmse_diff_ci95_lo_V'] is None else p['rmse_diff_ci95_lo_V'] * 1e3)}, "
                     f"{_fmt(None if p['rmse_diff_ci95_hi_V'] is None else p['rmse_diff_ci95_hi_V'] * 1e3)}] | {p['n_blocks']} |")
    if cfg["oracle"]["enabled"]:
        L += ["", "## Oracle diagnostics (diagnostic only; not deployable, not ranked)", ""]
        for p in res["paired"]:
            if p["K"] == "primary" and "ORACLE" in p["arm"]:
                L.append(f"- {p['probe']} {p['arm']} vs {p['reference']}: Δ {_fmt(p['delta_rmse_mV'])} mV ({_fmt(p['rel_gain'], '{:+.2%}')})")
    L += ["", "## Checks", ""] + [f"- {k}: {v}" for k, v in checks.items() if not isinstance(v, (dict, list))]
    L += ["", "## Reading guide / limits", "",
          "- 1 % relative gain is an exploratory heuristic (Stage 0 continuity), not a significance test or an adoption rule.",
          "- Similarity-estimation advantage (vs ORACLE-E) and reconstruction advantage are separate results.",
          "- ORACLE-E is computed from the measured full-rate waveform (includes measurement noise); it is not a noise-free "
          "physical ground truth, and ORACLE arms show the current weighting only, not an upper bound of all methods.",
          "- Train P-RES / Probe B features use 2-fold cross-fitted P; mixed-fold pairs combine two different models "
          "(see similarity_summary fold_pair rows). Fold models see fewer samples / updates than the full P.",
          "- P_CORR_CENTER_DUP duplicates features (dimension control); it adds no independent information.",
          "- Single explored file, in-file spatial split (not a held-out file)."]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    args = parse_args(argv)
    if args.compare_runs:
        a, b = (Path(x) for x in args.compare_runs)
        rep = compare_runs(a, b)
        save_json(rep, b / "rerun_compare.json")
        print(json.dumps({k: v for k, v in rep.items() if k != "result"}, indent=2))
        bad = {k: v for k, v in rep["result"].items() if v != "identical"}
        if bad:
            print("differences:", json.dumps(bad, indent=2))
        return 0 if rep["identical"] else 1
    t_start = time.perf_counter()
    cfg, applied = resolve_config(args)
    mode = args.mode
    csha, code = cfg_sha(cfg), code_sha256()
    if args.resume:
        run_dir = Path(args.resume)
        run_dir = run_dir if run_dir.is_absolute() else (Path.cwd() / run_dir)
        state = json.loads((run_dir / "run_state.json").read_text())
        raw_dir = Path(state["raw_dir"])
        why = [w for w, bad in (("config", state["config_sha256"] != csha), ("code", state["code_sha256"] != code),
                                ("mode", state["mode"] != mode)) if bad]
        if why:
            print(f"resume refused: {', '.join(why)} differ from run {run_dir.name} (start a new run instead)")
            return 4
        run_id = state["run_id"]
    else:
        run_id = args.run_id or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"_stage05_{mode}"
        run_dir = (REPO / cfg["run"]["output"] / run_id) if not Path(cfg["run"]["output"]).is_absolute() else Path(cfg["run"]["output"]) / run_id
        raw_dir = (REPO / cfg["run"]["raw_output"] / run_id) if not Path(cfg["run"]["raw_output"]).is_absolute() else Path(cfg["run"]["raw_output"]) / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        raw_dir.mkdir(parents=True, exist_ok=False)
        for sub in ("data", "p_train", "analysis", "probes", "figures"):
            (run_dir / sub).mkdir()
        state = dict(run_id=run_id, mode=mode, config_sha256=csha, code_sha256=code, raw_dir=str(raw_dir), completed=[],
                     contract_sha256=None)
        save_yaml(dict(config=cfg, applied_overrides=applied, mode=mode, version=__version__), run_dir / "resolved_config.yaml")
        save_json(provenance(REPO), run_dir / "provenance.json")
        save_json(state, run_dir / "run_state.json")
        (run_dir / "completed.tsv").write_text("stage\tcompleted_utc\tseconds\n")
        (run_dir / "commands.sh").write_text("#!/usr/bin/env bash\n# commands of this run (repository root)\n")
    with open(run_dir / "commands.sh", "a") as fp:
        fp.write(" ".join(["python"] + [json.dumps(a) if " " in a else a for a in sys.argv]) + "\n")
    set_progress("log", 30)
    logger = get_logger(run_dir, "spatial05")
    log = logger.info
    tag = f"{mode} | run {run_id}" + (" | SMOKE: not a research result" if mode == "smoke" else "")

    # ---- contract (every invocation; must match the recorded digest on resume) -----------------------
    sub = cfg["data"]["subset"]
    ct = load_contract(cfg["stage0"]["run_dir"], REPO, sub)
    folds = fold_info(ct, cfg)
    fwd = p_forward(p_forward_cfg(cfg, ct), ct.n)
    cdig = contract_digest(ct, folds)
    if state.get("contract_sha256") and state["contract_sha256"] != cdig:
        log("resume refused: Stage 0 contract digest changed")
        return 4
    checks: dict = dict(ct.checks)
    if not ct.checks["stage0_contract_ok"]:
        checks["all_invariants_pass"] = False
        checks["blocker"] = "Stage 0 contract verification failed (see data checks); nothing trained"
        save_json(checks, run_dir / "checks.json")
        log(checks["blocker"] + f": {[k for k, v in ct.checks.items() if not v]}")
        return 3
    meta = dict(stage="spatial_stage05", stage0_run=ct.stage0_dir.name, contract_sha256=cdig, run_id=run_id,
                code_sha256=code, segments=ct.segments, file=ct.path.name)
    wanted = list(STAGES) if args.stage == "all" else ["prepare", args.stage]
    if args.stage == "analyze":
        missing = [s for s in ("fit-p", "oof") if s not in state["completed"]]
        if missing:
            log(f"analyze refused: stages {missing} not completed (OOF is required for P-RES / Probe B primary fits)")
            return 1
    timings, rss = {}, {}
    stage_out = {}
    for st in wanted:
        if st in state["completed"]:
            log(f"stage {st}: already completed, skipped")
            continue
        t0 = time.perf_counter()
        log(f"stage {st}: start")
        if st == "prepare":
            stage_out[st] = stage_prepare(ct, cfg, folds, fwd, run_dir, log)
            if not all(stage_out[st]["p_masks"].values()) or not stage_out[st]["eval_ok"]:
                save_json(dict(checks, masks_match_p_forward=False, all_invariants_pass=False,
                               blocker="P forward masks / eval budgets differ from Stage 0"), run_dir / "checks.json")
                return 3
            state["contract_sha256"] = cdig
        elif st == "fit-p":
            stage_out[st] = stage_fit_p(ct, cfg, fwd, run_dir, raw_dir, log, meta)
        elif st == "oof":
            stage_out[st] = stage_oof(ct, cfg, fwd, folds, run_dir, raw_dir, log, meta)
        elif st == "analyze":
            stage_out[st] = stage_analyze(ct, cfg, fwd, folds, run_dir, raw_dir, log, tag)
        timings[st] = time.perf_counter() - t0
        rss[st] = rss_mb()
        state["completed"].append(st)
        save_json(state, run_dir / "run_state.json")
        with open(run_dir / "completed.tsv", "a") as fp:
            fp.write(f"{st}\t{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\t{timings[st]:.1f}\n")
        log(f"stage {st}: done ({timings[st]:.1f}s, peak RSS {rss[st]:.0f} MB)")

    complete = all(s in state["completed"] for s in STAGES)
    summ = dict(run_id=run_id, mode=mode, version=__version__, status="complete" if complete else "partial",
                completed_stages=state["completed"], stage_seconds_this_invocation=timings,
                peak_rss_mb_by_stage=rss, total_seconds_this_invocation=time.perf_counter() - t_start,
                no_test_evaluation=True, raw_dir=str(raw_dir),
                note=None if complete else "partial run: OOF / analysis pending -> not a complete pilot or correction result")
    if "analyze" not in stage_out:
        save_json(summ, run_dir / "run_summary.json")
        log(f"partial run ({state['completed']}); resume with --resume {run_dir}")
        return 0
    res = stage_out["analyze"]
    fit_checks = json.loads((run_dir / "p_train" / "full_summary.json").read_text()).get("checks", {})
    checks.update(masks_match_p_forward=True, eval_budgets_match_stage0=True, **fit_checks, **res["checks"])
    expected = ["data/stage0_reference.json", "data/center_manifest_used.csv", "data/masks.csv", "data/fold_manifest.csv",
                "data/fold_summary.json", "data/normalization.json", "p_train/full_history.csv", "p_train/full_summary.json",
                "p_train/milestone_metrics.csv", "p_train/oof_summary.json",
                "analysis/similarity_summary.csv", "analysis/neighbor_ranking.csv", "analysis/local_random.csv",
                "analysis/residual_quality.csv", "analysis/milestone_summary.csv", "probes/metrics.csv",
                "probes/paired_summary.csv", "probes/context_weights.csv", "probes/primary_ranking.csv",
                "probes/oracle_diagnostics.csv"] + [f"figures/{f}" for f in (
                    "01_p_learning_curves.png", "02_similarity_vs_oracle.png", "03_similarity_saturation.png",
                    "04_neighbor_ranking.png", "05_probe_A_rmse.png", "06_probe_B_rmse.png",
                    "07_local_uniform_random_gain.png", "08_examples.png")]
    hard = ("stage0_contract_ok", "geometry_ok", "fb_pairing_ok", "patch_split_purity", "split_context_disjoint",
            "masks_match_stage0", "masks_match_p_forward", "no_test_waveform_read", "no_test_evaluation",
            "same_centers_all_arms", "same_masks_all_positions", "sparse_input_only", "p_cache_matches_live_inference",
            "p_dc_exact", "hard_dc_exact", "pres_oracle_same_J", "loo_linear_zero", "weights_finite_sum1", "oof_fb_same_fold",
            "oof_block_excluded", "oof_buffer_ok", "oof_norm_train_only", "oof_coverage_complete", "cache_provenance_ok",
            "probe_feature_dims_matched", "probe_b_requires_oof", "oracle_arms_diagnostic_only",
            "oracle_excluded_from_ranking", "metrics_finite_for_operational_arms")
    soft = [k for k in ("stage0_norm_recomputed_equal", "stage0_pod_recomputed_equal", "stage0_reproduction_within_tol")
            if checks.get(k) is False]
    if cfg["oracle"]["enabled"]:
        hard = hard + ("oracle_changes_under_perturbation",)
    checks["notes"] = res["notes"]
    checks["contract_mismatch_soft"] = soft
    write_summary(run_dir / "summary.md", mode, run_id, ct, cfg, res, {k: checks[k] for k in hard if k in checks}, None)
    missing = [e for e in expected + ["summary.md"] if not (run_dir / e).is_file()]
    checks["required_outputs_present"] = not missing
    checks["missing_outputs"] = missing
    failed = [k for k in hard if checks.get(k) is not True] + (["required_outputs_present"] if missing else [])
    failed += soft if ct.subset is None else []
    checks["failed"] = failed
    checks["all_invariants_pass"] = not failed
    save_json(checks, run_dir / "checks.json")
    save_json(dict(summ, analyze=dict(timings=res["timings"], reader=res["reader"], cache=res["cache"], device=res["device"],
                                      seconds=res["total_seconds"]),
                   all_invariants_pass=checks["all_invariants_pass"], neural_network="point-wise P only (Stage 0.5-A)"),
              run_dir / "run_summary.json")
    log(f"all_invariants_pass={checks['all_invariants_pass']} -> {run_dir}" + (f" FAILED: {failed}" if failed else ""))
    return 0 if checks["all_invariants_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
