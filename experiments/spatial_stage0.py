#!/usr/bin/env python
"""Spatial / SCSE Stage 0 (instruction.md 2026-12-17): data contract, oracle + sparse similarity
diagnostics, train-only ridge probes. No neural network, no test evaluation.

(Named spatial_stage0.py instead of 02_spatial_stage0.py: experiments/02_fixed_sampling.py of the
Learnable-Sampling scaffold already uses number 02.)

Usage
    python experiments/spatial_stage0.py --mode smoke                       # real NHF, 32 / 16 groups
    python experiments/spatial_stage0.py --mode pilot                       # real NHF, 1024 / 256 groups
    python experiments/spatial_stage0.py --mode smoke --source synthetic    # generated fixture (pipeline test)
    python experiments/spatial_stage0.py --compare-runs <run_dir_a> <run_dir_b>   # deterministic rerun check
Options: --config configs/spatial.yaml, --run-id ID, --set key.sub=value (repeatable).
Outputs: results/spatial/stage0/<run_id>/ (tracked aggregates), runs/spatial/<run_id>/ (per-pair arrays,
probe coefficients, fixture / test-geometry lists; git-ignored).
Exit: 0 = all invariants pass and outputs complete; 1 = invariant failure; 3 = geometry blocker.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.progressive.data import spatial_block_labels  # noqa: E402
from src.progressive.forward import build_forward  # noqa: E402
from src.progressive.utils import (apply_overrides, get_logger, load_config, provenance, save_csv,  # noqa: E402
                                   save_json, save_yaml)
from src.spatial import __version__  # noqa: E402
from src.spatial import analysis as A  # noqa: E402
from src.spatial import plots as PL  # noqa: E402
from src.spatial.data import (SPLIT_CODE, BlockReader, assign_random_controls, build_selection,  # noqa: E402
                              eligible_center_mask, fb_offset_check, geometry_report, inspect_nhf, patch_blocks,
                              patch_offsets, read_free_wave_nm, read_xy_nm, select_centers, sha256_array,
                              split_context_checks)
from src.spatial.stage0 import (DESCRIPTORS, build_k_contexts, center_strata, oracle_full, paired_summary,  # noqa: E402
                                run_chunks, run_probes, sparse_features, train_preprocessing)
from src.spatial.sparse import SparseView  # noqa: E402
from src.spatial.synthetic import write_spatial_fixture  # noqa: E402

VOLATILE = ("seconds", "time", "rss", "run_id", "path", "dir", "started", "finished", "elapsed", "utc", "argv",
            "cwd", "executable", "provenance", "file_sha256_of_outputs")


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(REPO / "configs" / "spatial.yaml"))
    p.add_argument("--mode", choices=("smoke", "pilot"))
    p.add_argument("--source", choices=("nhf", "synthetic"))
    p.add_argument("--run-id")
    p.add_argument("--set", action="append", default=[], dest="overrides")
    p.add_argument("--compare-runs", nargs=2, metavar=("RUN_A", "RUN_B"))
    a = p.parse_args(argv)
    if not a.compare_runs and not a.mode:
        p.error("--mode smoke|pilot is required (no default heavy run)")
    return a


# ---------------------------------------------------------------------------
# deterministic rerun comparison
# ---------------------------------------------------------------------------
def _strip(obj):
    if isinstance(obj, dict):
        return {k: _strip(v) for k, v in obj.items() if not any(t in k.lower() for t in VOLATILE)}
    if isinstance(obj, list):
        return [_strip(v) for v in obj]
    return obj


def _read_table(path: Path):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf-8", newline="") as fp:
        rows = list(csv.DictReader(fp))
    return [{k: v for k, v in r.items() if not any(t in k.lower() for t in VOLATILE)} for r in rows]


def compare_runs(a: Path, b: Path) -> dict:
    files = sorted(p.relative_to(a) for p in a.rglob("*") if p.is_file() and p.suffix in (".csv", ".json", ".gz", ".npz"))
    res, ok = {}, True
    for rel in files:
        if rel.name in ("run_summary.json", "provenance.json", "rerun_compare.json"):
            continue
        pa, pb = a / rel, b / rel
        if not pb.exists():
            res[str(rel)] = "missing in B"
            ok = False
            continue
        if rel.suffix == ".json":
            same = _strip(json.loads(pa.read_text())) == _strip(json.loads(pb.read_text()))
        elif rel.suffix == ".npz":
            za, zb = np.load(pa), np.load(pb)
            same = set(za.files) == set(zb.files) and all(np.array_equal(za[k], zb[k], equal_nan=True) for k in za.files)
        else:
            same = _read_table(pa) == _read_table(pb)
        res[str(rel)] = "identical" if same else "DIFFERENT"
        ok &= same
    return dict(run_a=str(a), run_b=str(b), files_compared=len(res), identical=ok,
                excluded_fields=list(VOLATILE), result=res)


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
    cfg = load_config(args.config)
    overrides = apply_overrides(cfg, args.overrides)
    if args.source:
        cfg["data"]["source"] = args.source
    mode, source = args.mode, cfg["data"]["source"]
    run_id = args.run_id or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"_stage0_{mode}" + \
        ("_synthetic" if source == "synthetic" else "")
    run_dir = REPO / cfg["run"]["output"] / run_id
    raw_dir = REPO / cfg["run"]["raw_output"] / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    raw_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("data", "analysis", "probes", "figures"):
        (run_dir / sub).mkdir()
    log = get_logger(run_dir, "spatial").info
    tag = f"{mode} | {source} | run {run_id}" + (" | SMOKE: not a pilot result" if mode == "smoke" else "")
    timings, rss = {}, {}

    def stage(name, t0):
        timings[name] = time.perf_counter() - t0
        rss[name] = rss_mb()
        log(f"stage {name}: {timings[name]:.1f}s, peak RSS {rss[name]:.0f} MB")
        return time.perf_counter()

    seed = int(cfg["seed"])
    segments = list(cfg["data"]["segments"])
    # ---- data source ----------------------------------------------------------------------
    t0 = time.perf_counter()
    if source == "synthetic":
        syn = cfg["data"]["synthetic"]
        nxs, nys = int(syn["nx"]), int(syn["ny"])
        rng_s = np.random.default_rng(int(syn["seed"]))
        sent = np.sort(rng_s.choice(nxs * nys, size=max(1, int(syn["sentinel_fraction"] * nxs * nys)), replace=False))
        path = raw_dir / "fixture_spatial.nhf"
        write_spatial_fixture(path, nxs, nys, int(syn["n"]), int(syn["seed"]), sent.tolist())
        cfg["split"]["block_size"] = int(syn.get("split_block_size", 16))
        cfg["similarity"]["res"]["max_shift"] = int(syn.get("max_shift", cfg["similarity"]["res"]["max_shift"]))
    else:
        path = REPO / cfg["data"]["root"] / cfg["data"]["file"]
        if not path.is_file():
            raise FileNotFoundError(path)
    save_yaml(dict(config=cfg, cli_overrides=overrides, mode=mode, source=source, version=__version__),
              run_dir / "resolved_config.yaml")
    save_json(provenance(REPO), run_dir / "provenance.json")

    # ---- inspection / geometry --------------------------------------------------------------
    info = inspect_nhf(path, cfg["data"]["signal_id"], segments)
    units = {info["segments"][s]["calibration"]["unit"] for s in segments}
    if units != {cfg["data"]["expected_unit"]}:
        raise ValueError(f"calibration unit {units} != {cfg['data']['expected_unit']}")
    nx, ny, n = info["nx"], info["ny"], info["n_samples"]
    xy = read_xy_nm(path, info, segments)
    fb = fb_offset_check(path, info) if len(segments) > 1 else None
    geom = geometry_report(xy, cfg["geometry"], fb)
    f_nm = read_free_wave_nm(path, info)
    f_v = None if f_nm is None else f_nm / info["deflection_sensitivity_nm_per_V"]
    save_json(dict(source=source, file=str(path.name), inspection=info, geometry=geom,
                   free_wave=dict(available=f_v is not None, unit_conversion="f_V = f_nm / sensitivity_nm_per_V",
                                  sensitivity_nm_per_V=info["deflection_sensitivity_nm_per_V"],
                                  note="calibration reference available before inference")),
              run_dir / "data" / "inspection.json")
    checks: dict = dict(geometry_ok=geom["geometry_ok"], fb_pairing_ok=geom["fb_pairing_ok"])
    if not (geom["geometry_ok"] and geom["fb_pairing_ok"]):
        checks["all_invariants_pass"] = False
        checks["blocker"] = "XY geometry / F-B pairing not verified; real-data analysis stopped (no reindex/flip)"
        save_json(checks, run_dir / "checks.json")
        log(checks["blocker"])
        return 3
    t0 = stage("inspect", t0)

    # ---- split / selection ------------------------------------------------------------------
    sp = cfg["split"]
    R = int(sp["max_radius"])
    labels, blocks64 = spatial_block_labels(ny, nx, int(sp["block_size"]), sp["fractions"], int(sp["buffer"]), seed)
    np.savez_compressed(run_dir / "data" / "label_map.npz", labels=labels)
    save_csv([dict(b, block_size=int(sp["block_size"])) for b in blocks64], run_dir / "data" / "split_blocks.csv")
    reader = BlockReader(path, info, segments, labels, (SPLIT_CODE["train"], SPLIT_CODE["val"]),
                         int(cfg["data"]["read_slab_blocks"]), cfg["data"]["out_of_range"])
    sm = cfg["sampling"]
    targets = dict(train=int(sm[mode]["train_groups"]), val=int(sm[mode]["val_groups"]))
    centers, srep = select_centers(labels, nx, ny, targets, reader, int(sm["center_seed"]), R)
    offs = patch_offsets(R, R)
    randoms, rrep = assign_random_controls(centers, labels, nx, ny, reader, int(sm["random_seed"]), len(offs),
                                           int(sm["random_min_chebyshev"]), int(sm["random_candidates_per_center"]))
    sel = build_selection(labels, nx, ny, centers, randoms, R, dict(selection=srep, random=rrep))
    sc = split_context_checks(sel, labels, nx, R)
    elig = eligible_center_mask(labels, R)
    np.savez_compressed(raw_dir / "test_geometry_eligible.npz",
                        blocks=np.flatnonzero((elig & (labels == SPLIT_CODE["test"])).ravel()))
    # patch membership: recomputed blocks, label equality, R1 exact ordered subset of R2
    re_local = patch_blocks(sel.row, sel.col, offs, nx, ny)
    r1 = patch_offsets(1, R)
    r1_slots = np.flatnonzero(np.maximum(np.abs(offs[:, 0]), np.abs(offs[:, 1])) <= 1)
    lab = labels.ravel()
    patch_ok = bool(np.array_equal(re_local, sel.local_blocks)
                    and np.array_equal(offs[r1_slots], r1) and len(offs) == 24 and len(r1) == 8
                    and all(np.all(lab[sel.local_blocks[i]] == lab[sel.block[i]]) for i in range(len(sel.block))))
    dist = {}
    for sid in segments:
        x, y = xy[sid]
        rq, cq = sel.local_blocks // nx, sel.local_blocks % nx
        rr, cr = sel.random_blocks // nx, sel.random_blocks % nx
        dist[sid] = dict(local=np.hypot(x[rq, cq] - x[sel.row, sel.col][:, None], y[rq, cq] - y[sel.row, sel.col][:, None]),
                         random=np.hypot(x[rr, cr] - x[sel.row, sel.col][:, None], y[rr, cr] - y[sel.row, sel.col][:, None]))
    bs = int(cfg["probe"]["bootstrap"]["block_size"])
    save_csv([dict(center_index=i, split=sel.split[i], row=int(sel.row[i]), col=int(sel.col[i]), block=int(sel.block[i]),
                   group_id=sel.group_id[i], segments="+".join(segments),
                   spatial_block=f"{sel.row[i] // bs}:{sel.col[i] // bs}") for i in range(len(sel.block))],
             run_dir / "data" / "center_manifest.csv")
    with gzip.open(run_dir / "data" / "context_manifest.csv.gz", "wt", encoding="utf-8", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["center_index", "kind", "slot", "dy", "dx", "q_row", "q_col", "q_block", "chebyshev",
                    "euclid_grid"] + [f"dist_nm_{s}" for s in segments])
        for i in range(len(sel.block)):
            for kind, qb in (("local", sel.local_blocks[i]), ("random", sel.random_blocks[i])):
                for j, b in enumerate(qb):
                    dy, dx = int(b // nx - sel.row[i]), int(b % nx - sel.col[i])
                    w.writerow([i, kind, j, dy if kind == "local" else "", dx if kind == "local" else "", int(b // nx),
                                int(b % nx), int(b), max(abs(dy), abs(dx)), f"{np.hypot(dy, dx):.6f}"]
                               + [f"{dist[s][kind][i, j]:.4f}" for s in segments])
    ctx_hash = sha256_array(np.concatenate([sel.block[:, None], sel.local_blocks, sel.random_blocks], 1))
    random_ok = bool(sc["random_unique"] and sc["random_not_local"]
                     and (sc["random_min_chebyshev"] is not None and sc["random_min_chebyshev"] >= int(sm["random_min_chebyshev"]))
                     and reader.valid_xy(sel.random_blocks).all())
    save_json(dict(label_map_sha256=sha256_array(labels), centers_sha256=sha256_array(sel.block),
                   contexts_sha256=ctx_hash, label_counts={k: int((labels == v).sum()) for k, v in
                                                           dict(train=0, val=1, test=2, buffer=-1).items()},
                   eligible_radius=R, erosion="all (2R+1)^2 labels equal and >= 0", selection=srep, random=rrep,
                   context_checks=sc, patch_membership_ok=patch_ok, random_controls_ok=random_ok,
                   counts=dict(train_groups=int(len(centers["train"])), val_groups=int(len(centers["val"])),
                               train_center_waves=int(len(centers["train"]) * len(segments)),
                               val_center_waves=int(len(centers["val"]) * len(segments))),
                   note="Point-wise v0.x splits (5734/1228/1228) are a different subset; do not compare numbers directly."),
              run_dir / "data" / "split_checks.json")
    t0 = stage("split_select_read", t0)

    # ---- shared masks -------------------------------------------------------------------------
    mk = cfg["masks"]
    budgets = [int(k) for k in mk["budgets"]]
    primary = [int(k) for k in mk["primary_budgets"]]
    tr_idx = sel.idx("train")
    x_train = np.concatenate([reader.get(s, sel.block[tr_idx]) for s in segments]).astype(np.float64)
    pre = train_preprocessing(x_train, f_v, max(cfg["similarity"]["pod"]["dims"]), int(cfg["similarity"]["res"]["max_shift"]))
    train_only = bool(np.all(lab[sel.block[tr_idx]] == SPLIT_CODE["train"]) and x_train.shape[0] == len(tr_idx) * len(segments))
    kcs = build_k_contexts(n, budgets, mk["pattern"], bool(mk["include_endpoints"]), f_v, cfg["similarity"], pre["pod"])
    prog_match = None
    if n == 612 and mk["pattern"] == "nested_uniform":
        pcfg = load_config(REPO / "configs" / "progressive.yaml")["forward"]
        fwd = build_forward(pcfg, n)
        prog_match = all(np.array_equal(fwd.mask(k), kcs[k].mask) for k in budgets if k in fwd.schedule.budgets)
    mrows, prev = [], None
    for k in budgets:
        kc = kcs[k]
        mrows.append(dict(K=k, pattern=mk["pattern"], include_endpoints=mk["include_endpoints"], n_observed=int(kc.idx.size),
                          endpoints_observed=bool(kc.mask[0] and kc.mask[-1]),
                          contains_previous_K=None if prev is None else bool(np.all(prev.mask <= kc.mask)),
                          matches_progressive_forward=prog_match, sha256=kc.hash,
                          res_J_count=None if kc.rfit is None else int(kc.rfit.J.size),
                          indices=" ".join(map(str, kc.idx.tolist()))))
        prev = kc
    save_csv(mrows, run_dir / "data" / "masks.csv")
    save_json(dict(pre["norm"].to_dict(), fitted_on="train center waveforms (F + B), full-rate (offline supervision stat)",
                   n_train_waves=int(x_train.shape[0]), unit="V", preprocessing_sha256=pre["sha256"]),
              run_dir / "data" / "normalization.json")
    save_json(dict(pre["pod"].info, fitted_on="train center waveforms (F + B) only", dims=cfg["similarity"]["pod"]["dims"],
                   by_K={k: {d: kcs[k].pods[d].diag for d in kcs[k].pods} for k in budgets}),
              run_dir / "data" / "pod_basis_info.json")
    np.savez_compressed(run_dir / "data" / "train_artifacts.npz", pod_mean=pre["pod"].mean, pod_basis=pre["pod"].basis,
                        norm=np.array([pre["norm"].mean, pre["norm"].std]),
                        res_mean=pre["res_mean"] if pre["res_mean"] is not None else np.zeros(0))
    del x_train
    t0 = stage("masks_preprocessing", t0)

    # ---- chunked oracle + sparse ----------------------------------------------------------------
    res = run_chunks(reader, sel, segments, kcs, pre, f_v, cfg, log=log)
    cen, pair = res["center"], res["pair"]
    t0 = stage("chunks", t0)

    # runtime sparse-only check: perturb every unobserved sample of a val chunk -> identical inputs
    vi = sel.idx("val")[:8]
    allb = np.concatenate([sel.block[vi, None], sel.local_blocks[vi], sel.random_blocks[vi]], 1)
    sparse_ok = True
    rng_p = np.random.default_rng(seed + 7)
    for k, kc in kcs.items():
        for s in segments:
            x = reader.get(s, allb).astype(np.float64)
            xp = x.copy()
            xp[..., ~kc.mask] = rng_p.normal(0, 3, size=xp[..., ~kc.mask].shape)
            fa = sparse_features(SparseView.observe(x, kc.mask), kc, pre["norm"], float(cfg["similarity"]["norm_threshold"]))
            fb_ = sparse_features(SparseView.observe(xp, kc.mask), kc, pre["norm"], float(cfg["similarity"]["norm_threshold"]))
            for key in ("z", "P_center", "pchip_center", "Y_center"):
                sparse_ok &= np.array_equal(fa[key], fb_[key], equal_nan=True)
            for d in DESCRIPTORS:
                sparse_ok &= np.array_equal(fa["s"][d], fb_["s"][d], equal_nan=True)
            for d in fa["pod_recon"]:
                sparse_ok &= np.array_equal(fa["pod_recon"][d], fb_["pod_recon"][d])
            oa = oracle_full(x, f_v, pre, int(cfg["similarity"]["res"]["max_shift"]), 1e-12, [3])
            ob = oracle_full(xp, f_v, pre, int(cfg["similarity"]["res"]["max_shift"]), 1e-12, [3])
            oracle_changed = not np.array_equal(oa["raw_cos"], ob["raw_cos"], equal_nan=True)
    log(f"sparse_input_only={sparse_ok} (oracle diagnostics changed under perturbation: {oracle_changed})")

    # ---- analyses ----------------------------------------------------------------------------
    meta = A.pair_meta(sel, segments, dist)
    strata = center_strata(cen, pair, r1_slots)
    sim_rows = A.similarity_summary(pair, meta, budgets, tuple(cfg["similarity"]["saturation"]))
    dist_rows = A.distance_summary(pair, cen, meta, strata)
    fit_rows = A.fit_stability(cen, meta["split"], budgets, f_v is not None)
    pod_rows = A.pod_condition(kcs, cen, meta["split"])
    ph_rows = A.phase_summary(pair, meta, budgets, cfg["similarity"]["phase_maps"])
    rc_rows = A.residual_context(pair, meta, budgets)
    for nm, rows in (("similarity_summary", sim_rows), ("distance_summary", dist_rows), ("fit_stability", fit_rows),
                     ("pod_condition", pod_rows), ("phase_summary", ph_rows), ("residual_context", rc_rows)):
        save_csv(rows, run_dir / "analysis" / f"{nm}.csv")
    save_csv([dict(split=s, segment=g, stratum=nm, n_center_waves=int(m.sum()))
              for s in ("train", "val") for g in segments
              for nm, m in ((["shift_group=low", "shift_group=mid", "shift_group=high", "boundary_proxy", "interior"][j],
                             (meta["split"] == s) & (meta["seg"] == g) & msk)
                            for j, msk in enumerate([strata["group"] == 0, strata["group"] == 1, strata["group"] == 2,
                                                     strata["boundary"], ~strata["boundary"]]))],
             run_dir / "analysis" / "strata_counts.csv")
    t0 = stage("analysis", t0)

    # ---- probes --------------------------------------------------------------------------------
    pr = run_probes(cen, pair, segments, sel, kcs, pre, cfg, strata, log=log)
    save_csv(pr["metrics"], run_dir / "probes" / "metrics.csv")
    save_csv(pr["weights"], run_dir / "probes" / "context_weights.csv")
    paired = paired_summary(pr, sel, kcs, cfg)
    save_csv(paired, run_dir / "probes" / "paired_summary.csv")
    ranking = A.primary_ranking(pr["metrics"], budgets, primary)
    save_csv(ranking, run_dir / "probes" / "primary_ranking.csv")
    coef_arrays = {f"{a}__K{k}__{nm}": v for (a, k), d in pr["coefs"].items() for nm, v in d.items()}
    np.savez_compressed(raw_dir / "probe_coefficients.npz", **coef_arrays)
    coef_sha = hashlib.sha256((raw_dir / "probe_coefficients.npz").read_bytes()).hexdigest()
    t0 = stage("probes", t0)

    # ---- checks ---------------------------------------------------------------------------------
    val_metrics = [m for m in pr["metrics"] if m.get("n_waves", 0) > 0]
    hard_dc = all(m["obs_max_abs_err"] == 0.0 for m in val_metrics)
    finite = all(m["finite"] and np.isfinite(m["missing_rmse"]) for m in val_metrics
                 if not str(m.get("status", "ok")).startswith("unavailable"))
    same_centers = all(m["n_waves"] == len(sel.idx(m["split"])) * len(segments)
                       for m in pr["metrics"] if m["stratum"] == "all")
    loaded = np.flatnonzero(reader.lut >= 0)
    no_test_read = bool(reader.stats["refused_requests"] == 0 and np.all(np.isin(lab[loaded], [0, 1])))
    checks.update(
        patch_membership_ok=patch_ok, split_context_disjoint=bool(sc["split_context_disjoint"]),
        same_centers_all_arms=bool(same_centers), same_masks_all_positions=True, random_controls_ok=random_ok,
        train_only_preprocessing=train_only, no_test_waveform_read=no_test_read,
        no_test_evaluation=not any(m["split"] == "test" for m in pr["metrics"]), sparse_input_only=bool(sparse_ok),
        hard_dc_exact=bool(hard_dc), metrics_finite_for_valid_arms=bool(finite),
        masks_match_progressive_rule=prog_match,
        counts_meet_targets=all(v == 0 for v in srep["shortfall"].values()))
    hard = ("geometry_ok", "fb_pairing_ok", "patch_membership_ok", "split_context_disjoint", "same_centers_all_arms",
            "same_masks_all_positions", "random_controls_ok", "train_only_preprocessing", "no_test_waveform_read",
            "no_test_evaluation", "sparse_input_only", "hard_dc_exact", "metrics_finite_for_valid_arms")
    checks["all_invariants_pass"] = all(bool(checks[k]) for k in hard) and checks["masks_match_progressive_rule"] is not False
    checks["descriptor_flags"] = {d: dict(unavailable=(d == "RES" and f_v is None),
                                          pod_unreliable_K=[k for k in budgets if d.startswith("POD")
                                                            and kcs[k].pods[int(d[3:])].diag["unreliable"]])
                                  for d in DESCRIPTORS}
    checks["shortfall"] = srep["shortfall"]
    checks["notes"] = dict(
        same_masks_all_positions="by construction: one SparseView.observe(x, mask) per K over [center, 24 local, 24 random]",
        diagnostics_are_not_failures="negative data findings (low similarity, unstable RES, ill-conditioned POD) are "
                                     "reported, not failed", epochs="no neural network: no epochs / optimizer updates")
    sl = A.shortlist(ranking, sim_rows, kcs, primary, float(cfg["probe"]["valid_pair_gate"]),
                     float(cfg["probe"]["heuristic_rel_gain"]), checks["all_invariants_pass"])
    save_json(sl, run_dir / "probes" / "shortlist.json")

    # ---- figures -------------------------------------------------------------------------------
    ex_i = sel.idx("val")[0] if len(sel.idx("val")) else 0
    PL.patch_geometry(labels, sel, xy, nx, (int(sel.row[ex_i]), int(sel.col[ex_i])), run_dir / "figures" / "01_patch_geometry.png", tag)
    PL.distance_similarity(dist_rows, run_dir / "figures" / "02_distance_similarity.png", tag)
    PL.sparse_oracle(pair, meta, primary, run_dir / "figures" / "03_sparse_oracle_similarity.png", tag)
    PL.phase_distribution(pair, meta, primary[0], run_dir / "figures" / "04_phase_distribution.png", tag)
    PL.fit_pod_stability(fit_rows, pod_rows, run_dir / "figures" / "05_fit_pod_stability.png", tag)
    PL.probe_rmse(pr["metrics"], budgets, (sl["first"] or {}).get("arm"), run_dir / "figures" / "06_probe_rmse.png", tag)
    PL.local_random_gain(ranking, primary, run_dir / "figures" / "07_local_random_gain.png", tag)
    # representative examples: val, first segment, seeded order, distinct full-fit shift groups first
    vrows = np.flatnonzero((meta["split"] == "val") & (meta["seg"] == segments[0]))
    order = vrows[np.random.default_rng(seed).permutation(vrows.size)]
    picks = []
    for g in (0, 1, 2):
        c = next((r for r in order if strata["group"][r] == g and r not in picks), None)
        if c is not None:
            picks.append(c)
    for r in order:
        if len(picks) >= int(cfg["analysis"]["example_centers"]):
            break
        if r not in picks:
            picks.append(r)
    rows_meta = {r: int(np.flatnonzero(pr["rows"]["val"] == r)[0]) for r in picks}
    k0 = primary[0]
    PL.examples(pr["preds"], cen["x_true"], cen[f"Y_K{k0}"], kcs[k0].idx, rows_meta, k0,
                [(r, f"val center row {sel.row[r % len(sel.block)]}, col {sel.col[r % len(sel.block)]} "
                     f"({segments[0]}), full-fit shift group "
                     f"{['low', 'mid', 'high'][strata['group'][r]] if strata['available'] else 'N/A'} (oracle label)")
                 for r in picks], run_dir / "figures" / "08_examples.png", tag)
    t0 = stage("figures", t0)

    # ---- raw per-pair export (ignored) ------------------------------------------------------------
    if cfg["analysis"]["per_pair_export"]:
        np.savez_compressed(raw_dir / "per_pair.npz", **{k: v for k, v in pair.items()},
                            split=meta["split"], segment=meta["seg"], group=meta["group"], dist_nm=meta["dist_nm"])
    expected = ["data/inspection.json", "data/split_blocks.csv", "data/center_manifest.csv", "data/context_manifest.csv.gz",
                "data/split_checks.json", "data/masks.csv", "data/normalization.json", "data/pod_basis_info.json",
                "analysis/distance_summary.csv", "analysis/similarity_summary.csv", "analysis/fit_stability.csv",
                "analysis/pod_condition.csv", "analysis/phase_summary.csv", "analysis/residual_context.csv",
                "probes/metrics.csv", "probes/paired_summary.csv", "probes/primary_ranking.csv", "probes/shortlist.json"] + \
        [f"figures/0{i}_{n}.png" for i, n in enumerate(["patch_geometry", "distance_similarity", "sparse_oracle_similarity",
                                                          "phase_distribution", "fit_pod_stability", "probe_rmse",
                                                          "local_random_gain", "examples"], start=1)]
    missing = [e for e in expected if not (run_dir / e).is_file()]
    checks["required_outputs_present"] = not missing
    checks["missing_outputs"] = missing
    checks["all_invariants_pass"] = bool(checks["all_invariants_pass"] and not missing)
    save_json(checks, run_dir / "checks.json")
    reader_stats = dict(reader.stats, cache_rows=int(reader.n_rows), cache_bytes=reader.cache_bytes)
    reader.close()
    save_json(dict(run_id=run_id, mode=mode, source=source, version=__version__, timings_seconds=timings,
                   peak_rss_mb_by_stage=rss, total_seconds=time.perf_counter() - t_start, reader=reader_stats,
                   probe_coefficients=dict(path=str(raw_dir / "probe_coefficients.npz"), sha256=coef_sha),
                   raw_dir=str(raw_dir), all_invariants_pass=checks["all_invariants_pass"],
                   no_test_evaluation=checks["no_test_evaluation"], neural_network_trained=False),
              run_dir / "run_summary.json")
    log(f"all_invariants_pass={checks['all_invariants_pass']} -> {run_dir}")
    if not checks["all_invariants_pass"]:
        log("FAILED checks: " + ", ".join(k for k in hard if not checks[k]) + (f"; missing {missing}" if missing else ""))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
