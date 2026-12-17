"""Stage 0 pipeline: data contract -> oracle / sparse similarity diagnostics -> ridge probes.

Everything here is train/validation only. Test is a geometry-only reservation (no reads).
Order of operations (split before any statistic):
  1. inspect + geometry check (blocker on failure)          -> data/inspection.json
  2. label map (existing spatial_block_labels), radius-2 erosion, seeded center draw with
     raw-validity QC, random controls                         -> data/*manifest*, split_checks.json
  3. shared masks                                             -> data/masks.csv
  4. train-only preprocessing on TRAIN centers (F + B): scalar AffineNorm, POD basis,
     mean full-fit residual curve (oracle-only)               -> normalization.json, pod_basis_info.json
  5. chunked per-center processing: oracle (full-rate) quantities are computed in a separate
     code path from the sparse inputs (SparseView.observe is the only full->sparse step)
  6. analyses (Stage 0-A) and ridge probes (Stage 0-B)
"""
from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field

import numpy as np

from src.progressive.data import AffineNorm
from src.progressive.features import shift_group

from .probes import (RidgeProbe, block_bootstrap, center_metrics, context_weights, hard_dc, interp_linear_sparse,
                     interp_pchip_sparse, weighted_context)
from .similarity import PODBasis, PODSparse, SparseRefFit, cosine, full_reference_fit, phase
from .sparse import SparseView, mask_hash, shared_mask

DESCRIPTORS = ("RAW", "RES", "POD3", "POD8", "POD16")
EUCLID_BINS = {1.0: "1", math.sqrt(2): "sqrt2", 2.0: "2", math.sqrt(5): "sqrt5", math.sqrt(8): "sqrt8"}


def _bin_name(d: float) -> str:
    for v, nme in EUCLID_BINS.items():
        if abs(d - v) < 1e-9:
            return nme
    return f"{d:.3f}"


def train_preprocessing(x_train_centers: np.ndarray, f_v: np.ndarray | None, dmax: int, max_shift: int) -> dict:
    """All fitted statistics; input = full-rate TRAIN center waveforms (F + B) only, float [M, N] V."""
    x = np.asarray(x_train_centers, dtype=np.float64)
    norm = AffineNorm.fit(x)
    pod = PODBasis.fit(x, dmax)
    res_mean = None
    if f_v is not None:
        res_mean = full_reference_fit(x, f_v, max_shift)["residual"].mean(0)
    h = hashlib.sha256()
    for a in (np.array([norm.mean, norm.std]), pod.mean, pod.basis) + ((res_mean,) if res_mean is not None else ()):
        h.update(np.ascontiguousarray(a).tobytes())
    return dict(norm=norm, pod=pod, res_mean=res_mean, sha256=h.hexdigest())


@dataclass
class KContext:
    k: int
    mask: np.ndarray
    idx: np.ndarray
    hash: str
    rfit: SparseRefFit | None
    pods: dict = field(default_factory=dict)


def build_k_contexts(n: int, budgets, pattern: str, include_endpoints: bool, f_v, cfg_sim: dict, pod: PODBasis) -> dict:
    out = {}
    for k in budgets:
        m = shared_mask(n, int(k), pattern, include_endpoints)
        idx = np.flatnonzero(m).astype(np.int64)
        rf = None
        if f_v is not None:
            r = cfg_sim["res"]
            rf = SparseRefFit(f_v, idx, int(r["max_shift"]), int(r["min_points"]), float(cfg_sim["norm_threshold"]),
                              float(r["tie_rtol"]), float(r["tie_atol"]))
        pods = {d: PODSparse(pod, idx, d, float(cfg_sim["pod"]["ridge_rel"]), float(cfg_sim["pod"]["max_condition"]))
                for d in cfg_sim["pod"]["dims"]}
        out[int(k)] = KContext(int(k), m, idx, mask_hash(idx), rf, pods)
    return out


# ---------------------------------------------------------------------------
# per-chunk computation
# ---------------------------------------------------------------------------
def sparse_features(view: SparseView, kc: KContext, norm: AffineNorm, thr: float) -> dict:
    """Inference-path quantities from observed samples ONLY (view [c, 1 + 48, K]: center, 24 local,
    24 random). Returns sparse similarities s[desc] [c, 48], z [c, 49, K], P_center [c, N],
    pchip_center [c, N], pod_recon[d] [c, N], RES fit info for every position."""
    vals = view.values
    out: dict = dict(s={}, reason={})
    s, r = cosine(vals[:, :1], vals[:, 1:], thr)
    out["s"]["RAW"], out["reason"]["RAW"] = s, r
    if kc.rfit is not None and kc.rfit.available:
        rf = kc.rfit.fit(view)
        s, r = cosine(rf["residual"][:, :1], rf["residual"][:, 1:], thr, rf["valid"][:, :1], rf["valid"][:, 1:])
        out["rfit"] = rf
    else:
        shp = vals.shape[:1] + (vals.shape[1] - 1,)
        s, r = np.full(shp, np.nan), np.full(shp, 4, np.int8)
        out["rfit"] = None
    out["s"]["RES"], out["reason"]["RES"] = s, r
    out["pod_coeffs"] = {}
    for d, ps in kc.pods.items():
        a = ps.coeffs(view)
        out["pod_coeffs"][d] = a
        s, r = cosine(a[:, :1], a[:, 1:], thr)
        out["s"][f"POD{d}"], out["reason"][f"POD{d}"] = s, r
    out["z"] = (vals - norm.mean) / norm.std
    cview = SparseView(vals[:, :1], view.idx, view.n)
    out["P_center"] = interp_linear_sparse(cview)[:, 0]
    out["pchip_center"] = interp_pchip_sparse(cview)[:, 0]
    out["pod_recon"] = {d: kc.pods[d].reconstruct(cview)[:, 0] for d in kc.pods}
    out["Y_center"] = vals[:, 0]
    return out


def oracle_full(x: np.ndarray, f_v, pre: dict, max_shift: int, thr: float, dims) -> dict:
    """ORACLE (analysis only): full-rate similarities and fits; x [c, 49, N] V."""
    c, q1, n = x.shape
    xc, xq = x[:, :1], x[:, 1:]
    out = {}
    out["raw_cos"], _ = cosine(xc, xq, thr)
    out["pearson"], _ = cosine(xc - xc.mean(-1, keepdims=True), xq - xq.mean(-1, keepdims=True), thr)
    if f_v is not None:
        ff = full_reference_fit(x.reshape(-1, n), f_v, max_shift)
        res = ff["residual"].reshape(c, q1, -1)
        out["fit"] = {k: ff[k].reshape(c, q1) for k in ("shift", "a", "b", "r2")}
        out["residual"] = res
        out["res_cos"], _ = cosine(res[:, :1], res[:, 1:], thr)
        rc = res - pre["res_mean"]
        out["res_centered_cos"], _ = cosine(rc[:, :1], rc[:, 1:], thr)
    pc = pre["pod"].oracle_coeffs(x, max(dims))
    out["pod_coeffs"] = pc
    for d in dims:
        out[f"pod{d}_cos"], _ = cosine(pc[:, :1, :d], pc[:, 1:, :d], thr)
    return out


def run_chunks(reader, sel, segments, kcs: dict, pre: dict, f_v, cfg: dict, chunk: int = 64, log=print) -> dict:
    """Loop over segments x center chunks. Returns per-center (C rows per segment) and per-pair
    (C x 48 per segment) arrays, concatenated over segments in order [seg0 centers..., seg1 ...]."""
    thr = float(cfg["similarity"]["norm_threshold"])
    ms = int(cfg["similarity"]["res"]["max_shift"])
    dims = list(cfg["similarity"]["pod"]["dims"])
    all_blocks = np.concatenate([sel.block[:, None], sel.local_blocks, sel.random_blocks], axis=1)
    C = len(sel.block)
    cen: dict = {}
    pair: dict = {}

    def put(store, key, arr, seg_i, sl):
        if key not in store:
            store[key] = np.full((len(segments) * C,) + arr.shape[1:], np.nan if arr.dtype.kind == "f" else 0,
                                 dtype=arr.dtype)
        store[key][seg_i * C + sl.start: seg_i * C + sl.stop] = arr

    for si, sid in enumerate(segments):
        for c0 in range(0, C, chunk):
            sl = slice(c0, min(C, c0 + chunk))
            x = reader.get(sid, all_blocks[sl]).astype(np.float64)                   # [c, 49, N] (cache)
            if not np.isfinite(x).all():
                raise ValueError("non-finite waveform in a selected (QC-valid) position")
            orc = oracle_full(x, f_v, pre, ms, thr, dims)
            for key in ("raw_cos", "pearson", "res_cos", "res_centered_cos") + tuple(f"pod{d}_cos" for d in dims):
                if key in orc:
                    put(pair, f"oracle_{key}", orc[key], si, sl)
            if "fit" in orc:
                for kk in ("shift", "a", "b", "r2"):
                    put(cen, f"full_{kk}", orc["fit"][kk][:, 0], si, sl)
                    put(pair, f"q_full_{kk}", orc["fit"][kk][:, 1:], si, sl)
            put(cen, "x_true", x[:, 0], si, sl)
            for k, kc in kcs.items():
                view = SparseView.observe(x, kc.mask)                                 # the only full->sparse step
                sf = sparse_features(view, kc, pre["norm"], thr)
                for dname in DESCRIPTORS:
                    put(pair, f"s_{dname}_K{k}", sf["s"][dname], si, sl)
                    put(pair, f"reason_{dname}_K{k}", sf["reason"][dname], si, sl)
                put(cen, f"z_K{k}", sf["z"], si, sl)                                    # [c, 49, K]
                put(cen, f"P_K{k}", sf["P_center"], si, sl)
                put(cen, f"pchip_K{k}", sf["pchip_center"], si, sl)
                put(cen, f"Y_K{k}", sf["Y_center"], si, sl)
                for d in dims:
                    put(cen, f"podrecon{d}_K{k}", sf["pod_recon"][d], si, sl)
                    # coefficient error vs oracle projection (center only; analysis)
                    a_or = orc["pod_coeffs"][:, 0, :d]
                    err = np.linalg.norm(sf["pod_coeffs"][d][:, 0] - a_or, axis=-1)
                    put(cen, f"podcoef_relerr{d}_K{k}", err / np.maximum(np.linalg.norm(a_or, axis=-1), 1e-300),
                        si, sl)
                rf = sf["rfit"]
                if rf is not None:
                    for kk in ("shift", "a", "b", "r2", "valid"):
                        put(cen, f"sfit_{kk}_K{k}", rf[kk][:, 0], si, sl)
                    if "residual" in orc:                                              # oracle diagnostic RES_J
                        jc = kc.rfit.J - ms
                        rj = orc["residual"][:, :, jc]
                        s, _ = cosine(rj[:, :1], rj[:, 1:], thr)
                        put(pair, f"oracle_resJ_cos_K{k}", s, si, sl)
                # residual of linear interpolation at missing indices (ORACLE diagnostic, all positions)
                p_all = interp_linear_sparse(view)                                     # [c, 49, N]
                e = (x - p_all)[..., ~kc.mask]
                s, _ = cosine(e[:, :1], e[:, 1:], thr)
                put(pair, f"e_cos_K{k}", s, si, sl)
                ec = e - e.mean(-1, keepdims=True)
                s, _ = cosine(ec[:, :1], ec[:, 1:], thr)
                put(pair, f"e_corr_K{k}", s, si, sl)
                rm = np.sqrt(np.mean(e ** 2, -1))
                ma = np.mean(np.abs(e), -1)
                put(pair, f"e_rmse_absdiff_K{k}", np.abs(rm[:, 1:] - rm[:, :1]), si, sl)
                put(pair, f"e_mae_absdiff_K{k}", np.abs(ma[:, 1:] - ma[:, :1]), si, sl)
        log(f"chunks done: segment {sid}")
    return dict(center=cen, pair=pair, C=C)


# ---------------------------------------------------------------------------
# strata
# ---------------------------------------------------------------------------
def center_strata(cen: dict, pair: dict, r1_slots: np.ndarray) -> dict:
    """Shift group of each center wave (full-fit, oracle stratification only) and boundary proxy:
    at least one of the 8 neighbours with a valid full fit has a different shift group."""
    if "full_shift" not in cen:
        n = len(cen["x_true"])
        return dict(group=np.full(n, -1), boundary=np.zeros(n, bool), available=False)
    g = shift_group(cen["full_shift"])
    qg = shift_group(pair["q_full_shift"][:, r1_slots])
    qv = np.isfinite(pair["q_full_a"][:, r1_slots])
    boundary = np.any(qv & (qg != g[:, None]), axis=1)
    return dict(group=g, boundary=boundary, available=True)


# ---------------------------------------------------------------------------
# probes
# ---------------------------------------------------------------------------
def probe_arms(dims) -> list[dict]:
    arms = [dict(arm="LIN", kind="baseline", context="none", radius=0, similarity="none"),
            dict(arm="PCHIP", kind="baseline", context="none", radius=0, similarity="none")]
    arms += [dict(arm=f"POD_RECON_{d}", kind="pod", context="none", radius=0, similarity=f"POD{d}", d=d) for d in dims]
    arms += [dict(arm="CENTER", kind="ridge", context="none", radius=0, similarity="none"),
             dict(arm="CENTER_DUP", kind="ridge", context="dup", radius=0, similarity="none")]
    for r in (1, 2):
        for ctx, pre in (("local", "LOCAL"), ("random", "RAND")):
            arms.append(dict(arm=f"{pre}_MEAN_R{r}", kind="ridge", context=ctx, radius=r, similarity="uniform"))
            for dn in DESCRIPTORS:
                arms.append(dict(arm=f"{pre}_{dn}_R{r}", kind="ridge", context=ctx, radius=r, similarity=dn))
    return arms


def _context_feature(cen, pair, arm, k, rows, slots, beta):
    """[z_p, sum_q w_pq z_q] for the given rows; returns features and weight diagnostics."""
    z = cen[f"z_K{k}"][rows]                                     # [n, 49, K]
    zc = z[:, 0]
    if arm["context"] == "none":
        return zc, None
    if arm["context"] == "dup":
        return np.concatenate([zc, zc], 1), None
    off = 1 if arm["context"] == "local" else 25
    zq = z[:, off + slots]                                       # [n, Q, K]
    if arm["similarity"] == "uniform":
        w = np.full(zq.shape[:2], 1.0 / zq.shape[1])
        wd = dict(fallback=np.zeros(len(rows), bool), n_eff=np.full(len(rows), float(zq.shape[1])),
                  n_valid=np.full(len(rows), zq.shape[1]), entropy=np.full(len(rows), np.log(zq.shape[1])))
    else:
        s = pair[f"s_{arm['similarity']}_K{k}"][rows][:, (off - 1) + slots]
        wd = context_weights(s, beta)
        w = wd["w"]
    return np.concatenate([zc, weighted_context(zq, w)], 1), wd


def run_probes(cen, pair, segments, sel, kcs, pre, cfg, strata, log=print) -> dict:
    """Fit each arm per K on TRAIN center waves (F + B), evaluate on train (sanity) and val."""
    dims = list(cfg["similarity"]["pod"]["dims"])
    beta = float(cfg["probe"]["softmax_beta"])
    lam = float(cfg["probe"]["ridge_lambda"])
    floor = float(cfg["probe"]["scale_floor"])
    C = len(sel.block)
    nseg = len(segments)
    split = np.tile(sel.split, nseg)
    seg = np.repeat(np.asarray(segments), C)
    rows = {s: np.flatnonzero(split == s) for s in ("train", "val")}
    offs = sel.offsets
    cheb = np.maximum(np.abs(offs[:, 0]), np.abs(offs[:, 1]))
    slots = {1: np.flatnonzero(cheb <= 1), 2: np.arange(len(offs))}
    sigma = pre["norm"].std
    arms = probe_arms(dims)
    metrics, per_group, preds, wdiag, coefs = [], {}, {}, [], {}
    for k, kc in kcs.items():
        miss = ~kc.mask
        for arm in arms:
            t0 = time.perf_counter()
            status, info = "ok", {}
            xh = {}
            if arm["kind"] == "baseline":
                for s, r in rows.items():
                    base = cen[f"P_K{k}"][r] if arm["arm"] == "LIN" else cen[f"pchip_K{k}"][r]
                    xh[s] = base
            elif arm["kind"] == "pod":
                for s, r in rows.items():
                    xh[s] = cen[f"podrecon{arm['d']}_K{k}"][r]
                info = dict(kc.pods[arm["d"]].diag)
            else:
                feats, wds = {}, {}
                for s, r in rows.items():
                    sl = slots[arm["radius"]] if arm["radius"] else None
                    feats[s], wds[s] = _context_feature(cen, pair, arm, k, r, sl, beta)
                target = (cen["x_true"][rows["train"]] - cen[f"P_K{k}"][rows["train"]])[:, miss] / sigma
                probe = RidgeProbe(lam, floor).fit(feats["train"], target)
                info = dict(probe.info)
                if not probe.info["finite"]:
                    status = "unavailable: non-finite ridge solution"
                coefs[(arm["arm"], k)] = dict(w=probe.w, f_mean=probe.f_mean, f_scale=probe.f_scale, e_mean=probe.e_mean)
                for s, r in rows.items():
                    e_hat = probe.predict(feats[s])
                    full = cen[f"P_K{k}"][r].copy()
                    full[:, miss] = full[:, miss] + sigma * e_hat
                    xh[s] = full
                    if wds[s] is not None:
                        wdiag.append(dict(arm=arm["arm"], K=k, split=s, fallback_rate=float(wds[s]["fallback"].mean()),
                                          mean_valid_weights=float(np.mean(wds[s]["n_valid"])),
                                          mean_entropy=float(np.mean(wds[s]["entropy"])),
                                          mean_n_eff=float(np.mean(wds[s]["n_eff"]))))
            secs = time.perf_counter() - t0
            for s, r in rows.items():
                view = SparseView(cen[f"Y_K{k}"][r][:, None, :], kc.idx, kc.mask.size)
                xd = hard_dc(xh[s], view)
                if s == "val" and arm["arm"] in ("LIN", "CENTER", "LOCAL_MEAN_R1", "RAND_MEAN_R1", "LOCAL_RAW_R1",
                                                    "LOCAL_RES_R1", "LOCAL_POD8_R1", "PCHIP", "POD_RECON_8"):
                    preds[(arm["arm"], k)] = xd
                strata_sets = [("all", np.ones(len(r), bool))]
                strata_sets += [(f"segment={g}", seg[r] == g) for g in segments]
                if strata["available"]:
                    for g in (0, 1, 2):
                        strata_sets.append((f"shift_group={['low', 'mid', 'high'][g]}", strata["group"][r] == g))
                    strata_sets += [("boundary_proxy", strata["boundary"][r]), ("interior", ~strata["boundary"][r])]
                for sname, msk in strata_sets:
                    if not msk.any():
                        metrics.append(dict(split=s, arm=arm["arm"], K=k, stratum=sname, n_waves=0, status="empty"))
                        continue
                    m = center_metrics(xd[msk], cen["x_true"][r][msk], kc.mask)
                    sq = m.pop("_sq")
                    row = dict(split=s, arm=arm["arm"], kind=arm["kind"], pattern="nested_uniform",
                               radius=arm["radius"], context=arm["context"], similarity=arm["similarity"], K=k,
                               stratum=sname, n_groups=int(np.unique(sel.group_id[r[msk] % C]).size), **m,
                               missing_rmse_mV=m["missing_rmse"] * 1e3, fit_seconds=secs, status=status,
                               diagnostic_only=bool(arm["kind"] == "pod" and info.get("unreliable")
                                                    or (arm["similarity"].startswith("POD")
                                                        and kc.pods[int(arm["similarity"][3:])].diag["unreliable"])),
                               **{f"ridge_{kk}": v for kk, v in info.items()
                                  if kk in ("n_constant_columns", "gram_condition", "solver", "d")})
                    metrics.append(row)
                    if sname == "all":
                        per_group[(s, arm["arm"], k)] = sq
    return dict(metrics=metrics, per_wave_sq=per_group, preds=preds, weights=wdiag, coefs=coefs, rows=rows,
                split=split, seg=seg)


def paired_summary(pr: dict, sel, kcs, cfg) -> list[dict]:
    """Val: per XY group (F + B waves) squared-error sums, arm vs reference arms; spatial-block bootstrap."""
    C = len(sel.block)
    r = pr["rows"]["val"]
    grp = sel.group_id[r % C]
    bsz = int(cfg["probe"]["bootstrap"]["block_size"])
    blk = (sel.row[r % C] // bsz) * 10_000 + (sel.col[r % C] // bsz)
    ug, inv = np.unique(grp, return_inverse=True)
    blk_g = np.zeros(ug.size, dtype=np.int64)
    blk_g[inv] = blk
    out = []
    arms = sorted({a for (s, a, k) in pr["per_wave_sq"] if s == "val"})
    for k, kc in kcs.items():
        nm = int((~kc.mask).sum())
        for a in arms:
            refs = ["LIN", "CENTER", "CENTER_DUP"]
            if a.startswith("LOCAL_") or a.startswith("RAND_"):
                rad = a[-2:]
                refs += [f"LOCAL_MEAN_{rad}"]
                if a.startswith("LOCAL_"):
                    refs += ["RAND_" + a[len("LOCAL_"):]]
            for ref in refs:
                if ref == a or ("val", ref, k) not in pr["per_wave_sq"]:
                    continue
                d = pr["per_wave_sq"][("val", a, k)] - pr["per_wave_sq"][("val", ref, k)]
                dg = np.bincount(inv, weights=d, minlength=ug.size)
                ng = np.bincount(inv, minlength=ug.size) * nm
                bs = block_bootstrap(dg, ng.astype(float), blk_g, int(cfg["probe"]["bootstrap"]["seed"]),
                                     int(cfg["probe"]["bootstrap"]["draws"]))
                ra = math.sqrt(pr["per_wave_sq"][("val", a, k)].sum() / (len(d) * nm))
                rr = math.sqrt(pr["per_wave_sq"][("val", ref, k)].sum() / (len(d) * nm))
                out.append(dict(K=k, arm=a, reference=ref, n_groups=int(ug.size), n_waves=int(len(d)),
                                rmse_arm_V=ra, rmse_ref_V=rr, rel_improvement=(rr - ra) / rr,
                                mean_sq_diff_V2=bs["stat"], frac_groups_improved=float(np.mean(dg < 0)),
                                bootstrap_n_blocks=bs["n_blocks"], ci95_lo_V2=bs["ci_lo"], ci95_hi_V2=bs["ci_hi"],
                                bootstrap_note=bs["note"]))
    return out
