"""Stage 0.5 orchestration helpers: Stage 0 manifest adapter, per-chunk sparse features, context
weighting, Probe A / Probe B ridge probes and the summaries (instruction.md §2, §4, §5).

Contract: the Stage 0 run directory is the single source of the split (label map, centers, local /
random contexts, masks, train normalization, POD basis). Nothing here regenerates a split; the label
map is recomputed only to VERIFY the stored one. Test is never read (BlockReader refuses it).

Operational vs oracle: `operational_chunk` receives a SparseView and the P predictions (themselves
computed from SparseViews) -- never full-rate waveforms. `oracle_chunk` receives the full-rate waveforms
and is called only when oracle diagnostics are enabled; its outputs feed ORACLE arms flagged
diagnostic_only and the agreement statistics.

Probe A (similarity only changes): F = [z_p, sum_q w_pq z_q], target (X - P)[J] / sigma,
  x_hat = DC(P + sigma Ridge(F)).
Probe B (correction of a frozen P): F_center = [z_p, ehat_p[J] / sigma],
  F_context = [sum_q w_pq z_q, sum_q w_pq ehat_q[J] / sigma], target (X - Xhat^P)[J] / sigma,
  x_hat = DC(Xhat^P + sigma Ridge([F_center, F_context])).
sigma, mu = Stage 0 train-center AffineNorm (common to all arms); w = softmax(beta s) over valid pairs,
invalid -> 0, all invalid -> uniform (probes.context_weights). Ridge = probes.RidgeProbe (lambda 1e-2,
train-only scaling, intercept), fitted per K on TRAIN center waves (F + B).
"""
from __future__ import annotations

import csv
import gzip
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from src.progressive.data import AffineNorm, fb_offset_check, inspect_nhf, read_free_wave_nm, spatial_block_labels
from src.progressive.utils import _clean

from .data import (SPLIT_CODE, Selection, geometry_report, patch_blocks, patch_offsets, read_xy_nm, sha256_array,
                   split_context_checks)
from .probes import (RidgeProbe, block_bootstrap, center_metrics, context_weights, hard_dc, interp_linear_sparse,
                     interp_pchip_sparse, weighted_context)
from .residual_similarity import (DescriptorUnavailable, block_bootstrap_rmse, loo_residual, missing_index,
                                  oracle_interp_residual)
from .similarity import PODBasis, PODSparse, SparseRefFit, cosine, full_reference_fit
from .sparse import SparseView, mask_hash, shared_mask

DESCS = ("RAW", "RES", "POD8", "PRES", "LOORES")
ORACLE = "ORACLE_E"
NQ = 24                      # local (and random) slots per center (radius-2 row-major offsets)


# ---------------------------------------------------------------------------
# Stage 0 contract
# ---------------------------------------------------------------------------
@dataclass
class Contract:
    stage0_dir: Path
    cfg0: dict
    source: str
    path: Path
    info: dict
    segments: list
    labels: np.ndarray
    sel: Selection
    budgets: list
    primary: list
    masks: dict
    norm: AffineNorm
    pod: PODBasis
    f_v: np.ndarray | None
    geometry: dict
    checks: dict
    hashes: dict
    stage0_metrics: list
    subset: dict | None = None
    full_counts: dict = field(default_factory=dict)

    @property
    def nx(self) -> int:
        return int(self.info["nx"])

    @property
    def n(self) -> int:
        return int(self.info["n_samples"])

    @property
    def block_size(self) -> int:
        return int(self.cfg0["split"]["block_size"])


def _norm_json(obj):
    return json.loads(json.dumps(_clean(obj)))


def stage0_nhf_path(stage0_dir: Path, cfg0: dict, source: str, repo: Path) -> Path:
    if source == "synthetic":
        raw = Path(cfg0["run"]["raw_output"])
        raw = raw if raw.is_absolute() else repo / raw
        return raw / stage0_dir.name / "fixture_spatial.nhf"
    return repo / cfg0["data"]["root"] / cfg0["data"]["file"]


def load_contract(stage0_dir: str | Path, repo: Path, subset: dict | None = None) -> Contract:
    """Read and verify the Stage 0 data contract (does not read waveforms). `subset`
    {train_groups, val_groups, seed} draws a seeded subset of the manifest centers (smoke)."""
    d0 = Path(stage0_dir)
    d0 = d0 if d0.is_absolute() else repo / d0
    rc = yaml.safe_load((d0 / "resolved_config.yaml").read_text())
    cfg0, source = rc["config"], rc["source"]
    segments = list(cfg0["data"]["segments"])
    path = stage0_nhf_path(d0, cfg0, source, repo)
    if not path.is_file():
        raise FileNotFoundError(f"Stage 0 data file not found: {path}")
    checks: dict = {}
    info = inspect_nhf(path, cfg0["data"]["signal_id"], segments)
    insp0 = json.loads((d0 / "data" / "inspection.json").read_text())["inspection"]
    same_meta = all(info[k] == insp0[k] for k in ("nx", "ny", "n_samples")) and all(
        _norm_json(info["segments"][s]["calibration"]) == _norm_json(insp0["segments"][s]["calibration"]) for s in segments)
    checks["nhf_metadata_matches_stage0"] = bool(same_meta)
    units = {info["segments"][s]["calibration"]["unit"] for s in segments}
    checks["unit_volt"] = units == {cfg0["data"]["expected_unit"]}
    nx, ny = int(info["nx"]), int(info["ny"])
    xy = read_xy_nm(path, info, segments)
    fb = fb_offset_check(path, info) if len(segments) > 1 else None
    geom = geometry_report(xy, cfg0["geometry"], fb)
    checks["geometry_ok"], checks["fb_pairing_ok"] = bool(geom["geometry_ok"]), bool(geom["fb_pairing_ok"])

    sp = cfg0["split"]
    R = int(sp["max_radius"])
    labels = spatial_block_labels(ny, nx, int(sp["block_size"]), sp["fractions"], int(sp["buffer"]), int(cfg0["seed"]))[0]
    stored = np.load(d0 / "data" / "label_map.npz")["labels"]
    sc0 = json.loads((d0 / "data" / "split_checks.json").read_text())
    checks["label_map_matches"] = bool(np.array_equal(labels, stored) and sha256_array(labels) == sc0["label_map_sha256"])

    with open(d0 / "data" / "center_manifest.csv", newline="") as fp:
        cm = list(csv.DictReader(fp))
    C = len(cm)
    split = np.array([r["split"] for r in cm])
    row = np.array([int(r["row"]) for r in cm], np.int64)
    col = np.array([int(r["col"]) for r in cm], np.int64)
    block = np.array([int(r["block"]) for r in cm], np.int64)
    offs = patch_offsets(R, R)
    local = np.full((C, len(offs)), -1, np.int64)
    rand = np.full((C, len(offs)), -1, np.int64)
    dydx_ok = True
    with gzip.open(d0 / "data" / "context_manifest.csv.gz", "rt", newline="") as fp:
        for r in csv.DictReader(fp):
            i, j, qb = int(r["center_index"]), int(r["slot"]), int(r["q_block"])
            (local if r["kind"] == "local" else rand)[i, j] = qb
            if r["kind"] == "local":
                dydx_ok &= (int(r["dy"]), int(r["dx"])) == tuple(offs[j])
    sel = Selection(split=split.astype(str), row=row, col=col, block=block, local_blocks=local, random_blocks=rand,
                    offsets=offs, report=sc0)
    canon = all(np.array_equal(np.lexsort((col[split == s], row[split == s])), np.arange((split == s).sum()))
                for s in ("train", "val"))
    order_ok = (bool(np.all([int(r["center_index"]) for r in cm] == np.arange(C))) and canon
                and np.all(split[:int((split == "train").sum())] == "train"))
    ctx_hash = sha256_array(np.concatenate([block[:, None], local, rand], 1))
    checks["centers_hash_matches"] = sha256_array(block) == sc0["centers_sha256"]
    checks["contexts_hash_matches"] = ctx_hash == sc0["contexts_sha256"]
    checks["manifest_order_canonical"] = bool(order_ok)
    checks["coordinates_consistent"] = bool(np.array_equal(row * nx + col, block) and (local >= 0).all() and (rand >= 0).all()
                                            and np.array_equal(patch_blocks(row, col, offs, nx, ny), local) and dydx_ok)
    scc = split_context_checks(sel, labels, nx, R)
    checks["patch_split_purity"] = bool(all(scc["label_purity"].values()))
    checks["split_context_disjoint"] = bool(scc["split_context_disjoint"])
    checks["random_controls_ok"] = bool(scc["random_unique"] and scc["random_not_local"]
                                        and scc["random_min_chebyshev"] >= int(cfg0["sampling"]["random_min_chebyshev"]))

    mk = cfg0["masks"]
    budgets = [int(k) for k in mk["budgets"]]
    primary = [int(k) for k in mk["primary_budgets"]]
    with open(d0 / "data" / "masks.csv", newline="") as fp:
        mrows = {int(r["K"]): r for r in csv.DictReader(fp)}
    masks, mask_ok, prev = {}, True, None
    for k in budgets:
        m = shared_mask(info["n_samples"], k, mk["pattern"], bool(mk["include_endpoints"]))
        idx = np.flatnonzero(m)
        mask_ok &= (" ".join(map(str, idx.tolist())) == mrows[k]["indices"] and mask_hash(idx) == mrows[k]["sha256"]
                    and m[0] and m[-1] and (prev is None or bool(np.all(prev <= m))))
        masks[k], prev = m, m
    checks["masks_match_stage0"] = bool(mask_ok)

    nj = json.loads((d0 / "data" / "normalization.json").read_text())
    art = np.load(d0 / "data" / "train_artifacts.npz")
    norm = AffineNorm(mean=float(nj["mean"]), std=float(nj["std"]), n_values=int(nj["n_values"]), source="train")
    checks["normalization_artifact_consistent"] = bool(np.array_equal(art["norm"], np.array([norm.mean, norm.std])))
    pinfo = json.loads((d0 / "data" / "pod_basis_info.json").read_text())
    pod = PODBasis(mean=art["pod_mean"], basis=art["pod_basis"], singular_values=np.asarray(pinfo["singular_values"]),
                   explained=np.asarray(pinfo["explained_energy"]), n_train=int(pinfo["n_train"]),
                   info={k: v for k, v in pinfo.items() if k != "by_K"})
    import hashlib
    checks["pod_artifact_consistent"] = bool(
        hashlib.sha256(np.ascontiguousarray(pod.basis).tobytes()).hexdigest() == pinfo["basis_sha256"]
        and hashlib.sha256(pod.mean.tobytes()).hexdigest() == pinfo["mean_sha256"])
    f_nm = read_free_wave_nm(path, info)
    f_v = None if f_nm is None else f_nm / info["deflection_sensitivity_nm_per_V"]
    with open(d0 / "probes" / "metrics.csv", newline="") as fp:
        s0m = [r for r in csv.DictReader(fp) if r["split"] == "val" and r["stratum"] == "all"]
    full_counts = dict(train=int((split == "train").sum()), val=int((split == "val").sum()))
    hashes = dict(label_map_sha256=sc0["label_map_sha256"], centers_sha256=sc0["centers_sha256"],
                  contexts_sha256=sc0["contexts_sha256"], masks={k: mrows[k]["sha256"] for k in budgets},
                  stage0_preprocessing_sha256=nj.get("preprocessing_sha256"), pod_basis_sha256=pinfo["basis_sha256"])
    sub = None
    if subset:
        rng = np.random.default_rng(int(subset["seed"]))
        keep = []
        for s, key in (("train", "train_groups"), ("val", "val_groups")):
            idx = np.flatnonzero(split == s)
            nk = min(int(subset[key]), idx.size)
            keep.append(np.sort(rng.choice(idx, nk, replace=False)))
        keep = np.concatenate(keep)
        sel = Selection(split=split[keep].astype(str), row=row[keep], col=col[keep], block=block[keep],
                        local_blocks=local[keep], random_blocks=rand[keep], offsets=offs, report=sc0)
        sub = dict(seed=int(subset["seed"]), stage0_center_index=keep.tolist(), train=int((sel.split == "train").sum()),
                   val=int((sel.split == "val").sum()), centers_sha256=sha256_array(sel.block),
                   note="smoke subset of the Stage 0 pilot manifest (seeded, canonical order kept)")
    checks["stage0_contract_ok"] = all(bool(v) for v in checks.values())
    return Contract(stage0_dir=d0, cfg0=cfg0, source=source, path=path, info=info, segments=segments, labels=labels,
                    sel=sel, budgets=budgets, primary=primary, masks=masks, norm=norm, pod=pod, f_v=f_v, geometry=geom,
                    checks=checks, hashes=hashes, stage0_metrics=s0m, subset=sub, full_counts=full_counts)


# ---------------------------------------------------------------------------
# per-K context (operational descriptor objects)
# ---------------------------------------------------------------------------
@dataclass
class KCtx:
    k: int
    mask: np.ndarray
    idx: np.ndarray
    J: np.ndarray
    rfit: SparseRefFit | None
    pod8: PODSparse


def build_kctx(ct: Contract, k: int) -> KCtx:
    sim = ct.cfg0["similarity"]
    m = ct.masks[k]
    idx = np.flatnonzero(m).astype(np.int64)
    rf = None
    if ct.f_v is not None:
        r = sim["res"]
        rf = SparseRefFit(ct.f_v, idx, int(r["max_shift"]), int(r["min_points"]), float(sim["norm_threshold"]),
                          float(r["tie_rtol"]), float(r["tie_atol"]))
    pod8 = PODSparse(ct.pod, idx, 8, float(sim["pod"]["ridge_rel"]), float(sim["pod"]["max_condition"]))
    return KCtx(k, m, idx, missing_index(m), rf, pod8)


def _cos_center(v: np.ndarray, thr: float, valid=None):
    """v [c, 49, D] -> cosine of slot 0 vs slots 1..48 ([c, 48]) + reasons; norms [c, 49]."""
    s, r = cosine(v[:, :1], v[:, 1:], thr, None if valid is None else valid[:, :1], None if valid is None else valid[:, 1:])
    return s, r, np.sqrt(np.einsum("...d,...d->...", v, v))


def operational_chunk(view: SparseView, ehat_j: np.ndarray, kc: KCtx, norm: AffineNorm, thr: float) -> dict:
    """Inference-path quantities for one chunk. view [c, 49, K] (center, 24 local, 24 random);
    ehat_j [c, 49, N-K] = P-predicted interpolation residual at J (from SparseView inputs only)."""
    vals = view.values
    c = vals.shape[0]
    s, rs, nrm = {}, {}, {}
    s["RAW"], rs["RAW"], nrm["RAW"] = _cos_center(vals, thr)
    if kc.rfit is not None and kc.rfit.available:
        rf = kc.rfit.fit(view)
        s["RES"], rs["RES"], nrm["RES"] = _cos_center(rf["residual"], thr, rf["valid"])
    else:
        s["RES"], rs["RES"], nrm["RES"] = np.full((c, 48), np.nan), np.full((c, 48), 4, np.int8), np.full((c, 49), np.nan)
    a8 = kc.pod8.coeffs(view)
    s["POD8"], rs["POD8"], nrm["POD8"] = _cos_center(a8, thr)
    s["PRES"], rs["PRES"], nrm["PRES"] = _cos_center(ehat_j, thr)
    try:
        loo = loo_residual(view)
        s["LOORES"], rs["LOORES"], nrm["LOORES"] = _cos_center(loo, thr)
    except DescriptorUnavailable:
        s["LOORES"], rs["LOORES"], nrm["LOORES"] = (np.full((c, 48), np.nan), np.full((c, 48), 4, np.int8),
                                                    np.full((c, 49), np.nan))
    z = (vals - norm.mean) / norm.std
    cview = SparseView(vals[:, :1], view.idx, view.n)
    P = interp_linear_sparse(cview)[:, 0]
    xhat = P.copy()
    xhat[:, kc.J] += ehat_j[:, 0]
    return dict(s=s, reason=rs, norms=nrm, z=z, P=P, pchip=interp_pchip_sparse(cview)[:, 0], Y=vals[:, 0],
                eh=ehat_j[:, 0], ehat_j=ehat_j, xhat=xhat)


def oracle_chunk(x: np.ndarray, view: SparseView, thr: float) -> dict:
    """ORACLE (diagnostic only): e_J [c, 49, N-K] from full-rate x and its cosines."""
    e = oracle_interp_residual(x, view)
    s, r, nrm = _cos_center(e, thr)
    return dict(e_j=e, s=s, reason=r, norms=nrm)


# ---------------------------------------------------------------------------
# context weighting
# ---------------------------------------------------------------------------
def r_slots(offsets: np.ndarray, radius: int) -> np.ndarray:
    cheb = np.maximum(np.abs(offsets[:, 0]), np.abs(offsets[:, 1]))
    return np.flatnonzero(cheb <= radius)


def context_specs(radii, descs, oracle: bool, betas=()) -> list[dict]:
    """Weighting variants shared by Probe A and B. MEAN = uniform over the geometric neighbours."""
    out = []
    for r in radii:
        for ctx in ("local", "random"):
            out.append(dict(name=f"{ctx}_MEAN_R{r}", context=ctx, radius=r, desc="MEAN", beta=None))
            for d in descs:
                out.append(dict(name=f"{ctx}_{d}_R{r}", context=ctx, radius=r, desc=d, beta="default"))
                for b in betas:
                    out.append(dict(name=f"{ctx}_{d}_R{r}_b{b:g}", context=ctx, radius=r, desc=d, beta=float(b),
                                    sweep=True))
        if oracle:
            out.append(dict(name=f"local_{ORACLE}_R{r}", context="local", radius=r, desc=ORACLE, beta="default", oracle=True))
    return out


def weight_context(spec: dict, s: dict, z: np.ndarray, ehat_j: np.ndarray, offsets: np.ndarray, beta_default: float):
    """Returns zc [c, K], ec [c, N-K] (V) and weight diagnostics. s[desc] [c, 48] (local slots 0..23,
    random 24..47); z [c, 49, K]; ehat_j [c, 49, N-K]."""
    sl = r_slots(offsets, spec["radius"])
    off = 1 if spec["context"] == "local" else 1 + NQ
    zq, eq = z[:, off + sl], ehat_j[:, off + sl]
    c, q = zq.shape[:2]
    if spec["desc"] == "MEAN":
        w = np.full((c, q), 1.0 / q)
        wd = dict(fallback=np.zeros(c, bool), n_valid=np.full(c, q), entropy=np.full(c, math.log(q)),
                  n_eff=np.full(c, float(q)))
    else:
        beta = beta_default if spec["beta"] == "default" else spec["beta"]
        wd = context_weights(s[spec["desc"]][:, (off - 1) + sl], beta)
        w = wd["w"]
    wd = dict(wd, max_w=w.max(1), l1_uniform=np.abs(w - 1.0 / q).sum(1), w_sum=w.sum(1), finite=np.isfinite(w).all(1))
    wd.pop("w", None)
    return weighted_context(zq, w), np.einsum("bq,bqd->bd", w, eq), wd


# ---------------------------------------------------------------------------
# probe arms
# ---------------------------------------------------------------------------
def probe_arms(radii, descs_a, descs_b, oracle: bool, betas=()) -> list[dict]:
    A = [dict(arm="LIN", probe="A", kind="baseline", base="P", context="none", radius=0, desc="none"),
         dict(arm="PCHIP", probe="A", kind="baseline", base="PCHIP", context="none", radius=0, desc="none"),
         dict(arm="P_DIRECT", probe="A", kind="baseline", base="XHAT", context="none", radius=0, desc="P"),
         dict(arm="CENTER", probe="A", kind="ridge", feat="center", context="none", radius=0, desc="none"),
         dict(arm="CENTER_DUP", probe="A", kind="ridge", feat="dup", context="dup", radius=0, desc="none")]
    B = [dict(arm="P_DIRECT", probe="B", kind="baseline", base="XHAT", context="none", radius=0, desc="P"),
         dict(arm="P_CORR_CENTER", probe="B", kind="ridge", feat="center", context="none", radius=0, desc="none"),
         dict(arm="P_CORR_CENTER_DUP", probe="B", kind="ridge", feat="dup", context="dup", radius=0, desc="none")]
    for r in radii:
        for ctx, pre in (("local", "LOCAL"), ("random", "RAND")):
            A.append(dict(arm=f"{pre}_MEAN_R{r}", probe="A", kind="ridge", feat="ctx", spec=f"{ctx}_MEAN_R{r}",
                          context=ctx, radius=r, desc="MEAN"))
            B.append(dict(arm=f"P_CORR_{pre}_MEAN_R{r}", probe="B", kind="ridge", feat="ctx", spec=f"{ctx}_MEAN_R{r}",
                          context=ctx, radius=r, desc="MEAN"))
            for d in descs_a:
                A.append(dict(arm=f"{pre}_{d}_R{r}", probe="A", kind="ridge", feat="ctx", spec=f"{ctx}_{d}_R{r}",
                              context=ctx, radius=r, desc=d))
                for b in betas:
                    A.append(dict(arm=f"{pre}_{d}_R{r}_b{b:g}", probe="A", kind="ridge", feat="ctx",
                                  spec=f"{ctx}_{d}_R{r}_b{b:g}", context=ctx, radius=r, desc=d, sweep=True))
            for d in descs_b:
                B.append(dict(arm=f"P_CORR_{pre}_{d}_R{r}", probe="B", kind="ridge", feat="ctx", spec=f"{ctx}_{d}_R{r}",
                              context=ctx, radius=r, desc=d))
        if oracle:
            A.append(dict(arm=f"ORACLE_LOCAL_E_R{r}", probe="A", kind="ridge", feat="ctx", spec=f"local_{ORACLE}_R{r}",
                          context="local", radius=r, desc=ORACLE, oracle=True))
            B.append(dict(arm=f"P_CORR_ORACLE_E_R{r}", probe="B", kind="ridge", feat="ctx", spec=f"local_{ORACLE}_R{r}",
                          context="local", radius=r, desc=ORACLE, oracle=True))
    for a in A + B:
        a.setdefault("oracle", False)
        a.setdefault("sweep", False)
        a["diagnostic_only"] = bool(a["oracle"] or a["sweep"])
    return A + B


def arm_features(arm: dict, src: dict, rows: np.ndarray, sigma: float) -> np.ndarray:
    """Feature matrix of a ridge arm for the given rows (see module docstring)."""
    z = src["z"][rows]
    if arm["probe"] == "A":
        fc = z
        if arm["feat"] == "center":
            return fc
        if arm["feat"] == "dup":
            return np.concatenate([fc, fc], 1)
        zc, _ = src["ctx"][arm["spec"]]
        return np.concatenate([fc, zc[rows]], 1)
    fc = np.concatenate([z, src["eh"][rows] / sigma], 1)
    if arm["feat"] == "center":
        return fc
    if arm["feat"] == "dup":
        return np.concatenate([fc, fc], 1)
    zc, ec = src["ctx"][arm["spec"]]
    return np.concatenate([fc, zc[rows], ec[rows] / sigma], 1)


def arm_base(arm: dict, src: dict, rows: np.ndarray) -> np.ndarray:
    key = dict(P="P", PCHIP="pchip", XHAT="xhat")[arm.get("base") or ("P" if arm["probe"] == "A" else "XHAT")]
    return src[key][rows]


def arm_predict(arm: dict, src: dict, rows: np.ndarray, sigma: float, J: np.ndarray, idx: np.ndarray, n: int,
                probe: RidgeProbe | None) -> np.ndarray:
    """x_hat (V, [n_rows, N]) after hard DC."""
    base = arm_base(arm, src, rows).copy()
    if arm["kind"] == "ridge":
        base[:, J] += sigma * probe.predict(arm_features(arm, src, rows, sigma))
    view = SparseView(src["Y"][rows][:, None, :], idx, n)
    return hard_dc(base, view)


def require_oof(train_source: str) -> None:
    """Probe B (and every trainable arm using P) must be fitted on OUT-OF-FOLD train predictions."""
    if train_source != "oof":
        raise RuntimeError(f"Probe B primary fit refused: train P predictions are '{train_source}', not out-of-fold")


def fit_arm(arm: dict, src: dict, x_true: np.ndarray, rows_train: np.ndarray, sigma: float, J: np.ndarray, lam: float,
            floor: float, train_source: str) -> RidgeProbe | None:
    if arm["kind"] != "ridge":
        return None
    if arm["probe"] == "B" or arm["desc"] == "PRES":
        require_oof(train_source)
    base = arm_base(arm, src, rows_train)
    target = (x_true[rows_train][:, J] - base[:, J]) / sigma
    return RidgeProbe(lam, floor).fit(arm_features(arm, src, rows_train, sigma), target)


# ---------------------------------------------------------------------------
# summaries
# ---------------------------------------------------------------------------
def group_blocks(sel: Selection, rows: np.ndarray, block_size: int):
    """XY-group ids (F + B merged) and their spatial bootstrap block of the given center rows (rows index
    the segment-major arrays [S * C])."""
    C = len(sel.block)
    ci = rows % C
    ug, inv = np.unique(ci, return_inverse=True)
    blk = (sel.row[ug] // block_size) * 100_000 + (sel.col[ug] // block_size)
    return ug, inv, blk


def paired_rows(per_wave: dict, comparisons: list, sel: Selection, rows_val: np.ndarray, budgets, primary, n: int,
                block_size: int, seed: int, draws: int, masks: dict) -> list[dict]:
    """per_wave[(probe, arm, K)] = squared missing error per val center wave [len(rows_val)] (V^2)."""
    ug, inv, blk = group_blocks(sel, rows_val, block_size)
    out = []
    for probe, arm, ref, why in comparisons:
        for kk in list(budgets) + ["primary"]:
            ks = primary if kk == "primary" else [kk]
            if not all((probe, arm, k) in per_wave and (probe, ref, k) in per_wave for k in ks):
                continue
            nm = {k: int((~masks[k]).sum()) for k in ks}
            sa = np.stack([np.bincount(inv, weights=per_wave[(probe, arm, k)], minlength=ug.size) for k in ks])
            sr = np.stack([np.bincount(inv, weights=per_wave[(probe, ref, k)], minlength=ug.size) for k in ks])
            ne = np.stack([np.bincount(inv, minlength=ug.size) * nm[k] for k in ks]).astype(float)
            ra = float(np.mean(np.sqrt(sa.sum(1) / ne.sum(1))))
            rr = float(np.mean(np.sqrt(sr.sum(1) / ne.sum(1))))
            bt = block_bootstrap_rmse(sa, sr, ne, blk, seed, draws)
            row = dict(K=kk, probe=probe, arm=arm, reference=ref, comparison=why, n_groups=int(ug.size),
                       n_blocks=bt["n_blocks"], rmse_arm_V=ra, rmse_ref_V=rr, delta_rmse_V=ra - rr,
                       delta_rmse_mV=(ra - rr) * 1e3, rel_gain=(rr - ra) / rr if rr > 0 else None,
                       frac_groups_improved=float(np.mean(sa.sum(0) < sr.sum(0))),
                       rmse_diff_ci95_lo_V=bt["ci_lo"], rmse_diff_ci95_hi_V=bt["ci_hi"], rmse_ci_method=bt["note"])
            if kk != "primary":
                ms = block_bootstrap(sa[0] - sr[0], ne[0], blk, seed, draws)
                row.update(mean_sq_diff_V2=ms["stat"], msd_ci95_lo_V2=ms["ci_lo"], msd_ci95_hi_V2=ms["ci_hi"])
            out.append(row)
    return out


def comparisons(arms: list[dict]) -> list[tuple]:
    names = {(a["probe"], a["arm"]) for a in arms}
    out = []

    def add(p, a, r, why):
        if (p, a) in names and (p, r) in names and a != r:
            out.append((p, a, r, why))

    for a in arms:
        p, nm = a["probe"], a["arm"]
        if p == "A":
            if a["context"] in ("local", "random") and a["desc"] not in ("MEAN",):
                pre = "LOCAL" if a["context"] == "local" else "RAND"
                add(p, nm, f"{pre}_MEAN_R{a['radius']}", "descriptor vs uniform (same radius / context)")
            if a["context"] == "local" and not a["oracle"]:
                add(p, nm, "RAND" + nm[len("LOCAL"):], "local vs matched random")
                add(p, nm, "CENTER", "local vs center-only")
                add(p, nm, "CENTER_DUP", "local vs duplicated center (feature-dim control)")
            if nm == "P_DIRECT":
                add(p, nm, "LIN", "P vs linear interpolation")
                add(p, nm, "CENTER", "P vs center ridge")
        else:
            if a["kind"] == "ridge":
                add(p, nm, "P_DIRECT", "correction vs frozen P")
                if a["feat"] == "ctx":
                    add(p, nm, "P_CORR_CENTER", "spatial correction vs center correction")
                    add(p, nm, "P_CORR_CENTER_DUP", "spatial correction vs duplicated center (feature-dim control)")
                    pre = "P_CORR_LOCAL" if a["context"] == "local" else "P_CORR_RAND"
                    if a["desc"] != "MEAN":
                        add(p, nm, f"{pre}_MEAN_R{a['radius']}", "descriptor vs uniform (same radius / context)")
                    if a["context"] == "local" and not a["oracle"]:
                        add(p, nm, "P_CORR_RAND" + nm[len("P_CORR_LOCAL"):], "local vs matched random")
    return out


def primary_ranking(metrics: list[dict], arms: list[dict], primary, budgets) -> list[dict]:
    """Operational arms only (oracle / beta-sweep diagnostics excluded), ranked separately per probe."""
    val = {(m["probe"], m["arm"], m["K"]): m["missing_rmse"] for m in metrics
           if m["split"] == "val" and m["stratum"] == "all" and m.get("n_waves", 0) > 0}
    out = []
    for probe in ("A", "B"):
        rows = []
        for a in arms:
            if a["probe"] != probe or a["diagnostic_only"]:
                continue
            ks = [val.get((probe, a["arm"], k)) for k in primary]
            prim = float(np.mean(ks)) if all(v is not None for v in ks) else None
            r = dict(probe=probe, arm=a["arm"], kind=a["kind"], context=a["context"], radius=a["radius"], descriptor=a["desc"],
                     primary_rmse_V=prim, primary_rmse_mV=None if prim is None else prim * 1e3,
                     **{f"K{k}_rmse_V": val.get((probe, a["arm"], k)) for k in budgets})
            rows.append(r)
        ref = {r["arm"]: r["primary_rmse_V"] for r in rows}
        refs = (["LIN", "CENTER", "CENTER_DUP", "LOCAL_MEAN_R1", "P_DIRECT"] if probe == "A"
                else ["P_DIRECT", "P_CORR_CENTER", "P_CORR_CENTER_DUP", "P_CORR_LOCAL_MEAN_R1"])
        for r in rows:
            for rf in refs:
                if ref.get(rf) and r["primary_rmse_V"] is not None:
                    r[f"rel_gain_vs_{rf}"] = (ref[rf] - r["primary_rmse_V"]) / ref[rf]
            m = None
            if r["arm"].startswith("LOCAL_"):
                m = "RAND_" + r["arm"][len("LOCAL_"):]
            elif r["arm"].startswith("P_CORR_LOCAL_"):
                m = "P_CORR_RAND_" + r["arm"][len("P_CORR_LOCAL_"):]
            if m and ref.get(m) and r["primary_rmse_V"] is not None:
                r["matched_random"] = m
                r["rel_gain_vs_matched_random"] = (ref[m] - r["primary_rmse_V"]) / ref[m]
        rows.sort(key=lambda x: (x["primary_rmse_V"] is None, x["primary_rmse_V"] or 0.0))
        for i, r in enumerate(rows):
            r["rank_within_probe"] = i + 1
        out += rows
    return out


def oracle_full_fit_strata(reader, sel, segments, f_v, max_shift: int, chunk: int = 256) -> dict:
    """ORACLE stratification (diagnostic only): full-fit shift group of the center and boundary proxy (a
    valid R1 neighbour with a different group). Same definitions as Stage 0 (`center_strata`)."""
    from src.progressive.features import shift_group
    C = len(sel.block)
    r1 = r_slots(sel.offsets, 1)
    blocks = np.concatenate([sel.block[:, None], sel.local_blocks[:, r1]], 1)        # [C, 9]
    grp = np.full(len(segments) * C, -1)
    bnd = np.zeros(len(segments) * C, bool)
    for si, s in enumerate(segments):
        for c0 in range(0, C, chunk):
            b = blocks[c0:c0 + chunk]
            x = reader.get(s, b).astype(np.float64)
            ff = full_reference_fit(x.reshape(-1, x.shape[-1]), f_v, max_shift)
            g = shift_group(ff["shift"]).reshape(b.shape)
            ok = np.isfinite(ff["a"]).reshape(b.shape)
            grp[si * C + c0: si * C + c0 + len(b)] = g[:, 0]
            bnd[si * C + c0: si * C + c0 + len(b)] = np.any(ok[:, 1:] & (g[:, 1:] != g[:, :1]), axis=1)
    return dict(group=grp, boundary=bnd, available=True)


def timed(fn, *a, **k):
    t0 = time.perf_counter()
    out = fn(*a, **k)
    return out, time.perf_counter() - t0
