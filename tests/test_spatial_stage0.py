"""Spatial / SCSE Stage 0 tests (instruction.md §8, items 1-9). Synthetic arrays and a generated
fixture NHF only -- no real-data numbers. Real NHF smoke: scripts/run_spatial_stage0.sh --smoke.

Run:  python tests/test_spatial_stage0.py     (built-in runner; pytest not required)
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import h5py
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.progressive.data import Calibration, fb_offset_check, inspect_nhf, read_free_wave_nm, spatial_block_labels  # noqa: E402
from src.progressive.features import ReferenceFitBatch  # noqa: E402
from src.progressive.forward import build_forward  # noqa: E402
from src.progressive.utils import load_config  # noqa: E402
from src.spatial.data import (SPLIT_CODE, BlockReader, TestReadError, assign_random_controls, build_selection,  # noqa: E402
                              eligible_center_mask, geometry_report, patch_blocks, patch_offsets, read_xy_nm,
                              select_centers, sha256_array, split_context_checks)
from src.spatial.probes import (RidgeProbe, center_metrics, context_weights, hard_dc, interp_linear_sparse,  # noqa: E402
                                weighted_context)
from src.spatial.similarity import (PODBasis, PODSparse, SparseRefFit, cosine, full_reference_fit, phase,  # noqa: E402
                                    unit_phasor)
from src.spatial.sparse import SparseView, require_sparse, shared_mask  # noqa: E402
from src.spatial.stage0 import (_context_feature, build_k_contexts, oracle_full, run_chunks, run_probes,  # noqa: E402
                                sparse_features, train_preprocessing, center_strata)
from src.spatial.synthetic import fixture_template, write_spatial_fixture  # noqa: E402

CFG = load_config(REPO / "configs" / "spatial.yaml")
GEOM = CFG["geometry"]
TMP = Path(tempfile.mkdtemp(prefix="spatial_test_"))


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return e
    raise AssertionError(f"{getattr(fn, '__name__', fn)} did not raise {exc.__name__}")


def _fixture(name="fx.nhf", nx=48, ny=48, n=160, seed=0, sentinel=()):
    p = TMP / name
    if not p.exists():
        write_spatial_fixture(p, nx, ny, n, seed, sentinel)
    return p


def _labels(nx=48, ny=48, block=8, buffer=1, seed=42):
    return spatial_block_labels(ny, nx, block, [0.7, 0.15, 0.15], buffer, seed)[0]


def _select(path, labels, targets=dict(train=12, val=6), seed=42, rseed=4201, min_cheb=8):
    info = inspect_nhf(path)
    nx, ny = info["nx"], info["ny"]
    reader = BlockReader(path, info, ["scan_forward", "scan_backward"], labels)
    cen, srep = select_centers(labels, nx, ny, targets, reader, seed, 2)
    rnd, rrep = assign_random_controls(cen, labels, nx, ny, reader, rseed, 24, min_cheb, 256)
    sel = build_selection(labels, nx, ny, cen, rnd, 2, dict(selection=srep, random=rrep))
    return info, reader, sel, srep, rrep


# ---------------------------------------------------------------------------- 1. grid
def test_grid_indexing_and_geometry():
    o2, o1 = patch_offsets(2), patch_offsets(1)
    assert o2.shape == (24, 2) and o1.shape == (8, 2)
    assert len({tuple(x) for x in o2}) == 24 and (0, 0) not in {tuple(x) for x in o2}
    assert [tuple(x) for x in o2] == sorted(tuple(x) for x in o2)                      # row-major
    sub = [tuple(x) for x in o2 if max(abs(x[0]), abs(x[1])) <= 1]
    assert sub == [tuple(x) for x in o1]                                                # exact ordered subset
    nx, ny = 10, 7
    b = patch_blocks(np.array([3]), np.array([4]), o2, nx, ny)
    assert np.array_equal(b[0] // nx - 3, o2[:, 0]) and np.array_equal(b[0] % nx - 4, o2[:, 1])
    raises(ValueError, patch_blocks, np.array([3]), np.array([nx - 1]), o1, nx, ny)     # no horizontal wrap
    raises(ValueError, patch_blocks, np.array([0]), np.array([4]), o1, nx, ny)
    lab = np.zeros((12, 12), np.int8)
    lab[5, 5] = -1
    lab[:, 9:] = 1
    e = eligible_center_mask(lab, 2)
    assert not e[:2].any() and not e[:, :2].any() and not e[-2:].any() and not e[:, -2:].any()   # border
    assert not e[3:8, 3:8].any()                                                        # -1 within radius 2
    assert not e[2, 8] and not e[4, 9]                                                  # mixed labels within patch
    assert e[2, 2] and e[9, 3] and not e[9, 8]
    # geometry on the fixture: ok; a broken axis / wrap fails fast
    p = _fixture()
    info = inspect_nhf(p)
    xy = read_xy_nm(p, info, ["scan_forward", "scan_backward"])
    g = geometry_report(xy, GEOM, fb_offset_check(p, info))
    assert g["geometry_ok"] and g["fb_pairing_ok"]
    sf = g["segments"]["scan_forward"]
    assert sf["horizontal_col"]["physical_axis"] == "x" and sf["vertical_row"]["physical_axis"] == "y"
    x, y = xy["scan_forward"]
    bad = {"scan_forward": (y.copy(), y.copy())}                                         # cols and rows on the same axis
    assert not geometry_report(bad, GEOM, None)["geometry_ok"]
    noisy = {"scan_forward": (x + np.random.default_rng(0).normal(0, 30, x.shape), y.copy())}
    assert not geometry_report(noisy, GEOM, None)["geometry_ok"]
    wrap = x.copy()
    wrap[1:, 0] = x[:-1, -1] + (x[0, 1] - x[0, 0])                                     # row-wrap adjacency
    assert not geometry_report({"scan_forward": (wrap, y.copy())}, GEOM, None)["geometry_ok"]
    fb_bad = dict(available=True, p99_pitch=3.0)
    assert not geometry_report(xy, GEOM, fb_bad)["fb_pairing_ok"]


# ---------------------------------------------------------------------------- 2. split
def test_split_contexts_disjoint_and_reproducible():
    p = _fixture()
    lab = _labels()
    info, reader, sel, srep, rrep = _select(p, lab)
    nx = info["nx"]
    sc = split_context_checks(sel, lab, nx, 2)
    assert sc["split_context_disjoint"] and all(v == 0 for v in sc["intersections"].values())
    assert sc["local_unique"] and sc["random_unique"] and sc["random_not_local"] and sc["random_min_chebyshev"] >= 8
    flat = lab.ravel()
    for s in ("train", "val"):
        i = sel.idx(s)
        assert len(i) == {"train": 12, "val": 6}[s]
        assert np.all(flat[sel.block[i]] == SPLIT_CODE[s]) and np.all(flat[sel.local_blocks[i]] == SPLIT_CODE[s])
        assert np.all(flat[sel.random_blocks[i]] == SPLIT_CODE[s])
        order = np.lexsort((sel.col[i], sel.row[i]))
        assert np.array_equal(order, np.arange(len(i)))                                 # canonical sort
    # F and B share XY lists by construction: one block list, read for both segments
    assert reader.valid_xy(sel.local_blocks).all() and reader.valid_xy(sel.random_blocks).all()
    _, _, sel2, _, _ = _select(p, lab)
    assert np.array_equal(sel.block, sel2.block) and np.array_equal(sel.random_blocks, sel2.random_blocks)
    assert sha256_array(lab) == sha256_array(_labels())
    _, _, sel3, _, _ = _select(p, lab, rseed=99)
    assert np.array_equal(sel.block, sel3.block) and not np.array_equal(sel.random_blocks, sel3.random_blocks)
    # corner case: tiny map where erosion removes most of a split
    tiny = np.zeros((9, 9), np.int8)
    tiny[:, 5:] = 1
    e = eligible_center_mask(tiny, 2)
    assert e.sum() == 5 and e[2:7, 2].all() and not e[:, 5:].any()   # label-1 strip (4 cols) has no centre


# ---------------------------------------------------------------------------- 3. reader
def test_reader_calibrated_guarded_dedup_and_qc():
    sent = [48 * 20 + 20, 48 * 30 + 30, 48 * 10 + 33]
    p = _fixture("fx_sent.nhf", sentinel=sent)
    info = inspect_nhf(p)
    lab = _labels()
    lab_open = np.zeros_like(lab)                                                       # all train (for direct reads)
    r = BlockReader(p, info, ["scan_forward", "scan_backward"], lab_open, slab_blocks=3)
    req = np.array([100, 5, 6, 7, 100, 5, sent[0], 47, 48])
    r.ensure(req)
    n = info["n_samples"]
    with h5py.File(p, "r") as f:
        for sid in ("scan_forward", "scan_backward"):
            ds = f[info["segments"][sid]["dataset"]]
            cal = Calibration.from_dataset(ds)
            for b in np.unique(req):
                raw = ds[b * n:(b + 1) * n]
                got = r.get(sid, [b])[0]
                if cal.valid(raw).all():
                    assert np.array_equal(got, (raw.astype(np.float64) * cal.slope + cal.offset).astype(np.float32))
                else:
                    assert np.isnan(got).all()                                          # never clipped
    assert not r.valid_xy([sent[0]])[0] and r.valid_xy([100])[0]
    assert r.stats["blocks_read"] == np.unique(req).size and r.n_rows == np.unique(req).size
    r.ensure([5, 6])
    assert r.stats["blocks_read"] == np.unique(req).size                                # cache, no re-read
    raises(KeyError, r.get, "scan_forward", [999])
    r.close()
    r2 = BlockReader(p, info, ["scan_forward", "scan_backward"], lab_open, oor_policy="error")
    raises(ValueError, r2.ensure, [sent[0]])
    r2.close()
    # guard: a test-labelled block is refused before any I/O
    g = BlockReader(p, info, ["scan_forward", "scan_backward"], lab)
    test_b = int(np.flatnonzero(lab.ravel() == 2)[0])
    raises(TestReadError, g.ensure, [test_b])
    buf_b = int(np.flatnonzero(lab.ravel() == -1)[0])
    raises(TestReadError, g.ensure, [buf_b])
    assert g.stats["refused_requests"] == 2 and g.n_rows == 0
    # QC: selected patches never contain an invalid sample (F/B position group dropped together)
    _, reader, sel, srep, _ = _select(p, lab)
    allb = np.concatenate([sel.block[:, None], sel.local_blocks, sel.random_blocks], 1)
    assert reader.valid_xy(allb).all() and not np.isin(allb, sent).any()
    assert np.all(np.isin(lab.ravel()[np.flatnonzero(reader.lut >= 0)], [0, 1]))


# ---------------------------------------------------------------------------- 4. masks
def test_shared_masks_and_sparse_view():
    n = 612
    prev = None
    fwd = build_forward(load_config(REPO / "configs" / "progressive.yaml")["forward"], n)
    for k in (16, 32, 64, 128):
        m = shared_mask(n, k)
        assert m.sum() == k and m[0] and m[-1]
        assert np.array_equal(m, fwd.mask(k))                                           # existing exact rule
        if prev is not None:
            assert np.all(prev <= m)                                                    # nested
        prev = m
    x = np.random.default_rng(0).normal(size=(4, 9, n))
    v = SparseView.observe(x, shared_mask(n, 16))
    assert v.values.shape == (4, 9, 16) and np.unique(v.idx).size == 16
    assert np.array_equal(v.values, x[..., v.mask])
    raises(ValueError, SparseView.observe, x, np.stack([shared_mask(n, 16)] * 4))          # row-specific masks
    raises(ValueError, SparseView.observe, x, shared_mask(n, 16).astype(int))
    raises(TypeError, require_sparse, x)
    raises(TypeError, interp_linear_sparse, x)
    raises(ValueError, SparseView, np.zeros((2, 1, 5)), np.array([0, 3, 2, 4, 9]), n)


# ---------------------------------------------------------------------------- helpers for pipelines
def _kcs_pre(x_train, f_v, n, budgets=(16, 32)):
    pre = train_preprocessing(x_train, f_v, 16, 40)
    kcs = build_k_contexts(n, list(budgets), "nested_uniform", True, f_v, CFG["similarity"], pre["pod"])
    return pre, kcs


def _pipeline(path, labels):
    info, reader, sel, _, _ = _select(path, labels)
    segs = ["scan_forward", "scan_backward"]
    f_v = read_free_wave_nm(path, info) / info["deflection_sensitivity_nm_per_V"]
    xt = np.concatenate([reader.get(s, sel.block[sel.idx("train")]) for s in segs]).astype(np.float64)
    pre, kcs = _kcs_pre(xt, f_v, info["n_samples"])
    res = run_chunks(reader, sel, segs, kcs, pre, f_v, CFG, chunk=7, log=lambda *a: None)
    r1 = np.flatnonzero(np.abs(sel.offsets).max(1) <= 1)
    pr = run_probes(res["center"], res["pair"], segs, sel, kcs, pre, CFG, center_strata(res["center"], res["pair"], r1),
                    log=lambda *a: None)
    return dict(sel=sel, pre=pre, res=res, pr=pr, reader=reader, kcs=kcs)


# ---------------------------------------------------------------------------- 5. leakage
def test_leakage_val_test_changes_and_unobserved_samples():
    p = _fixture()
    q = TMP / "fx_perturbed.nhf"
    shutil.copy(p, q)
    lab = _labels()
    info = inspect_nhf(q)
    n = info["n_samples"]
    flat = lab.ravel()
    with h5py.File(q, "r+") as f:                                                         # change val + test values
        for sid in ("scan_forward", "scan_backward"):
            ds = f[info["segments"][sid]["dataset"]]
            raw = ds[:].reshape(-1, n)
            m = np.isin(flat, [1, 2])
            raw[m] = np.clip(raw[m].astype(np.int32) // 2 + 1000, -32767, 32767).astype(np.int16)
            ds[:] = raw.ravel()
    a, b = _pipeline(p, lab), _pipeline(q, lab)
    assert np.array_equal(a["sel"].block, b["sel"].block) and np.array_equal(a["sel"].random_blocks, b["sel"].random_blocks)
    assert a["pre"]["sha256"] == b["pre"]["sha256"]                                        # norm / POD / residual mean
    for key, ca in a["pr"]["coefs"].items():                                               # probe weights + scalers
        cb = b["pr"]["coefs"][key]
        assert all(np.array_equal(ca[t], cb[t]) for t in ca), key
    va = {(m["arm"], m["K"]): m["missing_rmse"] for m in a["pr"]["metrics"] if m["split"] == "val" and m["stratum"] == "all"}
    vb = {(m["arm"], m["K"]): m["missing_rmse"] for m in b["pr"]["metrics"] if m["split"] == "val" and m["stratum"] == "all"}
    assert va[("CENTER", 16)] != vb[("CENTER", 16)]                                         # val used for metrics only
    for d in (a, b):
        assert d["reader"].stats["refused_requests"] == 0
        assert np.all(np.isin(flat[np.flatnonzero(d["reader"].lut >= 0)], [0, 1]))       # no test reads
        assert not any(m["split"] == "test" for m in d["pr"]["metrics"])
    # unobserved samples of center / local / random positions do not change any input or prediction
    reader, sel, kcs, pre = a["reader"], a["sel"], a["kcs"], a["pre"]
    f_v = read_free_wave_nm(p, info) / info["deflection_sensitivity_nm_per_V"]
    vi = sel.idx("val")
    allb = np.concatenate([sel.block[vi, None], sel.local_blocks[vi], sel.random_blocks[vi]], 1)
    x = reader.get("scan_forward", allb).astype(np.float64)
    rng = np.random.default_rng(3)
    for k, kc in kcs.items():
        xp = x.copy()
        xp[..., ~kc.mask] = rng.normal(0, 2, size=xp[..., ~kc.mask].shape)
        fa = sparse_features(SparseView.observe(x, kc.mask), kc, pre["norm"], 1e-12)
        fb = sparse_features(SparseView.observe(xp, kc.mask), kc, pre["norm"], 1e-12)
        for key in ("z", "P_center", "pchip_center", "Y_center"):
            assert np.array_equal(fa[key], fb[key], equal_nan=True), key
        for d in fa["s"]:
            assert np.array_equal(fa["s"][d], fb["s"][d], equal_nan=True), d
        for d in fa["pod_recon"]:
            assert np.array_equal(fa["pod_recon"][d], fb["pod_recon"][d])
        oa, ob = oracle_full(x, f_v, pre, 40, 1e-12, [3]), oracle_full(xp, f_v, pre, 40, 1e-12, [3])
        assert not np.array_equal(oa["raw_cos"], ob["raw_cos"])                            # oracle may change


# ---------------------------------------------------------------------------- 6. fits / POD
def test_sparse_fit_and_pod():
    n = 612
    f = fixture_template(n) * 1.1
    i = np.arange(n)
    tau, a, b = 7, 1.3, 0.2
    x = a * f[np.clip(i - tau, 0, n - 1)] + b
    for k in (128, 64):
        idx = np.flatnonzero(shared_mask(n, k))
        rf = SparseRefFit(f, idx, 40, 6)
        assert np.all((rf.J >= 40) & (rf.J < n - 40)) and rf.available
        out = rf.fit(SparseView.observe(x[None], shared_mask(n, k)))
        assert out["shift"][0, 0] == tau and abs(out["a"][0, 0] - a) < 1e-9 and abs(out["b"][0, 0] - b) < 1e-9
        assert out["residual"].shape[-1] == rf.J.size and np.abs(out["residual"]).max() < 1e-9
    neg = SparseRefFit(f, np.flatnonzero(shared_mask(n, 64)), 40, 6).fit(SparseView.observe(-x[None], shared_mask(n, 64)))
    assert neg["a"][0, 0] == 0.0 and neg["shift"][0, 0] == 0                              # a >= 0, tie -> tau = 0
    const = SparseRefFit(f, np.flatnonzero(shared_mask(n, 64)), 40, 6).fit(
        SparseView.observe(np.full((1, n), 0.3), shared_mask(n, 64)))
    assert const["shift"][0, 0] == 0 and np.isnan(const["r2"][0, 0])                       # R2 N/A on zero variance
    few = SparseRefFit(f, np.array([0, 5, 50, 300, 611]), 40, 6)
    assert not few.available and not few.fit(SparseView(np.zeros((1, 1, 5)), np.array([0, 5, 50, 300, 611]), n))["valid"].any()
    flat_t = SparseRefFit(np.ones(n), np.flatnonzero(shared_mask(n, 64)), 40, 6)
    assert not flat_t.template_ok.any()
    # K = N reproduces the existing full-rate fit
    rng = np.random.default_rng(1)
    xs = np.stack([rng.uniform(0.5, 2) * f[np.clip(i - rng.integers(-30, 30), 0, n - 1)] + rng.normal(0, 0.05, n)
                   for _ in range(6)])
    full = ReferenceFitBatch(f, 40).fit(xs)
    sp = SparseRefFit(f, np.arange(n), 40, 6).fit(SparseView(xs[:, None, :], np.arange(n), n))
    assert np.array_equal(sp["shift"][:, 0], full["shift"]) and np.allclose(sp["a"][:, 0], full["a"], atol=1e-10)
    assert np.allclose(sp["b"][:, 0], full["b_nm"], atol=1e-10)
    ff = full_reference_fit(xs, f, 40)
    assert np.allclose(ff["residual"], sp["residual"][:, 0], atol=1e-9)
    # POD: exact rank-3 train data; sparse ridge recovers coefficients; rank-deficient / d > K flagged
    basis = np.linalg.qr(rng.normal(size=(n, 3)))[0]
    mu = 0.1 * np.sin(i / 40)
    coef = rng.normal(size=(200, 3)) * [3, 2, 1]
    xt = mu + coef @ basis.T
    pod = PODBasis.fit(xt, 8)
    assert np.allclose(pod.basis.T @ pod.basis, np.eye(8), atol=1e-10)
    assert all(pod.basis[np.argmax(np.abs(pod.basis[:, j])), j] > 0 for j in range(8))
    assert pod.info["cumulative_energy"][2] > 1 - 1e-12 and len(pod.info["basis_sha256"]) == 64
    ps = PODSparse(pod, np.flatnonzero(shared_mask(n, 32)), 3)
    v = SparseView.observe(xt[:5], shared_mask(n, 32))
    a_hat, a_or = ps.coeffs(v)[:, 0], pod.oracle_coeffs(xt[:5], 3)
    assert np.allclose(a_hat, a_or, rtol=1e-3, atol=1e-3) and not ps.diag["unreliable"]
    assert PODSparse(pod, np.array([0, 300, 611]), 8).diag["unreliable"]                  # d > K
    zero_at_obs = PODBasis(mean=np.zeros(n), basis=np.eye(n)[:, 100:103], singular_values=np.ones(3),
                           explained=np.ones(3) / 3, n_train=3)
    d = PODSparse(zero_at_obs, np.flatnonzero(shared_mask(n, 16)), 3).diag
    assert d["unreliable"] and "rank<d" in d["unreliable_reason"]
    # basis depends on train rows only
    pod2 = PODBasis.fit(xt.copy(), 8)
    assert pod2.info["basis_sha256"] == pod.info["basis_sha256"]


# ---------------------------------------------------------------------------- 7. similarity / phase
def test_similarity_and_phase():
    u = np.array([[1.0, 2.0, 3.0]])
    s, r = cosine(u, u)
    assert s[0] == 1.0 and r[0] == 0
    assert cosine(u, -u)[0][0] == -1.0 and cosine(np.array([1.0, 0]), np.array([0.0, 1]))[0] == 0.0
    s, r = cosine(np.zeros(3), u[0])
    assert np.isnan(s) and r == 2
    s, r = cosine(np.array([np.nan, 1, 1]), u[0])
    assert np.isnan(s) and r == 1
    s, r = cosine(u, u, desc_valid_u=np.array([False]))
    assert np.isnan(s[0]) and r[0] == 3
    near = u[0] * (1 + 1e-15)
    assert cosine(u[0], near)[0] <= 1.0                                                    # clip only roundoff
    ss = np.linspace(-1, 1, 201)
    th = phase(ss, "angular")
    z = unit_phasor(th)
    assert np.allclose(z.real, ss, atol=1e-12) and np.allclose(z.imag, np.sqrt(1 - ss ** 2), atol=1e-12)
    assert np.allclose(np.abs(z), 1) and np.allclose(np.abs(1 - z) ** 2, 2 * (1 - ss), atol=1e-12)
    for mp in ("angular", "linear", "power0.5", "power2"):
        t = phase(ss, mp)
        assert abs(t[-1]) < 1e-12 and abs(t[0] - np.pi) < 1e-12 and np.all(np.diff(t) <= 1e-15), mp
        assert np.isnan(phase(np.array([np.nan]), mp))[0]
    h = np.random.default_rng(0).normal(size=(5, 7))
    zz = unit_phasor(np.random.default_rng(1).uniform(0, np.pi, size=(5, 1)))
    prod = zz * h
    assert np.allclose(prod.real, np.cos(np.angle(zz)) * h, atol=1e-12)
    assert np.allclose(prod.imag, np.sin(np.angle(zz)) * h, atol=1e-12)


# ---------------------------------------------------------------------------- 8. weights / probe
def test_weights_ridge_dc_and_metrics():
    s = np.array([[0.9, 0.1, np.nan, -0.5], [np.nan] * 4, [1e3, 1e3 - 1, np.nan, 0.0]])
    w = context_weights(s, 4.0)
    assert np.allclose(w["w"].sum(1), 1) and w["w"][0, 2] == 0 and np.isfinite(w["w"]).all()
    assert w["fallback"].tolist() == [False, True, False] and np.allclose(w["w"][1], 0.25)
    assert w["n_valid"].tolist() == [3, 0, 3] and np.allclose(w["n_eff"][1], 4)
    zq = np.random.default_rng(0).normal(size=(3, 4, 5))
    assert np.allclose(weighted_context(zq, w["w"])[1], zq[1].mean(0))
    # local / random arms: same feature width
    cen = {"z_K16": np.random.default_rng(1).normal(size=(6, 49, 16))}
    pair = {"s_RAW_K16": np.random.default_rng(2).uniform(-1, 1, size=(6, 48))}
    r1 = np.flatnonzero(np.abs(patch_offsets(2)).max(1) <= 1)
    widths = {_context_feature(cen, pair, dict(context=c, similarity=sm), 16, np.arange(6), r1, 4.0)[0].shape[1]
              for c in ("local", "random") for sm in ("uniform", "RAW")}
    assert widths == {32}
    # ridge: recovers a linear map, lambda convention, train-only scaling, intercept
    rng = np.random.default_rng(3)
    F = rng.normal(size=(400, 6)) * [1, 2, 3, 4, 5, 6] + 3
    W = rng.normal(size=(6, 4))
    E = F @ W + 0.5 + 1e-6 * rng.normal(size=(400, 4))
    p = RidgeProbe(1e-8).fit(F, E)
    assert np.allclose(p.predict(F), E, atol=1e-4)
    lam = 0.3
    q = RidgeProbe(lam).fit(F, E)
    fs = (F - q.f_mean) / q.f_scale
    grad = 2 * fs.T @ (fs @ q.w - (E - q.e_mean)) / len(F) + 2 * lam * q.w
    assert np.abs(grad).max() < 1e-9                                                        # optimum of the stated objective
    assert np.allclose(q.predict(q.f_mean[None]), q.e_mean)
    F2 = np.concatenate([F, F[:, :1]], 1)                                                   # constant columns handled
    F2[:, -1] = 7.0
    assert RidgeProbe(lam).fit(F2, E).info["n_constant_columns"] == 1
    # no spurious context gain: target depends on the center only, context = independent noise
    n_tr, n_va, k = 600, 300, 8
    zc = rng.normal(size=(n_tr + n_va, k))
    tgt = zc @ rng.normal(size=(k, 5)) + 0.3 * rng.normal(size=(n_tr + n_va, 5))
    ctx = rng.normal(size=(n_tr + n_va, k))
    pc = RidgeProbe(1e-2).fit(zc[:n_tr], tgt[:n_tr])
    px = RidgeProbe(1e-2).fit(np.c_[zc, ctx][:n_tr], tgt[:n_tr])
    ec = np.sqrt(np.mean((pc.predict(zc[n_tr:]) - tgt[n_tr:]) ** 2))
    ex = np.sqrt(np.mean((px.predict(np.c_[zc, ctx][n_tr:]) - tgt[n_tr:]) ** 2))
    assert (ec - ex) / ec < 0.01
    # hard DC bit-exact and the missing-RMSE denominator
    n = 40
    m = shared_mask(n, 8)
    xt = rng.normal(size=(3, n))
    view = SparseView.observe(xt.astype(np.float32).astype(np.float64), m)
    xh = hard_dc(np.zeros((3, n)), view)
    assert np.array_equal(xh[:, m], view.values[:, 0]) and np.all(xh[:, ~m] == 0)
    met = center_metrics(xh, xt, m)
    assert met["n_missing_entries"] == 3 * (n - 8)
    assert abs(met["missing_rmse"] - np.sqrt(np.sum(xt[:, ~m] ** 2) / (3 * (n - 8)))) < 1e-12
    assert met["obs_max_abs_err"] < 1e-6


# ---------------------------------------------------------------------------- 9. end-to-end
def test_cli_synthetic_end_to_end_and_rerun():
    out, raw = TMP / "res", TMP / "raw"
    base = [sys.executable, str(REPO / "experiments" / "spatial_stage0.py"), "--mode", "smoke", "--source", "synthetic",
            "--set", f"run.output={out}", "--set", f"run.raw_output={raw}", "--set", "data.synthetic.nx=64",
            "--set", "data.synthetic.ny=64", "--set", "sampling.smoke.train_groups=16", "--set", "sampling.smoke.val_groups=8"]
    r = subprocess.run([sys.executable, str(REPO / "experiments" / "spatial_stage0.py")], capture_output=True, text=True)
    assert r.returncode != 0 and "--mode" in r.stderr                                        # no default heavy run
    for rid in ("a", "b"):
        r = subprocess.run(base + ["--run-id", rid], capture_output=True, text=True, cwd=REPO)
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    ck = json.loads((out / "a" / "checks.json").read_text())
    for key in ("geometry_ok", "fb_pairing_ok", "patch_membership_ok", "split_context_disjoint", "same_centers_all_arms",
                "same_masks_all_positions", "random_controls_ok", "train_only_preprocessing", "no_test_waveform_read",
                "no_test_evaluation", "sparse_input_only", "hard_dc_exact", "metrics_finite_for_valid_arms",
                "all_invariants_pass", "required_outputs_present"):
        assert ck[key] is True, key
    import csv
    met = list(csv.DictReader(open(out / "a" / "probes" / "metrics.csv")))
    assert {m["split"] for m in met} == {"train", "val"}
    assert {"split", "arm", "pattern", "radius", "similarity", "K", "n_waves", "missing_rmse", "missing_mae",
            "fit_seconds"} <= set(met[0])
    assert {m["radius"] for m in met} >= {"1", "2"}
    sl = json.loads((out / "a" / "probes" / "shortlist.json").read_text())
    assert sl["automatic_model_selection"] is False
    rs = json.loads((out / "a" / "run_summary.json").read_text())
    assert rs["neural_network_trained"] is False
    assert not any("epoch" in k.lower() for d in (ck, rs) for k in d)                      # no epoch fields recorded
    r = subprocess.run([sys.executable, str(REPO / "experiments" / "spatial_stage0.py"), "--compare-runs",
                        str(out / "a"), str(out / "b")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:]
    rep = json.loads((out / "b" / "rerun_compare.json").read_text())
    assert rep["identical"] and rep["files_compared"] > 20
    # the comparison does detect a change
    m = (out / "b" / "probes" / "primary_ranking.csv")
    m.write_text(m.read_text().replace("CENTER", "CENTRE", 1))
    r = subprocess.run([sys.executable, str(REPO / "experiments" / "spatial_stage0.py"), "--compare-runs",
                        str(out / "a"), str(out / "b")], capture_output=True, text=True)
    assert r.returncode == 1


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    shutil.rmtree(TMP, ignore_errors=True)
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
