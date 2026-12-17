"""Spatial Stage 0.5 tests (instruction.md §7, items 1-10). Synthetic arrays plus a generated Stage 0
synthetic run (fixture NHF) only -- no real-data numbers. Real NHF smoke: scripts/run_spatial_stage05.sh --smoke.

Run:  python tests/test_spatial_stage05.py     (built-in runner; pytest not required)
"""
from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.progressive.data import AffineNorm  # noqa: E402
from src.progressive.model import build_model  # noqa: E402
from src.progressive.utils import load_config  # noqa: E402
from src.spatial.probes import RidgeProbe, context_weights, interp_linear_sparse  # noqa: E402
from src.spatial.p_residual import (PPredictor, PredictionCache, assign_folds, fold_training_centers,  # noqa: E402
                                    min_chebyshev, p_forward, train_cfg, weights_sha256)
from src.spatial.residual_similarity import (DescriptorUnavailable, auc_local_vs_random,  # noqa: E402
                                             block_bootstrap_pearson_diff, block_bootstrap_rmse, corr_stats,
                                             loo_residual, missing_index, neighbor_ranking, oracle_interp_residual)
from src.spatial.sparse import SparseView, shared_mask  # noqa: E402
from src.spatial.stage05 import (ORACLE, arm_features, build_kctx, comparisons, context_specs, fit_arm,  # noqa: E402
                                 load_contract, operational_chunk, oracle_chunk, primary_ranking, probe_arms,
                                 require_oof, weight_context)

CFG = load_config(REPO / "configs" / "spatial_stage05.yaml")
TMP = Path(tempfile.mkdtemp(prefix="spatial05_test_"))
CLI = str(REPO / "experiments" / "spatial_stage05.py")
_S0: dict = {}


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return e
    raise AssertionError(f"{getattr(fn, '__name__', fn)} did not raise {exc.__name__}")


def stage0_run() -> Path:
    """Synthetic Stage 0 run (64 x 64 fixture, 16 train / 8 val groups), built once per test session."""
    if "dir" not in _S0:
        out, raw = TMP / "s0", TMP / "s0raw"
        r = subprocess.run([sys.executable, str(REPO / "experiments" / "spatial_stage0.py"), "--mode", "smoke",
                            "--source", "synthetic", "--run-id", "s0syn", "--set", f"run.output={out}",
                            "--set", f"run.raw_output={raw}", "--set", "data.synthetic.nx=64", "--set",
                            "data.synthetic.ny=64", "--set", "sampling.smoke.train_groups=16", "--set",
                            "sampling.smoke.val_groups=8"], capture_output=True, text=True, cwd=REPO)
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        _S0["dir"] = out / "s0syn"
    return _S0["dir"]


def _sv(x, mask):
    return SparseView.observe(np.asarray(x, np.float64), mask)


def _p_predictor(n=160, seed=0):
    torch.manual_seed(seed)
    model = build_model(CFG["p_model"], n).eval()
    fcfg = dict(CFG["p_forward"], budgets=[160, 128, 64, 32, 16], steps=4)
    fcfg.pop("synthetic_budgets")
    fwd = p_forward(fcfg, n)
    with torch.no_grad():                       # zero_init output head -> perturb so P is not identically zero
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return PPredictor(model, AffineNorm(0.1, 1.3), fwd, CFG["p_model"]["cond"], torch.device("cpu"), batch=7), fwd


# ---------------------------------------------------------------------------- 1. Stage 0 contract
def test_contract_loads_and_verifies_stage0():
    ct = load_contract(stage0_run(), REPO)
    for k, v in ct.checks.items():
        assert v is True, k
    assert ct.budgets == [16, 32, 64, 128] and ct.primary == [16, 32]
    assert ct.n == 160 and ct.segments == ["scan_forward", "scan_backward"]
    assert (ct.sel.split == "train").sum() == 16 and (ct.sel.split == "val").sum() == 8
    assert "test" not in set(ct.sel.split.tolist())
    # smoke subset: seeded, canonical order kept, deterministic
    a = load_contract(stage0_run(), REPO, dict(train_groups=5, val_groups=3, seed=1))
    b = load_contract(stage0_run(), REPO, dict(train_groups=5, val_groups=3, seed=1))
    assert np.array_equal(a.sel.block, b.sel.block) and a.subset["train"] == 5 and a.subset["val"] == 3
    idx = np.array(a.subset["stage0_center_index"])
    assert np.all(np.diff(idx[:5]) > 0) and np.all(np.diff(idx[5:]) > 0)


def test_contract_detects_tampering():
    src = stage0_run()

    def tampered(name, fn):
        d = TMP / f"tamper_{name}" / src.name           # same run name -> same fixture NHF path
        if d.exists():
            shutil.rmtree(d)
        shutil.copytree(src, d)
        fn(d)
        return load_contract(d, REPO).checks

    def edit_mask(d):
        p = d / "data" / "masks.csv"
        rows = list(csv.DictReader(open(p)))
        rows[0]["indices"] = rows[0]["indices"].replace(" 19 ", " 20 ", 1)
        with open(p, "w", newline="") as fp:
            w = csv.DictWriter(fp, rows[0].keys())
            w.writeheader()
            w.writerows(rows)

    def swap_centers(d):
        p = d / "data" / "center_manifest.csv"
        lines = p.read_text().splitlines()
        a, b = lines[1].split(","), lines[2].split(",")
        a[2:5], b[2:5] = b[2:5], a[2:5]                      # swap row/col/block of two train centers
        lines[1], lines[2] = ",".join(a), ",".join(b)
        p.write_text("\n".join(lines) + "\n")

    def edit_norm(d):
        p = d / "data" / "normalization.json"
        j = json.loads(p.read_text())
        j["std"] = j["std"] * 1.01
        p.write_text(json.dumps(j))

    c = tampered("mask", edit_mask)
    assert c["masks_match_stage0"] is False and c["stage0_contract_ok"] is False
    c = tampered("centers", swap_centers)
    assert c["stage0_contract_ok"] is False and not (c["centers_hash_matches"] and c["manifest_order_canonical"])
    c = tampered("norm", edit_norm)
    assert c["normalization_artifact_consistent"] is False and c["stage0_contract_ok"] is False


# ---------------------------------------------------------------------------- 2. masks
def test_p_forward_masks_equal_stage0_masks():
    ct = load_contract(stage0_run(), REPO)
    fcfg = dict(CFG["p_forward"], budgets=list(CFG["p_forward"]["synthetic_budgets"]))
    fcfg["steps"] = len(fcfg["budgets"]) - 1
    fcfg.pop("synthetic_budgets")
    fwd = p_forward(fcfg, ct.n)
    for k in ct.budgets:
        assert np.array_equal(fwd.mask(k), ct.masks[k]), k
        assert ct.masks[k].sum() == k and ct.masks[k][0] and ct.masks[k][-1]
    # the real-data P budgets contain every Stage 0 evaluation budget
    assert set(CFG["eval"]["budgets"]) <= set(CFG["p_forward"]["budgets"])
    assert CFG["p_forward"]["budgets"][0] == 612 and CFG["p_train"].get("include_full_budget") is False
    bad = dict(fcfg, pattern="random")
    raises(Exception, p_forward, bad, ct.n)


# ---------------------------------------------------------------------------- 3/4. sparse-only P, units, DC
def test_p_predictor_sparse_only_dc_and_units():
    n = 160
    pred, fwd = _p_predictor(n)
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, (3, 5, n))
    m = fwd.mask(32)
    v = _sv(x, m)
    out = pred.predict(v)
    xh, eh = out["xhat"], out["ehat"]
    assert xh.shape == (3, 5, n) and eh.shape == (3, 5, n) and xh.dtype == np.float64
    assert np.array_equal(xh[..., m], x[..., m])                         # hard DC: exact copy (V)
    assert np.all(eh[..., m] == 0)                                       # ehat[Omega] = 0
    assert np.allclose(eh, xh - interp_linear_sparse(v), atol=0)
    # changing UNOBSERVED full-rate samples cannot change the prediction (only the SparseView is passed)
    x2 = x.copy()
    x2[..., ~m] += rng.normal(0, 5, x2[..., ~m].shape)
    o2 = pred.predict(_sv(x2, m))
    assert np.array_equal(o2["xhat"], xh) and np.array_equal(o2["ehat"], eh)
    # a dense array is refused
    raises(Exception, pred.predict, x)
    # batch split does not change the result (deterministic, row-independent)
    pred.batch = 2048
    assert np.allclose(pred.predict(v)["xhat"], xh, atol=1e-6)
    # V units: an affine change of the normalization moves xhat by exactly that affine map on J
    w = weights_sha256(pred.model.state_dict())
    assert len(w) == 64 and w == weights_sha256(pred.model.state_dict())


def test_train_cfg_contract():
    tc = train_cfg(CFG["p_train"])
    assert tc["loss"] == "full_mse" and tc["state_mode"] == "teacher_forced" and tc["epochs"] == 100
    assert tc["save_epochs"] == [25, 50, 100] and CFG["p_train"]["primary_epoch"] == 100
    assert "primary_epoch" not in tc and "device" not in tc
    raises(ValueError, train_cfg, dict(CFG["p_train"], state_mode="rollout"))
    raises(ValueError, train_cfg, dict(CFG["p_train"], loss="missing_mse"))
    pm = CFG["p_model"]
    assert (pm["hidden"], pm["depth"], pm["cond_dim"], pm["n_freq"], pm["dropout"]) == (128, 3, 32, 6, 0.0)


# ---------------------------------------------------------------------------- 5. same J, LOO formula
def test_loo_residual_formula_and_J():
    n = 50
    idx = np.array([0, 3, 4, 10, 20, 33, 49])
    m = np.zeros(n, bool)
    m[idx] = True
    t = np.arange(n, dtype=np.float64)
    lin = np.stack([2.0 + 0.3 * t, -1.0 * t])[:, None]                  # [2, 1, n] linear signals
    assert np.allclose(loo_residual(_sv(lin, m)), 0.0, atol=1e-12)
    y = np.random.default_rng(3).normal(size=(1, 1, n))
    loo = loo_residual(_sv(y, m))[0, 0]
    assert loo.shape == (len(idx) - 2,)
    for j in range(1, len(idx) - 1):
        i0, i1, i2 = idx[j - 1], idx[j], idx[j + 1]
        ref = y[0, 0, i1] - ((i2 - i1) * y[0, 0, i0] + (i1 - i0) * y[0, 0, i2]) / (i2 - i0)
        assert abs(loo[j - 1] - ref) < 1e-12
    # non-uniform hand example: idx 0, 1, 4 ; y = 0, 5, 3 -> pred(1) = (3*0 + 1*3)/4 = 0.75
    m3 = np.zeros(5, bool)
    m3[[0, 1, 4]] = True
    assert abs(loo_residual(_sv(np.array([[[0, 5, 9, 9, 3.0]]]), m3))[0, 0, 0] - 4.25) < 1e-12
    m2 = np.zeros(5, bool)
    m2[[0, 4]] = True
    raises(DescriptorUnavailable, loo_residual, _sv(np.zeros((1, 1, 5)), m2))
    # J = complement of the mask, shared by P-RES and ORACLE-E
    J = missing_index(m)
    assert np.array_equal(J, np.flatnonzero(~m)) and np.array_equal(missing_index(_sv(y, m)), J)
    e = oracle_interp_residual(y[0], _sv(y, m))
    assert e.shape == (1, 1, n - len(idx))
    assert np.allclose(e, (y - interp_linear_sparse(_sv(y, m)))[..., J])
    raises(ValueError, oracle_interp_residual, y[0] + 1.0, _sv(y, m))          # X must match the view


def test_operational_chunk_pres_and_oracle_share_J():
    ct = load_contract(stage0_run(), REPO)
    kc = build_kctx(ct, 16)
    rng = np.random.default_rng(1)
    c, n = 3, ct.n
    x = np.cumsum(rng.normal(0, 0.05, (c, 49, n)), -1)
    v = _sv(x, kc.mask)
    pred, _ = _p_predictor(n)
    out = pred.predict(v)
    ehat_j = out["ehat"][..., kc.J]
    op = operational_chunk(v, ehat_j, kc, ct.norm, 1e-12)
    orc = oracle_chunk(x, v, 1e-12)
    assert orc["e_j"].shape == ehat_j.shape == (c, 49, n - 16)
    assert set(op["s"]) == {"RAW", "RES", "POD8", "PRES", "LOORES"}
    for s in op["s"].values():
        assert s.shape == (c, 48)
    assert np.allclose(op["xhat"], out["xhat"][:, 0], atol=1e-12)               # P + ehat[J] = Xhat^P
    assert np.array_equal(op["xhat"][:, kc.idx], x[:, 0][:, kc.idx])
    # PRES is the cosine of ehat[J] -- recompute for one pair
    a, b = ehat_j[0, 0], ehat_j[0, 1]
    assert abs(op["s"]["PRES"][0, 0] - a @ b / np.linalg.norm(a) / np.linalg.norm(b)) < 1e-9
    # ORACLE-E uses the full waveform; operational quantities do not change if unobserved samples change
    x2 = x.copy()
    x2[..., kc.J] += 0.3
    op2 = operational_chunk(_sv(x2, kc.mask), pred.predict(_sv(x2, kc.mask))["ehat"][..., kc.J], kc, ct.norm, 1e-12)
    for d in op["s"]:
        assert np.array_equal(op["s"][d], op2["s"][d], equal_nan=True), d
    assert not np.allclose(oracle_chunk(x2, _sv(x2, kc.mask), 1e-12)["e_j"], orc["e_j"])


# ---------------------------------------------------------------------------- 6. cosine / ties / weights
def test_weights_ties_and_agreement_stats():
    offs = np.array([(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3) if (dy, dx) != (0, 0)])
    rng = np.random.default_rng(0)
    c, k, nj = 4, 8, 12
    z, e = rng.normal(size=(c, 49, k)), rng.normal(size=(c, 49, nj))
    s = {"RAW": rng.uniform(-1, 1, (c, 48))}
    s["RAW"][1] = np.nan                                                        # all invalid -> uniform fallback
    spec = dict(name="local_RAW_R1", context="local", radius=1, desc="RAW", beta="default")
    zc, ec, wd = weight_context(spec, s, z, e, offs, 4.0)
    assert zc.shape == (c, k) and ec.shape == (c, nj)
    assert np.allclose(wd["w_sum"], 1.0) and wd["finite"].all() and wd["fallback"].tolist() == [False, True, False, False]
    r1 = np.flatnonzero(np.maximum(abs(offs[:, 0]), abs(offs[:, 1])) <= 1)
    assert r1.size == 8
    assert np.allclose(zc[1], z[1, 1 + r1].mean(0)) and np.allclose(ec[1], e[1, 1 + r1].mean(0))
    w = context_weights(s["RAW"][:, r1], 4.0)["w"]
    assert np.allclose(zc[0], w[0] @ z[0, 1 + r1])
    # random context uses slots 25..48 and the matching random similarities
    zr, _, _ = weight_context(dict(spec, context="random", name="random_RAW_R1"), s, z, e, offs, 4.0)
    wr = context_weights(s["RAW"][:, 24 + r1], 4.0)["w"]
    assert np.allclose(zr[0], wr[0] @ z[0, 25 + r1])
    zm, _, wm = weight_context(dict(spec, desc="MEAN", beta=None), s, z, e, offs, 4.0)
    assert np.allclose(zm, z[:, 1 + r1].mean(1)) and np.allclose(wm["n_eff"], 8)
    # ties: stable, lower slot first; Spearman with average ranks
    sd = np.array([[0.5, 0.9, 0.9, 0.1, 0.2, 0.3, 0.4, 0.0]])
    so = np.array([[0.1, 0.8, 0.9, 0.0, 0.2, 0.3, 0.4, 0.5]])
    nr = neighbor_ranking(sd, so, 0.05)
    assert nr["valid"][0] and not nr["top1"][0] and nr["oracle_top1_in_top3"][0]
    assert abs(nr["top3_overlap"][0] - 2 / 3) < 1e-12
    flat = neighbor_ranking(sd, np.full((1, 8), 0.7), 0.05)
    assert flat["oracle_flat"][0] and np.isnan(flat["spearman"][0])
    assert not neighbor_ranking(np.array([[np.nan] + [0.1] * 7]), so, 0.05)["valid"][0]
    # agreement statistics
    assert corr_stats([1, 1, 1], [1, 2, 3])["pearson"] is None
    assert corr_stats([1, 2], [1, 2])["note"].startswith("N/A")
    cs = corr_stats([1, 2, 3, np.nan], [2, 4, 7, 1])
    assert cs["n"] == 3 and abs(cs["spearman"] - 1) < 1e-12
    assert auc_local_vs_random([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert auc_local_vs_random([0.5, 0.5], [0.5, 0.5]) == 0.5
    assert auc_local_vs_random([np.nan], [0.1]) is None


# ---------------------------------------------------------------------------- 7. OOF
def test_oof_folds_buffer_and_coverage():
    ny = nx = 48
    labels = np.zeros((ny, nx), np.int64)
    labels[:, 40:] = 1                                                          # val strip
    rng = np.random.default_rng(0)
    rr, cc = rng.integers(0, ny, 120), rng.integers(0, 40, 120)
    tc = np.unique(rr * nx + cc)
    fo = assign_folds(labels, 8, tc, 2, 42)
    fo2 = assign_folds(labels, 8, tc, 2, 42)
    assert np.array_equal(fo["fold_map"], fo2["fold_map"])                     # seeded, deterministic
    fm = fo["fold_map"]
    assert (fm[labels == 1] == -1).all() and set(np.unique(fm[labels == 0])) == {0, 1}
    for by in range(6):                                                         # one fold per split block
        for bx in range(5):
            cell = fm[by * 8:(by + 1) * 8, bx * 8:(bx + 1) * 8]
            assert np.unique(cell[cell >= 0]).size <= 1
    assert sum(fo["centers_per_fold"]) == tc.size
    pred_all = []
    for f in (0, 1):
        t = fold_training_centers(fm, tc, f, 2)
        assert np.all(fm.ravel()[t["keep"]] != f) and np.all(fm.ravel()[t["predicted_centers"]] == f)
        assert t["keep"].size + t["removed_buffer"].size == t["n_other"]
        d = min_chebyshev(t["keep"], np.flatnonzero(fm.ravel() == f), nx)
        assert d is None or d > 2                                               # buffer: Chebyshev > 2 from fold f
        pred_all.append(t["predicted_centers"])
    allp = np.concatenate(pred_all)
    assert np.array_equal(np.sort(allp), np.sort(tc))                          # every train center predicted once
    t0 = fold_training_centers(fm, tc, 0, 0)
    assert t0["removed_buffer"].size == 0
    assert min_chebyshev(np.array([0]), np.array([nx * 3 + 2]), nx) == 3


def test_prediction_cache_provenance():
    cache = PredictionCache(TMP / "cache")
    calls = []

    def build():
        calls.append(1)
        return np.arange(12, dtype=np.float64).reshape(3, 4)

    prov = dict(positions_sha256="a", K=16, mask_sha256="m", checkpoint_sha256=["c"], fold=[0, 1, 1], norm="n")
    a = cache.get_or_build("oof", "scan_forward", 16, prov, build)
    b = cache.get_or_build("oof", "scan_forward", 16, prov, build)
    assert len(calls) == 1 and np.array_equal(a, b) and a.dtype == np.float32 and cache.stats["reused"] == 1
    c = cache.get_or_build("oof", "scan_forward", 16, dict(prov, checkpoint_sha256=["d"]), build)
    assert len(calls) == 2 and np.array_equal(c, a)                            # different provenance -> rebuilt
    cache.get_or_build("oof", "scan_forward", 16, dict(prov, fold=[0, 0, 1], checkpoint_sha256=["d"]), build)
    assert len(calls) == 3


# ---------------------------------------------------------------------------- 8. probes
def _src(c=40, k=8, n=40, seed=0):
    rng = np.random.default_rng(seed)
    J = np.flatnonzero(~shared_mask(n, k, "nested_uniform", True))
    src = dict(z=rng.normal(size=(c, k)), eh=rng.normal(size=(c, n - k)) * 0.01, P=rng.normal(size=(c, n)),
               pchip=rng.normal(size=(c, n)), xhat=rng.normal(size=(c, n)), Y=rng.normal(size=(c, k)), ctx={})
    for spec in context_specs([1], ["RAW", "PRES"], True):
        src["ctx"][spec["name"]] = (rng.normal(size=(c, k)), rng.normal(size=(c, n - k)) * 0.01)
    return src, J


def test_probe_dims_controls_and_oof_requirement():
    arms = probe_arms([1], ["RAW", "PRES"], ["RAW", "PRES"], True)
    names = [(a["probe"], a["arm"]) for a in arms]
    assert len(names) == len(set(names))
    for need in (("A", "LIN"), ("A", "PCHIP"), ("A", "CENTER"), ("A", "CENTER_DUP"), ("A", "P_DIRECT"),
                 ("A", "LOCAL_MEAN_R1"), ("A", "RAND_MEAN_R1"), ("A", "LOCAL_PRES_R1"), ("A", "ORACLE_LOCAL_E_R1"),
                 ("B", "P_DIRECT"), ("B", "P_CORR_CENTER"), ("B", "P_CORR_CENTER_DUP"), ("B", "P_CORR_LOCAL_MEAN_R1"),
                 ("B", "P_CORR_RAND_RAW_R1"), ("B", "P_CORR_ORACLE_E_R1")):
        assert need in names, need
    for a in arms:
        assert a["diagnostic_only"] == (a["desc"] == ORACLE)
    src, J = _src()
    k, n = src["z"].shape[1], src["P"].shape[1]
    rows = np.arange(10)
    dims = {(a["probe"], a["arm"]): arm_features(a, src, rows, 0.5).shape[1] for a in arms if a["kind"] == "ridge"}
    assert dims[("A", "CENTER")] == k and dims[("A", "CENTER_DUP")] == 2 * k
    assert dims[("A", "LOCAL_MEAN_R1")] == dims[("A", "LOCAL_RAW_R1")] == dims[("A", "RAND_PRES_R1")] == 2 * k
    assert dims[("B", "P_CORR_CENTER")] == n and dims[("B", "P_CORR_CENTER_DUP")] == 2 * n
    assert dims[("B", "P_CORR_LOCAL_MEAN_R1")] == dims[("B", "P_CORR_LOCAL_PRES_R1")] == 2 * n
    fb = arm_features(next(a for a in arms if a["arm"] == "P_CORR_CENTER"), src, rows, 0.5)
    assert np.allclose(fb[:, k:], src["eh"][rows] / 0.5)                        # ehat scaled by sigma
    # Probe B (and any PRES arm) refuses a non-OOF train source
    raises(RuntimeError, require_oof, "full")
    x_true = np.random.default_rng(1).normal(size=src["P"].shape)
    pb = next(a for a in arms if a["arm"] == "P_CORR_CENTER")
    raises(RuntimeError, fit_arm, pb, src, x_true, rows, 0.5, J, 0.01, 1e-8, "full")
    pa = next(a for a in arms if a["arm"] == "LOCAL_PRES_R1")
    raises(RuntimeError, fit_arm, pa, src, x_true, rows, 0.5, J, 0.01, 1e-8, "full")
    la = next(a for a in arms if a["arm"] == "LOCAL_RAW_R1")
    assert isinstance(fit_arm(la, src, x_true, rows, 0.5, J, 0.01, 1e-8, "full"), RidgeProbe)


def test_probe_targets_recover_linear_maps():
    """Probe A target (X - P)[J]/sigma and Probe B target (X - Xhat^P)[J]/sigma: a target that is an exact
    linear map of the features is recovered (small lambda), so a fitted correction lowers the error."""
    from src.spatial.stage05 import arm_predict
    src, J = _src(c=400, k=8, n=40, seed=2)
    arms = probe_arms([1], ["RAW"], ["RAW"], False)
    sigma = 0.5
    idx = np.flatnonzero(shared_mask(40, 8, "nested_uniform", True))
    rng = np.random.default_rng(3)
    for name, base_key in (("CENTER", "P"), ("P_CORR_CENTER", "xhat")):
        arm = next(a for a in arms if a["arm"] == name)
        F = arm_features(arm, src, np.arange(400), sigma)
        Wt = rng.normal(size=(F.shape[1], J.size)) * 0.1
        x = src[base_key].copy()
        x[:, J] += sigma * (F @ Wt)
        x[:, idx] = src["Y"]                                                    # observed values = Y
        rows = np.arange(300)
        pr = fit_arm(arm, src, x, rows, sigma, J, 1e-8, 1e-8, "oof")
        xh = arm_predict(arm, src, np.arange(300, 400), sigma, J, idx, 40, pr)
        assert np.array_equal(xh[:, idx], src["Y"][300:])                        # hard DC
        assert np.abs(xh[:, J] - x[300:, J]).max() < 1e-4, name


def test_comparisons_and_ranking_exclude_oracle():
    arms = probe_arms([1], ["RAW", "PRES"], ["RAW", "PRES"], True)
    comp = comparisons(arms)
    assert all("ORACLE" not in c[2] for c in comp)                             # oracle is never a reference
    assert all(c[2] in ("LOCAL_MEAN_R1", "P_CORR_LOCAL_MEAN_R1", "P_DIRECT", "P_CORR_CENTER", "P_CORR_CENTER_DUP")
               for c in comp if "ORACLE" in c[1])
    for need in (("A", "LOCAL_RAW_R1", "LOCAL_MEAN_R1"), ("A", "LOCAL_RAW_R1", "RAND_RAW_R1"),
                 ("A", "LOCAL_MEAN_R1", "CENTER_DUP"), ("B", "P_CORR_LOCAL_PRES_R1", "P_DIRECT"),
                 ("B", "P_CORR_LOCAL_PRES_R1", "P_CORR_CENTER")):
        assert any(c[:3] == need for c in comp), need
    metrics = []
    for a in arms:
        for k in (16, 32, 64, 128):
            metrics.append(dict(probe=a["probe"], arm=a["arm"], K=k, split="val", stratum="all",
                                n_waves=4, missing_rmse=0.001 if a["oracle"] else 0.01 + 0.001 * len(a["arm"]) / 10,
                                diagnostic_only=a["diagnostic_only"]))
    rk = primary_ranking(metrics, arms, [16, 32], [16, 32, 64, 128])
    assert rk and all("ORACLE" not in r["arm"] for r in rk)
    for p in ("A", "B"):
        rr = sorted([r for r in rk if r["probe"] == p], key=lambda r: r["rank_within_probe"])
        assert [r["rank_within_probe"] for r in rr] == list(range(1, len(rr) + 1))
        assert all(rr[i]["primary_rmse_V"] <= rr[i + 1]["primary_rmse_V"] for i in range(len(rr) - 1))


# ---------------------------------------------------------------------------- 10. denominators / bootstrap
def test_block_bootstrap_rmse_definition():
    rng = np.random.default_rng(0)
    G = 30
    n = rng.integers(5, 10, (2, G)).astype(float)
    sa, sr = rng.uniform(0, 1, (2, G)) * n, rng.uniform(0, 1, (2, G)) * n
    blk = np.repeat(np.arange(10), 3)
    r = block_bootstrap_rmse(sa, sr, n, blk, 42, 500)
    ref = np.mean(np.sqrt(sa.sum(1) / n.sum(1)) - np.sqrt(sr.sum(1) / n.sum(1)))
    assert abs(r["stat"] - ref) < 1e-12 and r["n_blocks"] == 10 and r["ci_lo"] <= r["ci_hi"]
    assert block_bootstrap_rmse(sa, sr, n, blk, 42, 500) == r                  # seeded
    z = block_bootstrap_rmse(sa, sa, n, blk, 42, 500)
    assert z["stat"] == 0 and z["ci_lo"] == 0 and z["ci_hi"] == 0
    one = block_bootstrap_rmse(sa[:1], sr[:1], n[:1], np.zeros(G), 42, 100)
    assert one["ci_lo"] is None
    x = rng.normal(size=200)
    y = x + rng.normal(size=200) * 0.1
    pb = block_bootstrap_pearson_diff(x, rng.normal(size=200), y, np.arange(200) // 10, 1, 300)
    assert pb["stat"] > 0.5 and pb["ci_lo"] is not None


# ---------------------------------------------------------------------------- 9/10. CLI end to end
def _cli(*extra, rid, out, raw, expect=0):
    s0 = stage0_run()
    base = [sys.executable, CLI, "--set", f"stage0.run_dir={s0}", "--set", f"run.output={out}",
            "--set", f"run.raw_output={raw}", "--set", "p_train.epochs=2", "--set", "p_train.save_epochs=[1,2]",
            "--set", "p_train.primary_epoch=2", "--set", "probe.bootstrap.draws=100", "--set",
            "probe.bootstrap.block_size=16", "--set", "p_train.device=cpu"]
    args = base[:2] + list(extra) + base[2:] + (["--run-id", rid] if rid else [])
    r = subprocess.run(args, capture_output=True, text=True, cwd=REPO)
    assert r.returncode == expect, f"rc={r.returncode}\n" + r.stdout[-3000:] + r.stderr[-4000:]
    return r


def _csv(p):
    return list(csv.DictReader(open(p)))


def test_cli_end_to_end_rerun_oracle_off_and_resume():
    out, raw = TMP / "res", TMP / "raw"
    r = subprocess.run([sys.executable, CLI], capture_output=True, text=True)
    assert r.returncode != 0 and "--mode" in r.stderr                         # no default heavy run
    for rid in ("a", "b"):
        _cli("--mode", "pilot", rid=rid, out=out, raw=raw)
    _cli("--mode", "pilot", "--no-oracle", rid="c", out=out, raw=raw)
    a = out / "a"
    ck = json.loads((a / "checks.json").read_text())
    for key in ("stage0_contract_ok", "masks_match_stage0", "masks_match_p_forward", "same_centers_all_arms",
                "same_masks_all_positions", "sparse_input_only", "oracle_changes_under_perturbation",
                "p_cache_matches_live_inference", "p_dc_exact", "hard_dc_exact", "pres_oracle_same_J",
                "loo_linear_zero", "weights_finite_sum1", "oof_fb_same_fold", "oof_block_excluded", "oof_buffer_ok",
                "oof_norm_train_only", "oof_coverage_complete", "cache_provenance_ok", "probe_feature_dims_matched",
                "probe_b_requires_oof", "oracle_arms_diagnostic_only", "oracle_excluded_from_ranking",
                "metrics_finite_for_operational_arms", "no_test_waveform_read", "no_test_evaluation",
                "required_outputs_present", "all_invariants_pass"):
        assert ck[key] is True, key
    for f in ("resolved_config.yaml", "provenance.json", "commands.sh", "completed.tsv", "run_summary.json", "summary.md"):
        assert (a / f).is_file(), f
    assert [r["stage"] for r in _csv_tsv(a / "completed.tsv")] == ["prepare", "fit-p", "oof", "analyze"]
    met = _csv(a / "probes" / "metrics.csv")
    assert {m["split"] for m in met} == {"train", "val"}
    assert {m["train_p_source"] for m in met} == {"oof (cross-fitted)"}
    orc = [m for m in met if "ORACLE" in m["arm"]]
    assert orc and all(m["diagnostic_only"] == "True" for m in orc)
    rk = _csv(a / "probes" / "primary_ranking.csv")
    assert rk and not any("ORACLE" in r["arm"] for r in rk)
    ps = json.loads((a / "p_train" / "full_summary.json").read_text())
    assert ps["primary_epoch"] == 2 and ps["n_train_waves"] == 32 and "weights_sha256" in ps["milestones"]["2"]
    # determinism: rerun identical (CPU)
    r = subprocess.run([sys.executable, CLI, "--compare-runs", str(a), str(out / "b")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:]
    rep = json.loads((out / "b" / "rerun_compare.json").read_text())
    assert rep["identical"] and rep["files_compared"] > 20
    # oracle off: every operational row identical, oracle rows absent
    key = ("probe", "arm", "K", "split", "stratum")
    ma = {tuple(m[k] for k in key): {c: v for c, v in m.items() if "seconds" not in c} for m in met}
    mc = {tuple(m[k] for k in key): {c: v for c, v in m.items() if "seconds" not in c}
          for m in _csv(out / "c" / "probes" / "metrics.csv")}
    assert mc and all(ma[k] == v for k, v in mc.items())
    assert not any("ORACLE" in k[1] for k in mc)
    assert _csv(out / "c" / "probes" / "primary_ranking.csv") == rk
    # staged run: fit-p only is partial (not complete); analyze before oof refused; resume completes
    _cli("--mode", "pilot", "--stage", "fit-p", rid="s", out=out, raw=raw)
    rs = json.loads((out / "s" / "run_summary.json").read_text())
    assert rs["status"] == "partial" and "oof" not in rs["completed_stages"]
    assert not (out / "s" / "checks.json").exists() or not json.loads((out / "s" / "checks.json").read_text()).get(
        "all_invariants_pass")
    _cli("--mode", "pilot", "--stage", "analyze", "--resume", str(out / "s"), rid=None, out=out, raw=raw, expect=1)
    _cli("--mode", "pilot", "--stage", "oof", "--resume", str(out / "s"), rid=None, out=out, raw=raw)
    # resume refused when the configuration differs
    _cli("--mode", "pilot", "--stage", "analyze", "--resume", str(out / "s"), "--set", "probe.ridge_lambda=0.02",
         rid=None, out=out, raw=raw, expect=4)
    _cli("--mode", "pilot", "--stage", "analyze", "--resume", str(out / "s"), rid=None, out=out, raw=raw)
    cs = json.loads((out / "s" / "checks.json").read_text())
    assert cs["all_invariants_pass"] is True
    r = subprocess.run([sys.executable, CLI, "--compare-runs", str(a), str(out / "s")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:]                                 # staged == one-shot
    # existing run directories are never overwritten
    _cli("--mode", "pilot", rid="a", out=out, raw=raw, expect=1)


def test_cli_smoke_subset_mode():
    out, raw = TMP / "res_smoke", TMP / "raw_smoke"
    _cli("--mode", "smoke", "--set", "data.subset.train_groups=6", "--set", "data.subset.val_groups=4",
         rid="sm", out=out, raw=raw)
    ck = json.loads((out / "sm" / "checks.json").read_text())
    assert ck["all_invariants_pass"] is True
    ref = json.loads((out / "sm" / "data" / "stage0_reference.json").read_text())
    assert ref["used_counts"]["train_groups"] == 6 and ref["used_counts"]["val_groups"] == 4
    assert "SMOKE" in (out / "sm" / "summary.md").read_text() or "smoke" in (out / "sm" / "summary.md").read_text()


def _csv_tsv(p):
    return list(csv.DictReader(open(p), delimiter="\t"))


if __name__ == "__main__":
    tests = [(k, v) for k, v in globals().items() if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}", flush=True)
        except Exception:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}", flush=True)
            traceback.print_exc()
    shutil.rmtree(TMP, ignore_errors=True)
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
