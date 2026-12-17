"""Spatial Stage 1 tests (instruction.md §8, items 1-7). Synthetic arrays plus a generated Stage 0
synthetic run (fixture NHF) only -- no real-data numbers. Real NHF smoke: scripts/run_spatial_stage1.sh --smoke.

Run:  python tests/test_spatial_stage1.py     (built-in runner; pytest not required)

Item map: 1 geometry / split -> test_offsets*, test_largest*, test_cli_e2e* (manifest re-verification);
2 masks / normalization / sparse-only / test refusal -> test_masks*, test_sparse_context*, test_sparse_only*,
test_reader_refuses*, test_cli_e2e*; 3 weighted mean -> test_wmean*; 4 concat / capacity -> test_concat*,
test_param_counts*; 5 zero init / SP-B0 regression / K = N / DC -> test_zero_init*, test_spb0*, test_eval*;
6 end-to-end -> test_cli_e2e*; 7 paired / partial / resume / outputs -> test_paired*, test_primary*,
test_cli_partial*, test_cli_blocker*, test_cli_gate*.
"""
from __future__ import annotations

import csv
import gzip
import json
import logging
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
from src.progressive.model import build_model, count_parameters  # noqa: E402
from src.progressive.train import train_model  # noqa: E402
from src.progressive.utils import load_config, seed_everything  # noqa: E402
from src.spatial.data import (SPLIT_CODE, BlockReader, TestReadError, eligible_center_mask,  # noqa: E402
                              patch_blocks)
from src.spatial.p_residual import p_forward  # noqa: E402
from src.spatial.probes import center_metrics  # noqa: E402
from src.spatial.residual_similarity import block_bootstrap_rmse  # noqa: E402
from src.spatial.stage05 import load_contract  # noqa: E402
from src.spatial.stage1 import BASELINES, comparisons, paired_rows, primary_table, resolve_arms  # noqa: E402
from src.spatial.stage1_data import (OFFSETS8, largest_remainder, sparse_context, split_block_id,  # noqa: E402
                                     stride_blocks, stride_offsets, union_index)
from src.spatial.stage1_model import (SpatialP, build_arm_model, match_width, p_param_count,  # noqa: E402
                                      reference_init, spatial_param_count, state_sha256, weight_stats)
from src.spatial.stage1_train import (ArmInputs, dc_v, evaluate, make_plan, predict_norm,  # noqa: E402
                                      sparse_only_check, train_arm)

CFG = load_config(REPO / "configs" / "spatial_stage1.yaml")
TMP = Path(tempfile.mkdtemp(prefix="spatial1_test_"))
CLI = str(REPO / "experiments" / "spatial_stage1.py")
CPU = torch.device("cpu")
LOG = logging.getLogger("spatial1_test")
N_SYN = 160
_S0: dict = {}


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return e
    raise AssertionError(f"{getattr(fn, '__name__', fn)} did not raise {exc.__name__}")


def stage0_run() -> Path:
    """Synthetic Stage 0 run (96 x 96 fixture, 16 train / 8 val groups), built once per test session."""
    if "dir" not in _S0:
        out, raw = TMP / "s0", TMP / "s0raw"
        r = subprocess.run([sys.executable, str(REPO / "experiments" / "spatial_stage0.py"), "--mode", "smoke",
                            "--source", "synthetic", "--run-id", "s0syn", "--set", f"run.output={out}",
                            "--set", f"run.raw_output={raw}", "--set", "sampling.smoke.train_groups=16",
                            "--set", "sampling.smoke.val_groups=8"], capture_output=True, text=True, cwd=REPO)
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        _S0["dir"] = out / "s0syn"
    return _S0["dir"]


def _fwd(n=N_SYN):
    f = dict(CFG["forward"], budgets=list(CFG["forward"]["synthetic_budgets"]))
    f["steps"] = len(f["budgets"]) - 1
    f.pop("synthetic_budgets")
    return p_forward(f, n)


def _smooth(m, n=N_SYN, seed=0):
    """Smooth synthetic waveforms [m, n] float32 (sum of a few sinusoids; not real data)."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n)
    a = rng.normal(size=(m, 4, 1))
    f = rng.uniform(0.5, 4.0, size=(m, 4, 1))
    ph = rng.uniform(0, 2 * np.pi, size=(m, 4, 1))
    return (a * np.sin(2 * np.pi * f * t[None, None] + ph)).sum(1).astype(np.float32)


def _small_model_cfg(hidden=16):
    return dict(CFG["model"], hidden=hidden)


def _perturb(model, scale=0.05, seed=0):
    """Non-zero head / context weights so that outputs depend on every input path (tests only)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(scale * torch.randn(p.shape, generator=g))
    return model


# ---------------------------------------------------------------------------- 1. geometry / split
def test_offsets_rings_no_wrap_and_eligibility():
    assert OFFSETS8.tolist() == [[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]]
    nx, ny = 40, 30
    r, c = np.array([10, 20]), np.array([12, 25])
    for s in (1, 4, 7):
        q = stride_blocks(r, c, s, nx, ny)
        assert q.shape == (2, 8)
        assert np.array_equal(stride_offsets(s), s * OFFSETS8)
        for i in range(2):
            for j, (dy, dx) in enumerate(OFFSETS8):
                assert q[i, j] == (r[i] + s * dy) * nx + (c[i] + s * dx)        # row-major storage index
    # no wrap / clip / pad: a ring leaving the grid raises (left edge, bottom edge)
    raises(ValueError, stride_blocks, np.array([5]), np.array([0]), 1, nx, ny)
    raises(ValueError, stride_blocks, np.array([ny - 2]), np.array([20]), 4, nx, ny)
    raises(ValueError, patch_blocks, np.array([0]), np.array([0]), OFFSETS8, nx, ny)
    # eligibility: the (2R+1)^2 window is inside the grid and single-label (>= 0)
    lab = np.zeros((ny, nx), np.int64)
    lab[:, 20:] = 1
    lab[15, 5] = -1                                                       # buffer cell
    e3 = eligible_center_mask(lab, 3)
    for rr in range(ny):
        for cc in range(nx):
            win_ok = 3 <= rr < ny - 3 and 3 <= cc < nx - 3
            if win_ok:
                w = lab[rr - 3:rr + 4, cc - 3:cc + 4]
                win_ok = bool((w == w[0, 0]).all() and w[0, 0] >= 0)
            assert e3[rr, cc] == win_ok, (rr, cc)
    # max-stride pool is a subset of every smaller-stride pool
    assert np.all(eligible_center_mask(lab, 1)[e3])


def test_largest_remainder_and_split_block_id():
    q = largest_remainder(np.array([10, 10, 10]), 4)
    assert q.sum() == 4 and q.tolist() == [2, 1, 1]                      # ties -> lower block id
    q = largest_remainder(np.array([1, 30, 9]), 10)
    assert q.sum() == 10 and np.all(q <= np.array([1, 30, 9]))
    rows, cols = np.array([0, 15, 16, 31, 40]), np.array([0, 15, 0, 47, 63])
    sb = split_block_id(rows, cols, 16, 64)
    assert sb.tolist() == [0, 0, 4, 4 + 2, 8 + 3]


# ---------------------------------------------------------------------------- 2. masks / sparse / refusal
def test_masks_exact_nested_and_union():
    fwd = _fwd()
    masks = {k: fwd.mask(k) for k in fwd.schedule.budgets}
    prev = None
    for k in sorted(masks):
        m = masks[k]
        assert m.dtype == np.bool_ and int(m.sum()) == k and m[0] and m[-1]
        if prev is not None:
            assert np.all(m >= prev)                                      # nested
        prev = m
    tb = {k: masks[k] for k in masks if k < N_SYN}
    u, ku = union_index(tb)
    assert ku == max(tb) and np.array_equal(u, np.flatnonzero(tb[ku]))
    bad = dict(tb)
    bad[16] = np.roll(bad[16], 1)
    if np.any(bad[16] & ~tb[ku]):
        raises(ValueError, union_index, bad)


def test_sparse_context_observed_only_nan_safe():
    fwd = _fwd()
    m16, m128 = fwd.mask(16), fwd.mask(128)
    u, _ = union_index({16: m16, 128: m128})
    b = 3
    ctx_u = torch.randn(b, 8, u.size)
    ctx_u[:, :, torch.as_tensor(~m16[u])] = float("nan")                  # unobserved at K = 16 -> NaN
    m = torch.as_tensor(m16).expand(b, N_SYN)
    full = sparse_context(ctx_u, torch.as_tensor(u), m, N_SYN)
    assert full.shape == (b, 8, N_SYN) and torch.isfinite(full).all()
    assert torch.equal(full[:, :, torch.as_tensor(~m16)], torch.zeros(b, 8, int((~m16).sum())))
    obs = torch.as_tensor(np.flatnonzero(m16))
    pos = torch.as_tensor(np.searchsorted(u, np.flatnonzero(m16)))
    assert torch.equal(full[:, :, obs], ctx_u[:, :, pos])                 # observed values copied exactly


def test_reader_refuses_test_blocks():
    ct = load_contract(stage0_run(), REPO)
    reader = BlockReader(ct.path, ct.info, ct.segments, ct.labels, (SPLIT_CODE["train"], SPLIT_CODE["val"]), 64,
                         "drop_position")
    test_blocks = np.flatnonzero(ct.labels.ravel() == SPLIT_CODE["test"])
    assert test_blocks.size > 0
    raises(TestReadError, reader.ensure, test_blocks[:3])
    assert reader.stats["refused_requests"] >= 1
    reader.close()


def test_sparse_only_check_and_negative_control():
    n = N_SYN
    fwd = _fwd()
    cfg_m = _small_model_cfg()
    for ctx in ("none", "wmean", "concat"):
        model, _ = build_arm_model(ctx, 16, cfg_m, n, 0, None)
        _perturb(model)
        x = _smooth(6, n, 1)
        m128 = fwd.mask(128)
        u = np.flatnonzero(m128)
        c = None if ctx == "none" else np.random.default_rng(2).normal(size=(6, 8, u.size)).astype(np.float32)
        inp = ArmInputs(x, c, u, CPU)
        rep = sparse_only_check(model, inp, x.astype(np.float64), fwd.mask(16), 16, fwd, cfg_m["cond"], rows=4)
        assert rep["prediction_unchanged"] is True and rep["prediction_finite"] is True, ctx
        # negative control: changing an OBSERVED value must change the prediction (test is sensitive)
        base = predict_norm(model, inp, fwd.mask(16), 16, fwd, cfg_m["cond"])
        x2 = x.copy()
        x2[:, np.flatnonzero(fwd.mask(16))[3]] += 1.0
        pert = predict_norm(model, ArmInputs(x2, c, u, CPU), fwd.mask(16), 16, fwd, cfg_m["cond"])
        assert not np.array_equal(base, pert)
        if c is not None:
            c2 = c.copy()
            c2[:, 2, np.searchsorted(u, np.flatnonzero(fwd.mask(16))[3])] += 1.0
            pert = predict_norm(model, ArmInputs(x, c2, u, CPU), fwd.mask(16), 16, fwd, cfg_m["cond"])
            assert not np.array_equal(base, pert), ctx


# ---------------------------------------------------------------------------- 3. weighted mean
def test_wmean_uniform_init_softmax_and_manual_sum():
    n = N_SYN
    model, info = build_arm_model("wmean", 16, _small_model_cfg(), n, 0, None)
    assert info["alpha_zero"] and info["ctx_proj_zero"]
    w = model.weights()
    assert torch.allclose(w, torch.full((8,), 0.125)) and abs(float(w.sum()) - 1) < 1e-6
    with torch.no_grad():
        model.alpha.copy_(torch.tensor([0.3, -1.0, 2.0, 0.0, 0.5, -0.2, 1.1, 0.7]))
    w = model.weights()
    assert torch.allclose(w, torch.softmax(model.alpha.detach(), 0)) and abs(float(w.sum()) - 1) < 1e-6
    assert bool((w > 0).all())
    ctx = torch.randn(4, 8, n)
    m = torch.as_tensor(_fwd().mask(32)).expand(4, n)
    agg = model.aggregate(ctx, m)
    manual = sum(float(w[i]) * torch.where(m, ctx[:, i], torch.zeros(())) for i in range(8))
    assert agg.shape == (4, n) and torch.allclose(agg, manual, atol=1e-6)
    assert torch.equal(agg[~m], torch.zeros(int((~m).sum())))
    st = weight_stats(model)
    assert abs(st["w_sum"] - 1) < 1e-5 and st["nonnegative"] and st["finite"] and len(st["logits"]) == 8
    assert abs(st["n_eff"] - 1.0 / float((w.double() ** 2).sum())) < 1e-9
    uni, uinfo = build_arm_model("uniform", 16, _small_model_cfg(), n, 0, None)
    assert uni.alpha is None and weight_stats(uni)["logits"] is None
    assert torch.equal(uni.weights(), torch.full((8,), 0.125))
    assert "alpha" not in dict(uni.named_parameters())


def test_wmean_logits_update_after_steps_uniform_fixed():
    n = N_SYN
    fwd = _fwd()
    torch.manual_seed(0)
    for ctx in ("wmean", "uniform"):
        model, _ = build_arm_model(ctx, 16, _small_model_cfg(), n, 0, None)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.0)
        x = torch.as_tensor(_smooth(16, n, 3))
        m = torch.as_tensor(fwd.mask(32)).expand(16, n)
        ctx_full = sparse_context(torch.randn(16, 8, n) + x[:, None, :], torch.arange(n), m, n)
        c = torch.zeros(16)
        grads = []
        for _ in range(4):
            loss = ((model(torch.where(m, x, torch.zeros(())), m, c, ctx_full) - x) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            if model.alpha is not None:
                grads.append(model.alpha.grad.detach().clone())
            opt.step()
        if ctx == "wmean":
            # update 1: zero-init head -> no gradient reaches W_ctx; update 2: W_ctx still 0 during backward
            # -> d loss / d alpha = 0 exactly for updates 1 and 2; non-zero from update 3 (MIN_UPDATES_ALPHA)
            assert torch.equal(grads[0], torch.zeros(8)) and torch.equal(grads[1], torch.zeros(8))
            assert bool((grads[2] != 0).any())
            assert bool((model.alpha.detach() != 0).any())
            assert abs(float(model.weights().sum()) - 1) < 1e-6
        else:
            assert torch.equal(model.weights(), torch.full((8,), 0.125))


# ---------------------------------------------------------------------------- 4. concat / capacity
def test_concat_slot_order_and_input_dims():
    n = N_SYN
    cfg_m = _small_model_cfg()
    dims = {}
    for ctx in ("none", "uniform", "wmean", "concat"):
        model, info = build_arm_model(ctx, 16, cfg_m, n, 0, None)
        dims[ctx] = info["input_dim"]
    assert dims == dict(none=3 * n, uniform=4 * n, wmean=4 * n, concat=11 * n)
    model, _ = build_arm_model("concat", 16, cfg_m, n, 0, None)
    ctx = torch.arange(2 * 8 * n, dtype=torch.float32).reshape(2, 8, n)
    m = torch.ones(2, n, dtype=torch.bool)
    flat = model.aggregate(ctx, m)
    assert flat.shape == (2, 8 * n)
    for j in range(8):
        assert torch.equal(flat[:, j * n:(j + 1) * n], ctx[:, j])        # slot j -> columns [jN, (j+1)N)
    raises(ValueError, model, torch.zeros(2, n), m, torch.zeros(2), torch.zeros(2, 7, n))
    raises(ValueError, model, torch.zeros(2, n), m, torch.zeros(2), None)
    b0, _ = build_arm_model("none", 16, cfg_m, n, 0, None)
    raises(ValueError, b0, torch.zeros(2, n), m, torch.zeros(2), ctx)
    # local and random concat: identical architecture, counts and initial state
    ref = reference_init(cfg_m, n, 42)
    a, ia = build_arm_model("concat", 16, cfg_m, n, 42, ref)
    r, ir = build_arm_model("concat", 16, cfg_m, n, 42, ref)
    assert ia["n_params"] == ir["n_params"] and ia["init_sha256"] == ir["init_sha256"]
    assert ia["base_init_sha256"] == state_sha256({f"base.{k}": v for k, v in ref.items()}, "base.")


def test_param_counts_and_capacity_matching():
    for n, h in ((N_SYN, 16), (N_SYN, 128), (612, 128), (612, 147), (612, 256)):
        cfg_m = dict(CFG["model"], hidden=h)
        assert count_parameters(build_model(cfg_m, n)) == p_param_count(n, h, 3, 32, 6)
        for ctx in ("uniform", "wmean", "concat"):
            m = SpatialP(build_model(cfg_m, n), ctx)
            assert count_parameters(m) == spatial_param_count(n, h, 3, 32, 6, ctx), (n, h, ctx)
    assert p_param_count(612, 128, 3, 32, 6) == 428_356
    assert spatial_param_count(612, 128, 3, 32, 6, "wmean") == 506_700
    assert spatial_param_count(612, 128, 3, 32, 6, "concat") == 1_055_044
    arms, rows = resolve_arms(CFG["arms"], CFG["model"], 612, CFG["capacity"], CFG["selection"]["strides"])
    by = {r["arm"]: r for r in rows}
    assert set(by) == {"SP-CAP-MEAN", "SP-CAP-CONCAT"}
    for r in rows:
        assert r["within_tolerance"] and abs(r["rel_mismatch"]) <= 0.02
        assert r["count"] == count_parameters(build_model(dict(CFG["model"], hidden=r["width"]), 612))
        for w in (r["width"] - 1, r["width"] + 1):                       # argmin over integer widths
            assert abs(p_param_count(612, w, 3, 32, 6) - r["target"]) >= abs(r["count"] - r["target"])
    assert by["SP-CAP-MEAN"]["target"] == 506_700 and by["SP-CAP-CONCAT"]["target"] == 1_055_044
    # tie -> smaller width (synthetic target exactly between two widths)
    c1, c2 = p_param_count(612, 140, 3, 32, 6), p_param_count(612, 141, 3, 32, 6)
    if (c1 + c2) % 2 == 0:
        assert match_width((c1 + c2) // 2, 612, CFG["model"], 128, 300, 0.02)["width"] == 140
    ida = {a["id"]: a for a in arms}
    assert ida["SP-B0"]["hidden"] == 128 and ida["SP-CONCAT-S16"]["hidden"] == 128
    assert ida["SP-CAP-MEAN"]["context"] == "none" and ida["SP-CAP-MEAN"]["hidden"] == by["SP-CAP-MEAN"]["width"]


# ---------------------------------------------------------------------------- 5. init / regression / DC
def test_zero_init_equals_center_p_and_linear_interp():
    n = N_SYN
    fwd = _fwd()
    cfg_m = _small_model_cfg()
    ref = reference_init(cfg_m, n, 42)
    x = torch.as_tensor(_smooth(5, n, 4))
    m = torch.as_tensor(fwd.mask(32)).expand(5, n)
    x_t = torch.where(m, x, torch.zeros(()))
    c = torch.full((5,), 0.3)
    b0, i0 = build_arm_model("none", 16, cfg_m, n, 42, ref)
    out0 = b0(x_t, m, c)
    assert torch.equal(out0, b0.base.interpolate(x_t, m))                # zero_init head: P(t=0) = LIN
    for ctx in ("uniform", "wmean", "concat"):
        mdl, inf = build_arm_model(ctx, 16, cfg_m, n, 42, ref)
        assert inf["base_init_sha256"] == i0["base_init_sha256"] and inf["ctx_proj_zero"]
        cc = sparse_context(torch.randn(5, 8, n), torch.arange(n), m, n)
        assert torch.equal(mdl(x_t, m, c, cc), out0), ctx
    # after a perturbation the spatial forward with ZERO context still equals the base forward exactly
    mdl, _ = build_arm_model("concat", 16, cfg_m, n, 42, ref)
    _perturb(mdl.base)
    assert torch.allclose(mdl(x_t, m, c, torch.zeros(5, 8, n)), mdl.base(x_t, m, c), atol=1e-6)


def test_spb0_reproduces_train_model():
    """SP-B0 trained by the Stage 1 loop == progressive train_model (same seed / plan), update by update."""
    n = N_SYN
    fwd = _fwd()
    cfg_m = _small_model_cfg(32)
    tr = dict(batch_size=16, epochs=2, lr=1e-3, weight_decay=0.0, grad_clip=1.0, loss="full_mse",
              save_epochs=[1, 2], state_mode="teacher_forced")
    xtr, xva = _smooth(40, n, 5), _smooth(10, n, 6)
    ref = reference_init(cfg_m, n, 42)
    seed_everything(42)
    a = build_model(cfg_m, n)
    assert state_sha256(a.state_dict()) == state_sha256(ref)
    res_a = train_model(a, xtr, xva, fwd, dict(tr), cfg_m["cond"], TMP / "tm", CPU, 7, {}, LOG)
    b, _ = build_arm_model("none", 32, cfg_m, n, 42, ref)
    tb = [int(k) for k in fwd.schedule.budgets if int(k) < n]
    assert tb == [int(k) for k in res_a["train_budgets"]]
    plan = make_plan(len(xtr), 16, 2, tb, 7)
    masks = {k: fwd.mask(k) for k in tb}
    u, _ = union_index(masks)
    res_b = train_arm(b, "SP-B0", ArmInputs(xtr, None, u, CPU), ArmInputs(xva, None, u, CPU), plan, fwd, tr,
                      cfg_m["cond"], [16, 32], masks, TMP / "ck_b0", lambda mm, e: None, LOG)
    sha_a = [h["batch_order_sha256"] for h in res_a["history"]]
    assert sha_a == plan.epoch_sha256 == [h["batch_order_sha256"] for h in res_b["history"]]
    assert res_b["plan_consumed_ok"] and res_b["updates"] == plan.n_updates
    assert res_b["consumed_plan_sha256"] == plan.sha256
    sa, sb = a.state_dict(), b.base.state_dict()
    assert list(sa) == list(sb)
    for k in sa:
        assert torch.equal(sa[k], sb[k]), k
    for ha, hb in zip(res_a["history"], res_b["history"]):
        assert ha["train_loss"] == hb["train_loss_norm"]


def test_plan_shared_deterministic():
    p1 = make_plan(50, 16, 3, [128, 64, 32, 16], 42)
    p2 = make_plan(50, 16, 3, [128, 64, 32, 16], 42)
    p3 = make_plan(50, 16, 3, [128, 64, 32, 16], 43)
    assert p1.sha256 == p2.sha256 and p1.sha256 != p3.sha256
    assert p1.n_updates == 3 * (50 // 16)
    for e1, e2 in zip(p1.epochs, p2.epochs):
        for (r1, j1), (r2, j2) in zip(e1, e2):
            assert np.array_equal(r1, r2) and np.array_equal(j1, j2)
            assert len(set(r1.tolist())) == len(r1) and j1.max() < 4
    p4 = make_plan(50, 16, 3, [128, 64, 32, 16], 42, max_batches=1)
    assert p4.n_updates == 3 and p4.sha256 != p1.sha256
    assert make_plan(10, 16, 1, [16], 0).n_updates == 1                # M < bs -> one (partial) batch


def test_eval_dc_exact_full_budget_identity_and_units():
    n = N_SYN
    fwd = _fwd()
    model, _ = build_arm_model("wmean", 16, _small_model_cfg(), n, 0, None)
    _perturb(model)
    xv = (0.02 + 0.3 * _smooth(8, n, 7)).astype(np.float64)              # "V"
    mean, std = 0.01, 0.25
    xn = ((xv - mean) / std).astype(np.float32)
    masks = {k: fwd.mask(k) for k in fwd.schedule.budgets}
    u = np.flatnonzero(masks[128])
    ctx = np.random.default_rng(8).normal(size=(8, 8, u.size)).astype(np.float32)
    inp = ArmInputs(xn, ctx, u, CPU)
    rows, sq, xhs = evaluate(model, inp, xv, 4, ["scan_forward", "scan_backward"], [16, 32], masks, fwd,
                             CFG["model"]["cond"], mean, std, batch=3)
    for k in (16, 32):
        m = masks[k]
        assert np.array_equal(xhs[k][:, m], xv[:, m])                     # exact V copy (hard DC)
        raw = mean + std * predict_norm(model, inp, m, k, fwd, CFG["model"]["cond"])
        assert np.allclose(xhs[k][:, ~m], raw[:, ~m])
        assert np.allclose(sq[k], ((raw[:, ~m] - xv[:, ~m]) ** 2).sum(1))
    strata = {(r["K"], r["stratum"]) for r in rows}
    assert (16, "all") in strata and (16, "segment=scan_forward") in strata and (32, "segment=scan_backward") in strata
    assert all(r["observed_exact"] for r in rows)
    # K = N: hard DC reproduces the input exactly; missing metrics are N/A (NaN), never 0
    mfull = np.ones(n, bool)
    xh = dc_v(np.zeros_like(xv), xv, mfull, mean, std)
    assert np.array_equal(xh, xv)
    met = center_metrics(xh, xv, mfull)
    assert met["n_missing_entries"] == 0 and np.isnan(met["missing_rmse"])


# ---------------------------------------------------------------------------- 7. comparisons / bootstrap
def test_comparisons_cover_prespecified_questions():
    arms, _ = resolve_arms(CFG["arms"], CFG["model"], 612, CFG["capacity"], CFG["selection"]["strides"])
    pairs = {(a, r) for a, r, _ in comparisons(arms)}
    need = {("SP-WMEAN-S1", "SP-B0"), ("SP-CONCAT-S1", "SP-B0"), ("SP-UNIFORM-S1", "SP-B0"),
            ("SP-WMEAN-S1", "SP-CAP-MEAN"), ("SP-CONCAT-S1", "SP-CAP-CONCAT"), ("SP-UNIFORM-S1", "SP-CAP-MEAN"),
            ("SP-WMEAN-S1", "SP-UNIFORM-S1"), ("SP-CONCAT-S1", "SP-WMEAN-S1"), ("SP-CONCAT-S4", "SP-WMEAN-S4"),
            ("SP-CONCAT-S16", "SP-WMEAN-S16"), ("SP-WMEAN-S4", "SP-WMEAN-S1"), ("SP-WMEAN-S16", "SP-WMEAN-S1"),
            ("SP-CONCAT-S16", "SP-CONCAT-S4"), ("SP-CONCAT-S1", "SP-RAND-CONCAT"),
            ("SP-CONCAT-S16", "SP-RAND-CONCAT"), ("SP-CAP-MEAN", "SP-B0"), ("SP-CAP-CONCAT", "SP-B0"),
            ("SP-B0", "LIN")}
    assert need <= pairs, sorted(need - pairs)
    assert all(a != r for a, r in pairs)
    assert not any(a == "SP-RAND-CONCAT" and r.startswith("SP-CAP") for a, r in pairs)


def test_paired_rows_match_definition_and_bootstrap():
    rng = np.random.default_rng(0)
    S, G, n = 2, 12, 160
    masks = {16: _fwd().mask(16), 32: _fwd().mask(32)}
    per_wave = {}
    for arm, sc in (("A", 1.0), ("B", 1.3)):
        for k in (16, 32):
            per_wave[(arm, k)] = sc * rng.uniform(0.5, 1.5, size=S * G) * (n - k)
    blk = np.repeat(np.arange(4), 3)
    rows = paired_rows(per_wave, [("A", "B", "q")], G, S, blk, [16, 32], [16, 32], n, masks, 42, 300)
    prim = next(r for r in rows if r["K"] == "primary")
    k16 = next(r for r in rows if r["K"] == 16)
    rm = lambda a, k: np.sqrt(per_wave[(a, k)].sum() / (S * G * (n - k)))  # noqa: E731
    assert abs(k16["rmse_arm_V"] - rm("A", 16)) < 1e-12 and abs(k16["rmse_ref_V"] - rm("B", 16)) < 1e-12
    exp = np.mean([rm("A", k) - rm("B", k) for k in (16, 32)])
    assert abs(prim["delta_rmse_V"] - exp) < 1e-12 and prim["delta_rmse_V"] < 0
    sa = np.stack([per_wave[("A", k)].reshape(S, G).sum(0) for k in (16, 32)])
    sr = np.stack([per_wave[("B", k)].reshape(S, G).sum(0) for k in (16, 32)])
    ne = np.stack([np.full(G, S * (n - k), float) for k in (16, 32)])
    bt = block_bootstrap_rmse(sa, sr, ne, blk, 42, 300)
    assert abs(prim["ci95_lo_mV"] - bt["ci_lo"] * 1e3) < 1e-9 and prim["n_val_blocks"] == 4
    # missing arm -> no row (never imputed)
    assert paired_rows(per_wave, [("A", "C", "q")], G, S, blk, [16, 32], [16, 32], n, masks, 42, 10) == []


def test_primary_table_keeps_failed_and_baselines():
    arms, _ = resolve_arms(CFG["arms"], CFG["model"], 612, CFG["capacity"], CFG["selection"]["strides"])
    rows = []
    for nm, v in (("SP-B0", 0.010), ("SP-WMEAN-S1", 0.008), ("LIN", 0.020), ("PCHIP", 0.021)):
        for k in (16, 32, 64, 128):
            rows.append(dict(arm=nm, split="val", stratum="all", K=k, missing_rmse=v,
                             epoch=(100 if nm.startswith("SP") else "")))
    rows.append(dict(arm="SP-B0", split="val", stratum="all", K=16, missing_rmse=9.9, epoch=50))   # other epoch
    status = {a["id"]: "not_run" for a in arms}
    status.update({"SP-B0": "complete", "SP-WMEAN-S1": "complete", "SP-CONCAT-S1": "failed"})
    t = primary_table(rows, arms, status, [16, 32], [16, 32, 64, 128], 100)
    by = {r["arm"]: r for r in t}
    assert set(by) == {a["id"] for a in arms} | set(BASELINES)
    assert abs(by["SP-B0"]["primary_rmse_mV"] - 10.0) < 1e-9                # epoch-50 row ignored
    assert by["SP-CONCAT-S1"]["status"] == "failed" and by["SP-CONCAT-S1"]["primary_rmse_mV"] is None
    assert by["SP-WMEAN-S1"]["rank"] == 1 and abs(by["SP-WMEAN-S1"]["rel_gain_vs_SP-B0"] - 0.2) < 1e-9
    assert by["LIN"]["status"] == "baseline" and "rank" not in by["SP-CONCAT-S1"]


# ---------------------------------------------------------------------------- 6/7. CLI (synthetic)
def _test_arms(stride_map: dict) -> list[dict]:
    """The configured 11-arm design on a small synthetic grid: local strides remapped (e.g. 4 -> 2,
    16 -> 3; ids renamed accordingly, -S4 -> -S2); arms whose stride maps to None are dropped.
    The capacity targets (match:SP-WMEAN-S1 / match:SP-CONCAT-S1) are unchanged."""
    out = []
    for a in CFG["arms"]:
        a = dict(a)
        if a.get("source") == "local":
            s_new = stride_map[int(a["stride"])]
            if s_new is None:
                continue
            a["id"] = a["id"].replace(f"-S{a['stride']}", f"-S{s_new}")
            a["stride"] = s_new
        out.append(a)
    return out


TEST_ARMS = _test_arms({1: 1, 4: 2, 16: 3})
SYN_SETS = ["selection.strides=[1,2,3]", f"arms={json.dumps(TEST_ARMS)}", "selection.random.min_chebyshev=8",
            "selection.targets.train=24", "selection.targets.val=12", "selection.example_centers=2",
            "bootstrap.block_size=16", "bootstrap.draws=50", "train.device=cpu", "train.batch_size=16",
            "train.eval_batch=64"]


def test_test_arms_mapping():
    ids = [a["id"] for a in TEST_ARMS]
    assert len(ids) == 11 and len(set(ids)) == 11
    assert {"SP-WMEAN-S2", "SP-WMEAN-S3", "SP-CONCAT-S2", "SP-CONCAT-S3", "SP-UNIFORM-S1"} <= set(ids)
    assert not any(i.endswith(("-S4", "-S16")) for i in ids)
    assert all(int(a["stride"]) in (1, 2, 3) for a in TEST_ARMS if a["source"] == "local")


def _cli(*extra, rid=None, out, raw, expect=0, sets=SYN_SETS):
    base = [sys.executable, CLI, "--set", f"stage0.run_dir={stage0_run()}", "--set", f"run.output={out}",
            "--set", f"run.raw_output={raw}"]
    for s in sets:
        base += ["--set", s]
    args = base + list(extra) + (["--run-id", rid] if rid else [])
    r = subprocess.run(args, capture_output=True, text=True, cwd=REPO)
    assert r.returncode == expect, f"rc={r.returncode}\n" + r.stdout[-3000:] + r.stderr[-4000:]
    return r


def _csv(p):
    return list(csv.DictReader(open(p)))


_E2E: dict = {}


def _e2e():
    """One complete synthetic smoke run, built in stages: prepare -> train 2 arms (partial) -> resume rest.
    Built once; a setup failure is re-reported (not retried) by every dependent test."""
    if "error" in _E2E:
        raise AssertionError(f"shared synthetic e2e run failed earlier: {_E2E['error']}")
    if "dir" not in _E2E:
        try:
            _e2e_build()
        except Exception as e:  # noqa: BLE001
            _E2E["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            raise
    return _E2E["dir"]


def _e2e_build():
    out, raw = TMP / "e2e", TMP / "e2e_raw"
    _cli("--mode", "smoke", "--stage", "prepare", rid="r", out=out, raw=raw)
    d = out / "r"
    st = json.loads((d / "run_state.json").read_text())
    assert st["status"] == "partial" and st["completed"] == ["prepare"]
    _cli("--mode", "smoke", "--stage", "train", "--arms", "SP-B0,SP-WMEAN-S1", "--resume", str(d), out=out, raw=raw)
    st = json.loads((d / "run_state.json").read_text())
    assert st["status"] == "partial" and sorted(st["arms_done"]) == ["SP-B0", "SP-WMEAN-S1"]
    assert not (d / "checks.json").exists()
    _cli("--mode", "smoke", "--resume", str(d), out=out, raw=raw)
    _E2E.update(dir=d, raw=raw / "r", out=out, rawroot=raw)


def test_cli_e2e_complete_invariants_and_outputs():
    d = _e2e()
    ck = json.loads((d / "checks.json").read_text())
    assert ck["all_invariants_pass"] is True, ck.get("failed")
    assert ck["status"] == "complete" and ck["required_outputs_present"] and not ck["missing_outputs"]
    for k in ("same_plan_all_arms", "same_hidden_init_equal", "context_columns_zero_init",
              "concat_init_equal_local_random", "param_counts_match", "weights_valid", "wmean_logits_updated",
              "sparse_only", "hard_dc_exact", "metrics_finite", "split_context_disjoint", "random_controls_ok",
              "norm_train_only", "no_test_waveform_read", "masks_nested", "eval_masks_equal_forward"):
        assert ck[k] is True, k
    ms = _csv(d / "models" / "model_summary.csv")
    assert len(ms) == 11 and all(r["status"] == "complete" for r in ms)
    ids = [r["arm"] for r in ms]
    assert ids == [a["id"] for a in TEST_ARMS]
    plan = json.loads((d / "data" / "training_plan.json").read_text())
    for a in ids:
        s = json.loads((d / "models" / "arms" / f"{a}.json").read_text())
        assert s["consumed_plan_sha256"] == plan["sha256"] and s["updates"] == plan["n_updates"]
        assert s["milestones_done"] == [1, 2] and s["epochs"] == 2
    met = _csv(d / "eval" / "metrics.csv")
    assert {r["split"] for r in met} == {"train", "val"}                  # no test split anywhere
    assert all(np.isfinite(float(r["missing_rmse"])) for r in met if r["status"] in ("ok", "baseline"))
    pt = _csv(d / "eval" / "primary_ranking.csv")
    assert {r["arm"] for r in pt} == set(ids) | set(BASELINES)
    paired = _csv(d / "eval" / "paired_summary.csv")
    assert any(r["arm"] == "SP-CONCAT-S1" and r["reference"] == "SP-RAND-CONCAT" for r in paired)
    w = _csv(d / "training" / "weights.csv")
    assert any(r["arm"] == "SP-WMEAN-S1" for r in w) and any(r["arm"] == "SP-UNIFORM-S1" for r in w)
    assert "SMOKE" in (d / "summary.md").read_text()
    for f in ("01_geometry_stride", "02_learning_curves", "03_primary_rmse", "04_rmse_by_K", "05_stride_comparison",
              "06_weight_maps", "07_capacity_and_random_controls", "08_reconstruction_examples"):
        assert (d / "figures" / f"{f}.png").stat().st_size > 0


def test_cli_e2e_manifests_reverified_independently():
    """Item 1/2: re-derive geometry / split / random / F-B / normalization facts from the written outputs."""
    d = _e2e()
    ct = load_contract(stage0_run(), REPO)
    nx, ny = int(ct.info["nx"]), int(ct.info["ny"])
    flat = ct.labels.ravel()
    cen = _csv(d / "data" / "center_manifest.csv")
    with gzip.open(d / "data" / "context_manifest.csv.gz", "rt") as fp:
        ctx = list(csv.DictReader(fp))
    assert sum(r["split"] == "train" for r in cen) == 24 and sum(r["split"] == "val" for r in cen) == 12
    for sid in ct.segments:                                               # actual XY / distance per segment
        assert all(float(r[f"dist_nm_{sid}"]) > 0 for r in ctx[:50])
    assert all(r["segments"] == "+".join(ct.segments) for r in cen)       # one XY list for F and B
    e3 = eligible_center_mask(ct.labels, 3).ravel()
    inputs = {"train": set(), "val": set()}
    by_center: dict = {}
    for r in cen:
        b = int(r["block"])
        assert e3[b] and flat[b] == SPLIT_CODE[r["split"]] and b == int(r["row"]) * nx + int(r["col"])
        inputs[r["split"]].add(b)
    for r in ctx:
        c = cen[int(r["center_id"])]
        q, sp = int(r["q_block"]), c["split"]
        assert flat[q] == SPLIT_CODE[sp]                                  # label purity (same split, never test)
        assert 0 <= int(r["q_row"]) < ny and 0 <= int(r["q_col"]) < nx and q == int(r["q_row"]) * nx + int(r["q_col"])
        inputs[sp].add(q)
        by_center.setdefault((int(r["center_id"]), r["kind"]), []).append(r)
        if r["kind"] != "RAND":
            s = int(r["stride"])
            assert (int(r["dy"]), int(r["dx"])) == tuple(s * OFFSETS8[int(r["slot"])])
        else:
            assert int(r["chebyshev"]) >= 8
    assert not (inputs["train"] & inputs["val"])                          # disjoint input sets
    for (cid, kind), rs in by_center.items():
        assert sorted(int(r["slot"]) for r in rs) == list(range(8))
        if kind == "RAND":
            qs = [int(r["q_block"]) for r in rs]
            ring = {int(x["q_block"]) for k2 in ("S1", "S2", "S3") for x in by_center[(cid, k2)]}
            assert len(set(qs)) == 8 and not (set(qs) & ring) and int(cen[cid]["block"]) not in qs
    # arrays: F rows then B rows; values equal a direct (train/val-only) read; contexts at U only
    z = np.load(_E2E["raw"] / "data" / "val.npz")
    reader = BlockReader(ct.path, ct.info, ct.segments, ct.labels, (SPLIT_CODE["train"], SPLIT_CODE["val"]), 64,
                         "drop_position")
    vb = np.array([int(r["block"]) for r in cen if r["split"] == "val"])
    reader.ensure(vb)
    direct = np.concatenate([reader.get(s, vb) for s in ct.segments]).astype(np.float64)
    assert np.array_equal(z["x"], direct)
    masks = {int(r["K"]): np.array([int(i) for i in r["indices"].split()]) for r in _csv(d / "data" / "masks.csv")}
    assert z["ctx_S1"].shape == (2 * 12, 8, len(masks[max(masks)]))
    s1 = np.array([[int(x["q_block"]) for x in sorted(by_center[(cid, "S1")], key=lambda x: int(x["slot"]))]
                   for cid in range(len(cen)) if cen[cid]["split"] == "val"])
    reader.ensure(s1.ravel())
    assert np.array_equal(z["ctx_S1"][:12], reader.get(ct.segments[0], s1)[..., masks[max(masks)]])
    reader.close()
    # normalization: train-only scalar stats
    zt = np.load(_E2E["raw"] / "data" / "train.npz")
    nj = json.loads((d / "data" / "normalization.json").read_text())
    ref = AffineNorm.fit(zt["x"])
    assert abs(nj["mean"] - ref.mean) < 1e-12 and abs(nj["std"] - ref.std) < 1e-12
    assert nj["n_values"] == zt["x"].size
    both = AffineNorm.fit(np.concatenate([zt["x"], z["x"]]))
    assert (both.mean, both.std) != (ref.mean, ref.std)
    # masks.csv: exact K, nested
    ks = sorted(masks)
    for a, b in zip(ks, ks[1:]):
        assert set(masks[a]) <= set(masks[b])
    assert all(len(masks[k]) == k for k in ks)


def test_cli_partial_resume_refusal_and_rerun_identity():
    d = _e2e()
    out, raw = _E2E["out"], _E2E["rawroot"]
    # resume with a different config -> refused, nothing changed
    before = (d / "run_state.json").read_text()
    _cli("--mode", "smoke", "--resume", str(d), "--set", "train.lr=0.002", out=out, raw=raw, expect=4)
    _cli("--mode", "pilot", "--resume", str(d), out=out, raw=raw, expect=4)
    assert (d / "run_state.json").read_text() == before
    # resuming a complete run: arms are skipped, report regenerated, status stays complete
    _cli("--mode", "smoke", "--resume", str(d), "--stage", "train", out=out, raw=raw)
    st = json.loads((d / "run_state.json").read_text())
    assert sorted(st["arms_done"]) == sorted(a["id"] for a in TEST_ARMS)
    assert st["status"] == "complete" and "report" in st["completed"]      # nothing new -> report still valid
    # a fresh single-call run of the same config reproduces the staged run (same plan, data, metrics)
    _cli("--mode", "smoke", rid="r2", out=out, raw=raw)
    d2 = out / "r2"
    ca, cb = json.loads((d / "checks.json").read_text()), json.loads((d2 / "checks.json").read_text())
    assert cb["all_invariants_pass"] is True
    pa = json.loads((d / "data" / "training_plan.json").read_text())["sha256"]
    pb = json.loads((d2 / "data" / "training_plan.json").read_text())["sha256"]
    assert pa == pb and ca["status"] == cb["status"] == "complete"
    ra = {r["arm"]: r["primary_rmse_mV"] for r in _csv(d / "eval" / "primary_ranking.csv")}
    rb = {r["arm"]: r["primary_rmse_mV"] for r in _csv(d2 / "eval" / "primary_ranking.csv")}
    assert ra == rb
    # run ids are never reused
    _cli("--mode", "smoke", rid="r2", out=out, raw=raw, expect=1)


def test_cli_gate_verification():
    d = _e2e()
    r = subprocess.run([sys.executable, CLI, "--verify-gate", str(d)], capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 0, r.stdout + r.stderr
    assert json.loads(r.stdout)["valid"] is True
    # an incomplete run is not a gate
    out, raw = TMP / "gate", TMP / "gate_raw"
    _cli("--mode", "smoke", "--stage", "prepare", rid="p", out=out, raw=raw)
    r = subprocess.run([sys.executable, CLI, "--verify-gate", str(out / "p")], capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 4


def test_cli_config_error_creates_no_run():
    out, raw = TMP / "cfgerr", TMP / "cfgerr_raw"
    sets = [s for s in SYN_SETS if not s.startswith("arms=")]          # default arms use strides 4 / 16
    r = _cli("--mode", "smoke", "--stage", "prepare", rid="bad", out=out, raw=raw, sets=sets, expect=2)
    assert "stride 4 not prepared" in r.stderr
    assert not (out / "bad").exists() and not (raw / "bad").exists()
    r = _cli("--mode", "smoke", "--arms", "SP-NOPE", rid="bad2", out=out, raw=raw, expect=2)
    assert "unknown arm ids" in r.stderr and not (out / "bad2").exists()


def test_cli_blocker_on_shortfall_and_stage0_reuse():
    out, raw = TMP / "blk", TMP / "blk_raw"
    sets = [s for s in SYN_SETS if not s.startswith("selection.targets")] + [
        "selection.targets.train=100000", "selection.targets.val=12"]
    _cli("--mode", "smoke", "--stage", "prepare", rid="b", out=out, raw=raw, sets=sets, expect=3)
    el = json.loads((out / "b" / "data" / "eligibility_summary.json").read_text())
    assert "shortfall" in el["blocker"] and el["selection"]["shortfall"]["train"] > 0
    ck = json.loads((out / "b" / "checks.json").read_text())
    assert ck["all_invariants_pass"] is False and ck["selection_targets_met"] is False
    assert not (raw / "b" / "data" / "train.npz").exists()               # no arrays after a blocker
    # Stage 0 manifest reuse: strides within the Stage 0 radius and targets equal to its counts
    sets = [s for s in SYN_SETS if not s.startswith(("selection.targets", "selection.strides", "arms="))] + [
        "selection.strides=[1,2]", f"arms={json.dumps(_test_arms({1: 1, 4: 2, 16: None}))}",
        "selection.targets.train=16", "selection.targets.val=8"]
    _cli("--mode", "smoke", "--stage", "prepare", rid="reuse", out=out, raw=raw, sets=sets)
    el = json.loads((out / "reuse" / "data" / "eligibility_summary.json").read_text())
    ct = load_contract(stage0_run(), REPO)
    assert el["selection"]["method"] == "stage0_manifest_reused", el["selection"].get("stage0_reuse")
    cen = _csv(out / "reuse" / "data" / "center_manifest.csv")
    assert sorted(int(r["block"]) for r in cen) == sorted(ct.sel.block.tolist())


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
