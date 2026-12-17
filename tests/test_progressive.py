"""Invariant tests for the progressive track (synthetic inputs only; no real NHF needed).

Run:  python tests/test_progressive.py        (built-in runner; pytest not required)
  or  python -m pytest tests/test_progressive.py   (if pytest is installed)
All numbers here come from synthetic arrays / a synthetic NHF file, not from real data.
"""
from __future__ import annotations

import importlib.util
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.progressive import data as D  # noqa: E402
from src.progressive import evaluation as E  # noqa: E402
from src.progressive import forward as F  # noqa: E402
from src.progressive import objectives as O  # noqa: E402
from src.progressive import reverse as R  # noqa: E402
from src.progressive.features import ReferenceFitBatch  # noqa: E402
from src.progressive.model import build_model  # noqa: E402

N = 612
BUDGETS = [612, 306, 153, 128, 77, 64, 39, 32, 16]


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return True
    raise AssertionError(f"{fn.__name__} did not raise {exc.__name__}")


# ---------------------------------------------------------------- schedule
def test_explicit_schedule():
    s = F.make_schedule(N, 16, "explicit", explicit_budgets=BUDGETS)
    assert s.budgets == tuple(BUDGETS) and s.T == 8 and s.budgets[0] == N and s.k_min == 16
    assert np.allclose(s.t_norm(), np.arange(9) / 8)
    s2 = F.make_schedule(N, 16, "explicit", explicit_budgets=[612, 306, 306, 16])
    assert s2.budgets == (612, 306, 16) and s2.removed_duplicates == (306,) and s2.T == 2
    raises(ValueError, F.make_schedule, N, 16, "explicit", explicit_budgets=[306, 16])        # no full rate
    raises(ValueError, F.make_schedule, N, 16, "explicit", explicit_budgets=[612, 16, 32])    # not descending
    raises(ValueError, F.make_schedule, N, 16, "explicit", explicit_budgets=[612, 32])        # wrong k_min
    raises(ValueError, F.make_schedule, N, 0, "explicit", explicit_budgets=[612, 0])          # K_min > 0
    raises(TypeError, F.make_schedule, N, 16, "explicit", explicit_budgets=[612, 30.5, 16])


def test_parametric_schedules():
    for mode in ("exponential", "linear"):
        for steps in (1, 3, 8, 50, 700):
            s = F.make_schedule(N, 16, mode, steps=steps)
            b = np.array(s.budgets)
            assert b[0] == N and b[-1] == 16 and np.all(np.diff(b) < 0), (mode, steps, b)
            assert len(b) == len(set(b)) and s.T == len(b) - 1
    s = F.make_schedule(N, 600, "exponential", steps=50)  # forces many duplicates
    assert len(s.removed_duplicates) > 0 and s.budgets[0] == N and s.budgets[-1] == 600
    assert F.make_schedule(16, 16, "linear", steps=3).budgets == (16,)


# ---------------------------------------------------------------- masks
def test_nested_uniform_order():
    for n in (2, 3, 5, 17, 64, 612):
        o = F.make_priority(n, "nested_uniform", include_endpoints=True)
        assert sorted(o.tolist()) == list(range(n))
        assert o[0] == 0 and o[1] == n - 1
        o2 = F.make_priority(n, "nested_uniform", include_endpoints=False)
        assert sorted(o2.tolist()) == list(range(n))
    o = F.make_priority(N, "nested_uniform")
    assert o[:4].tolist() == [0, 611, 305, 458]   # midpoint of (0,611); then (305,611) longer than (0,305)
    o9 = F.make_priority(9, "nested_uniform")
    assert o9.tolist()[:5] == [0, 8, 4, 2, 6]      # equal intervals -> leftmost first
    m = F.mask_at_budget(N, 16, "nested_uniform", o)
    gaps = np.diff(np.flatnonzero(m))
    assert gaps.max() <= 2 * gaps.min() + 2, gaps   # near uniform


def test_masks_exact_binary_nested():
    for pat in F.ALL_PATTERNS:
        o = F.make_priority(N, pat, seed=3)
        ms = []
        for k in range(N, 0, -1):
            m = F.mask_at_budget(N, k, pat, o)
            assert m.dtype == np.bool_ and m.shape == (N,) and int(m.sum()) == k
            idx = np.flatnonzero(m)
            assert idx.min() >= 0 and idx.max() < N
            if k >= 2:
                assert m[0] and m[-1]
            ms.append(m)
        assert ms[0].all()                                  # t=0 identity mask
        if pat in F.NESTED_PATTERNS:
            assert F.is_nested_sequence(ms), pat
    ind = [F.mask_at_budget(N, k, "independent_uniform") for k in BUDGETS]
    assert not F.is_nested_sequence(ind)                    # independent is NOT nested
    a = F.make_priority(N, "nested_random", seed=1)
    assert np.array_equal(a, F.make_priority(N, "nested_random", seed=1))
    assert not np.array_equal(a, F.make_priority(N, "nested_random", seed=2))
    raises(ValueError, F.mask_at_budget, N, 0, "nested_uniform", F.make_priority(N, "nested_uniform"))
    raises(ValueError, F.mask_at_budget, N, N + 1, "independent_uniform")


def test_forward_process_noise_off_and_degrade():
    sched = F.make_schedule(N, 16, "explicit", explicit_budgets=BUDGETS)
    raises(NotImplementedError, F.ForwardProcess, sched, "nested_uniform", noise_std=0.1)
    fwd = F.ForwardProcess(sched, "nested_uniform")
    assert fwd.nested and fwd.schedule_masks().shape == (9, N)
    x = np.random.default_rng(0).standard_normal((3, N)).astype(np.float32)
    x[:, 0] = 0.0                      # a genuinely measured zero at an observed index
    m = fwd.mask(16)
    xt = F.degrade(x, m)
    assert xt.dtype == x.dtype and np.array_equal(xt[:, m], x[:, m]) and np.all(xt[:, ~m] == 0)
    assert m[0]                         # measured zero is distinguishable only via the mask
    xt_t = F.degrade(torch.as_tensor(x), torch.as_tensor(m))
    assert torch.equal(xt_t, torch.as_tensor(xt))


def test_budget_code_and_paths():
    c = F.budget_code(np.array(BUDGETS), N, 16, "log_budget")
    assert c[0] == 0 and np.isclose(c[-1], 1) and np.all(np.diff(c) > 0)
    assert np.all(F.budget_code(np.array(BUDGETS), N, 16, "none") == 0)
    assert F.reverse_budget_path(BUDGETS, 16, "all") == [16, 32, 39, 64, 77, 128, 153, 306, 612]
    assert F.reverse_budget_path(BUDGETS, 16, 2) == [16, 77, 612]
    assert F.reverse_budget_path(BUDGETS, 16, 4) == [16, 39, 77, 153, 612]
    assert F.reverse_budget_path(BUDGETS, 24, "all")[:3] == [24, 32, 39]     # held-out start budget
    assert F.reverse_budget_path(BUDGETS, 128, "all") == [128, 153, 306, 612]
    raises(F.UnrealizableNFE, F.reverse_budget_path, BUDGETS, 128, 4)
    assert F.reverse_budget_path(BUDGETS, 612, "all") == [612]
    raises(F.UnrealizableNFE, F.reverse_budget_path, BUDGETS, 612, 2)


# ---------------------------------------------------------------- reverse
def _setup(k=16, pattern="nested_uniform", b=4, seed=0):
    sched = F.make_schedule(N, 16, "explicit", explicit_budgets=BUDGETS)
    fwd = F.ForwardProcess(sched, pattern)
    x0 = torch.as_tensor(np.random.default_rng(seed).standard_normal((b, N)).astype(np.float32))
    m = torch.as_tensor(fwd.mask(k))
    return fwd, x0, m, F.degrade(x0, m)


def _path(fwd, k, steps="all"):
    return [(kk, torch.as_tensor(fwd.mask(kk))) for kk in F.reverse_budget_path(fwd.schedule.budgets, k, steps)]


def test_oracle_exact_recovery():
    fwd, x0, m, y = _setup()
    oracle = lambda z, mm, k: x0.clone()  # noqa: E731
    assert torch.equal(R.direct(oracle, y, m, 16).x_hat, x0)
    for steps in (2, 4, "all"):
        assert torch.equal(R.cold(oracle, y, m, _path(fwd, 16, steps)).x_hat, x0)
        assert torch.equal(R.refresh(oracle, y, m, _path(fwd, 16, steps)).x_hat, x0)


def test_observed_values_preserved_every_step():
    fwd, x0, m, y = _setup(k=32)
    gen = torch.Generator().manual_seed(0)
    adversary = lambda z, mm, k: 100 * torch.randn(z.shape, generator=gen)  # noqa: E731
    for alg in (R.cold, R.refresh):
        res = alg(adversary, y, m, _path(fwd, 32), return_trajectory=True)
        assert res.nfe == len(res.trajectory) == 7
        for st in res.trajectory:
            assert torch.equal(st["z_s"][:, m], x0[:, m])           # exact copy each step
            m_s = torch.as_tensor(fwd.mask(st["k_s"]))
            assert torch.all(st["z_s"][:, ~m_s] == 0)                # inactive positions stay placeholders
        assert torch.equal(res.x_hat[:, m], x0[:, m])
    d = R.direct(adversary, y, m, 32)
    assert torch.equal(d.x_hat[:, m], x0[:, m]) and d.nfe == 1


def test_cold_freezes_refresh_updates():
    fwd, x0, m, y = _setup(k=16)
    calls = {"n": 0}

    def drifting(z, mm, k):  # prediction changes with every call
        calls["n"] += 1
        return torch.full_like(z, float(calls["n"]))

    path = _path(fwd, 16)
    rc = R.cold(drifting, y, m, path, return_trajectory=True)
    first_new = torch.as_tensor(fwd.mask(32)) & ~m
    assert torch.all(rc.x_hat[:, first_new] == 1.0)         # filled at step 1, frozen afterwards
    calls["n"] = 0
    rr = R.refresh(drifting, y, m, path)
    assert torch.all(rr.x_hat[:, ~m] == float(len(path) - 1))  # all re-predicted at the last step


def test_cold_equals_literal_formula_on_nested():
    fwd, x0, m, y = _setup(k=16)
    z = y.clone()
    gen = torch.Generator().manual_seed(1)
    for (k_t, m_t), (k_s, m_s) in zip(_path(fwd, 16)[:-1], _path(fwd, 16)[1:]):
        pred = torch.randn(z.shape, generator=gen, dtype=torch.float64)
        zz = z.double()
        lit = R.cold_literal_step(zz, pred, m_t, m_s)
        impl = torch.where(m_s & ~m_t, pred, zz)
        assert torch.allclose(lit, impl, atol=1e-12)
        z = R.hard_dc(impl.float(), y, m)


def test_reverse_rejects_invalid_paths():
    fwd, x0, m, y = _setup(k=16)
    oracle = lambda z, mm, k: x0.clone()  # noqa: E731
    # non-nested (independent uniform) path
    ind = [(k, torch.as_tensor(F.mask_at_budget(N, k, "independent_uniform")))
           for k in F.reverse_budget_path(BUDGETS, 16, "all")]
    m_ind = ind[0][1]
    raises(ValueError, R.cold, oracle, F.degrade(x0, m_ind), m_ind, ind)
    raises(ValueError, R.refresh, oracle, F.degrade(x0, m_ind), m_ind, ind)   # m_obs not subset of m_s
    # start mask differs from the actual observation
    raises(ValueError, R.cold, oracle, y, m, _path(fwd, 32))
    # path not ending at full rate
    raises(ValueError, R.cold, oracle, y, m, _path(fwd, 16)[:-1])
    # y_obs not zero-filled
    raises(ValueError, R.direct, oracle, y + 1.0, m, 16)


def test_full_rate_identity():
    fwd, x0, m, y = _setup(k=N)
    boom = lambda z, mm, k: (_ for _ in ()).throw(RuntimeError("should not be called"))  # noqa: E731
    r = R.direct(boom, y, m, N)
    assert torch.equal(r.x_hat, x0) and r.nfe == 0
    p = _path(fwd, N)
    assert len(p) == 1
    rc = R.cold(boom, y, m, p)
    assert torch.equal(rc.x_hat, x0) and rc.nfe == 0


# ---------------------------------------------------------------- objectives / model
def test_objectives():
    x0 = torch.randn(3, N)
    pred = x0 + 1.0
    m = torch.zeros(3, N, dtype=torch.bool)
    m[:, :100] = True
    full = torch.ones(3, N, dtype=torch.bool)
    assert torch.isclose(O.full_mse(pred, x0, m), torch.tensor(1.0))
    assert torch.isclose(O.missing_mse(pred, x0, m), torch.tensor(1.0))
    p = pred.clone().requires_grad_(True)
    loss = O.missing_mse(p, x0, full)          # K = N: safe, zero, keeps graph
    assert float(loss.detach()) == 0.0 and loss.requires_grad
    pred2 = x0.clone()
    pred2[:, 300:] += 2.0
    m_s = torch.zeros(3, N, dtype=torch.bool)
    m_s[:, :200] = True
    assert float(O.incremental_mse(pred2, x0, m, m_s)) == 0.0   # error outside m_s ignored


def test_model_shapes_and_missing_vs_zero():
    torch.manual_seed(0)
    model = build_model(dict(name="mlp", hidden=32, depth=2, cond="log_budget"), N).eval()
    x = torch.zeros(2, N)
    m_obs_zero = torch.zeros(2, N, dtype=torch.bool)
    m_obs_zero[:, ::10] = True
    m_none = torch.zeros(2, N, dtype=torch.bool)
    c = torch.zeros(2)
    with torch.no_grad():
        a = model(x, m_obs_zero, c)
        b = model(x, m_none, c)
    assert a.shape == (2, N) and not torch.allclose(a, b)   # same zeros, different masks -> different input


# ---------------------------------------------------------------- data / calibration / split
def test_synthetic_nhf_calibration_and_split():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "synthetic.nhf"
        truth = D.write_synthetic_nhf(p, nx=16, ny=12, n=64, sentinel_blocks=[5])
        info = D.inspect_nhf(p)
        assert info["n_samples"] == 64 and info["nx"] == 16 and info["ny"] == 12
        cal = info["segments"]["scan_forward"]["calibration"]
        assert cal["phys_lo"] == -5.0 and cal["phys_hi"] == 5.0 and cal["unit"] == "volt (V)"
        c = D.Calibration(-32767, 32767, -5, 5, "volt (V)")
        assert np.allclose(c.apply(np.array([-32767, 0, 32767])), [-5, 0, 5])
        raises(ValueError, c.apply, np.array([-32768]))         # sentinel not clipped
        fb = D.fb_offset_check(p, info)
        assert fb["available"] and fb["p99_pitch"] < 0.01
        cfg = dict(root=tmp, files=["synthetic.nhf"], segments=list(D.SEGMENT_IDS), max_waveforms=10_000,
                   out_of_range="drop_position",
                   split=dict(mode="spatial_block", block_size=4, buffer=1, fractions=[0.5, 0.25, 0.25]))
        ws = D.load_nhf_waveforms(cfg, seed=0)
        assert ws.x.dtype == np.float32 and ws.x.shape[1] == 64
        lab, _ = D.spatial_block_labels(12, 16, 4, [0.5, 0.25, 0.25], 1, 0)
        assert lab.ravel()[5] >= 0                                # block 5 is eligible (not buffer) ...
        assert 5 not in ws.block.tolist()                         # ... but dropped (both segments)
        assert ws.report["dropped_out_of_range"]["synthetic.nhf"]["positions"] == 1
        # values equal calibrated raw blocks
        j = int(np.flatnonzero(ws.segment == "scan_backward")[0])
        raw = truth["raw"]["scan_backward"][ws.block[j]].astype(np.float64)
        assert np.allclose(ws.x[j], raw * 5 / 32767, atol=1e-6)
        integ = D.check_split_integrity(ws)
        assert integ["groups_in_multiple_splits"] == 0
        for g in np.unique(ws.group):                             # F/B of a position: same split, both present
            sel = ws.group == g
            assert sel.sum() == 2 and len(set(ws.split[sel])) == 1
        cfg_err = dict(cfg, out_of_range="error")
        raises(ValueError, D.load_nhf_waveforms, cfg_err, 0)
        # F/B offset beyond the allowed buffer -> refuse to pair
        p2 = Path(tmp) / "shifted.nhf"
        D.write_synthetic_nhf(p2, nx=16, ny=12, n=64, fb_offset_um=0.2)
        raises(ValueError, D.load_nhf_waveforms, dict(cfg, files=["shifted.nhf"]), 0)


def test_spatial_labels_buffer():
    lab, blocks = D.spatial_block_labels(64, 64, 16, [0.5, 0.25, 0.25], 2, seed=0)
    assert set(np.unique(lab)) <= {-1, 0, 1, 2}
    assert {b["split"] for b in blocks} == set(D.SPLITS)
    for dy in range(-2, 3):        # no two different-split positions within the buffer distance
        for dx in range(-2, 3):
            a = lab[max(0, dy):64 + min(0, dy), max(0, dx):64 + min(0, dx)]
            b = lab[max(0, -dy):64 + min(0, -dy), max(0, -dx):64 + min(0, -dx)]
            ok = (a >= 0) & (b >= 0)
            assert np.all(a[ok] == b[ok])


def test_train_only_normalization():
    cfg = dict(max_waveforms=800, segments=list(D.SEGMENT_IDS), synthetic=dict(grid=24, n=128, seed=0, block_size=6, buffer=1),
               split=dict(fractions=[0.6, 0.2, 0.2]))
    ws = D.synthetic_waveform_set(cfg, seed=0)
    norm = D.AffineNorm.fit(ws.x[ws.idx("train")])
    ws.x[ws.idx("test")] += 1000.0                                 # test change must not affect stats
    norm2 = D.AffineNorm.fit(ws.x[ws.idx("train")])
    assert norm.mean == norm2.mean and norm.std == norm2.std
    z = norm.apply(ws.x[:3].astype(np.float64))
    assert np.allclose(norm.invert(z), ws.x[:3])


# ---------------------------------------------------------------- evaluation / features
def test_interpolation_and_metrics():
    n = 50
    m = F.mask_at_budget(n, 6, "nested_uniform", F.make_priority(n, "nested_uniform"))
    x = np.tile(np.linspace(-1, 2, n), (2, 1))                     # linear signal -> exact
    for name, fn in E.INTERPOLATORS.items():
        xh = fn(x * m, m)
        assert np.allclose(xh, x), name
    raises(ValueError, E.interp_linear, x, F.mask_at_budget(n, 1, "independent_uniform"))
    m2 = np.zeros(n, dtype=bool)
    m2[[10, 20, 30]] = True                                        # no endpoints -> nearest hold
    xh = E.interp_linear(x * m2, m2)
    assert np.allclose(xh[:, :10], x[:, [10]]) and np.allclose(xh[:, 31:], x[:, [30]])
    met = E.waveform_metrics(x + 0.5, x, np.ones(n, dtype=bool))
    assert np.all(np.isnan(met["rmse_missing"]))                   # K = N -> N/A
    met = E.waveform_metrics(E.apply_dc_np(x + 0.5, x, m), x, m)
    assert np.all(met["obs_max_abs"] == 0) and np.allclose(met["rmse_missing"], 0.5)


def _load07():
    path = REPO / "datasets" / "scripts" / "07_waveform_decomposition.py"
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("decomposition07", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_reference_fit_matches_step07():
    mod = _load07()
    if mod is None:
        print("  SKIP: 07 script not found")
        return
    rng = np.random.default_rng(0)
    n = 612
    f = 300 * D.synthetic_template(n)
    x = np.stack([a * np.roll(f, s) + b + rng.normal(0, 3, n)
                  for a, s, b in zip(rng.uniform(0.2, 1.5, 40), rng.integers(-30, 30, 40), rng.normal(0, 50, 40))])
    x[0] = 7.0                                                     # constant waveform edge case
    batch = ReferenceFitBatch(f, 40).fit(x)
    ref = mod.ReferenceFit(f, 40)
    for i in range(len(x)):
        info = ref.fit(x[i])[0]
        assert batch["shift"][i] == info["shift_samples"], i
        assert np.isclose(batch["a"][i], info["amplitude_scale"], rtol=1e-9, atol=1e-9)
        assert np.isclose(batch["b_nm"][i], info["intercept_equivalent_nm"], rtol=1e-9, atol=1e-7)
        assert np.isclose(batch["rmse_nm"][i], info["rmse_shifted_nm"], rtol=1e-9, atol=1e-9)


# ---------------------------------------------------------------- tiny train/eval smoke
def test_tiny_train_eval_smoke():
    from src.progressive.train import make_predict_fn, train_model

    import logging
    cfg = dict(max_waveforms=600, segments=list(D.SEGMENT_IDS), synthetic=dict(grid=20, n=96, seed=0, block_size=5, buffer=1),
               split=dict(fractions=[0.6, 0.2, 0.2]))
    ws = D.synthetic_waveform_set(cfg, seed=0)
    norm = D.AffineNorm.fit(ws.x[ws.idx("train")])
    fwd = F.build_forward(dict(k_min=8, schedule="explicit", budgets=[96, 48, 24, 16, 8]), 96)
    torch.manual_seed(0)
    model = build_model(dict(name="mlp", hidden=32, depth=1), 96)
    with tempfile.TemporaryDirectory() as tmp:
        info = train_model(model, norm.apply(ws.x[ws.idx("train")]).astype(np.float32),
                           norm.apply(ws.x[ws.idx("val")]).astype(np.float32), fwd,
                           dict(batch_size=32, epochs=2, lr=1e-3, loss="incremental", max_batches_per_epoch=5),
                           "log_budget", Path(tmp), torch.device("cpu"), 0, {}, logging.getLogger("t"))
        assert np.isfinite(info["best_val_score"]) and Path(info["best_checkpoint"]).is_file()
    predict = make_predict_fn(model.eval(), 96, 8, "log_budget")
    x0 = torch.as_tensor(norm.apply(ws.x[ws.idx("test")[:10]]).astype(np.float32))
    m = torch.as_tensor(fwd.mask(8))
    y = F.degrade(x0, m)
    path = [(k, torch.as_tensor(fwd.mask(k))) for k in F.reverse_budget_path(fwd.schedule.budgets, 8, "all")]
    for res in (R.direct(predict, y, m, 8), R.cold(predict, y, m, path), R.refresh(predict, y, m, path)):
        assert torch.isfinite(res.x_hat).all() and torch.equal(res.x_hat[:, m], x0[:, m])


# ---------------------------------------------------------------- runner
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
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
