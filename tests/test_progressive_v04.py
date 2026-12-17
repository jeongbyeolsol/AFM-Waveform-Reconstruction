"""v0.4 tests: sign-separated progressive degradation (SPD) input encoding (synthetic inputs only).

Run:  python tests/test_progressive_v04.py        (built-in runner; pytest not required)
All numbers come from synthetic arrays, not from real data. Numbered comments refer to
instruction.md v0.4 §8.
"""
from __future__ import annotations

import logging
import math
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.progressive import data as D  # noqa: E402
from src.progressive import forward as F  # noqa: E402
from src.progressive import reverse as R  # noqa: E402
from src.progressive.checkpoint import (CheckpointIncompatible, build_meta, check_compat,  # noqa: E402
                                        check_spd_schedule, load_meta)
from src.progressive.model import (build_model, count_parameters, linear_interp_torch,  # noqa: E402
                                   resolve_model_cfg)
from src.progressive.spd import (VAL_NOISE_SEED_OFFSET, AmplitudeSchedule, SPDEncoder, bind_predict,  # noqa: E402
                                 check_bounds, draw_train_eps, merge_counts, noise_bank, resolve_encoding_cfg,
                                 spd_encoder_of, ws_keys)
from src.progressive.train import _param_hash, make_predict_fn, train_model, training_budgets, validate  # noqa: E402

LOG = logging.getLogger("t")
BUD = [96, 48, 24, 16, 8]
N = 96
ARMS = {"P0": None, "S0": dict(mode="positive_zero"), "S1": dict(mode="negative_constant"),
        "S2": dict(mode="negative_noise"), "S3": dict(mode="negative_noise", schedule="learned_power")}
MU, SD = 0.12985037723794798, 1.0854406967788737      # pilot train stats (values only; no data read)


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return e
    raise AssertionError(f"{fn.__name__} did not raise {exc.__name__}")


def _fwd(budgets=BUD):
    return F.build_forward(dict(k_min=budgets[-1], schedule="explicit", budgets=list(budgets)), N)


def _mc(arm, hidden=32, depth=1):
    mc = dict(name="interpolation_residual", hidden=hidden, depth=depth)
    if ARMS[arm] is not None:
        mc["input_encoding"] = dict(ARMS[arm])
    return mc


def _model(arm, seed=0, mu=MU, sd=SD, **kw):
    torch.manual_seed(seed)
    m = build_model(_mc(arm, **kw), N)
    if spd_encoder_of(m) is not None:
        spd_encoder_of(m).set_norm(mu, sd)
    return m


def _enc(mode, schedule="fixed", mu=MU, sd=SD):
    e = SPDEncoder(dict(mode=mode, schedule=schedule))
    e.set_norm(mu, sd)
    return e


def _t(k, n=N, k_min=8):
    return torch.as_tensor(F.budget_code(np.array(k), n, k_min, "log_budget"), dtype=torch.float32).reshape(-1)


def _x(b=6, seed=0):
    """Normalized waveforms whose voltages lie inside +/-5 V."""
    g = torch.Generator().manual_seed(seed)
    v = 2.0 * torch.sin(torch.linspace(0, 6.28, N))[None] + 0.5 * torch.randn(b, N, generator=g)
    return ((v.clamp(-4.9, 4.9) - MU) / SD).float()


def _randomize_out(model, seed=1):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        model.out.weight.copy_(0.05 * torch.randn(model.out.weight.shape, generator=g))
        model.out.bias.copy_(0.01 * torch.randn(model.out.bias.shape, generator=g))


# ------------------------------------------------------------------ 1. encode / decode
def test_encode_decode_endpoints_and_positivity():
    e = _enc("positive_zero")
    v = torch.tensor([[-5.0, -2.5, 0.0, 2.5, 5.0]], dtype=torch.float32)
    u = e.u_from_v(v)
    assert torch.allclose(u, torch.tensor([[1e-4, 0.2501, 0.5001, 0.7501, 1.0001]]), atol=1e-7)
    assert torch.allclose(e.v_from_u(u), v, atol=1e-6)
    # through the train-only normalization (float32 roundoff only), genuine values strictly positive
    z = (v - MU) / SD
    uz = e.u_from_z(z)
    assert torch.all(uz > 0) and float((uz - u).abs().max()) < 1e-6
    m = torch.ones(1, 5, dtype=torch.bool)
    e5 = SPDEncoder(dict(mode="positive_zero"))
    e5.set_norm(MU, SD)
    # the encoder needs N columns only through the mask; use a 5-sample row here
    q = e5(z, m, torch.zeros(1))
    assert torch.all(q > 0) and torch.allclose(q, uz)
    # out-of-range GENUINE value -> error (never clipped)
    raises(ValueError, e5, (torch.tensor([[5.01, 0, 0, 0, 0]]) - MU) / SD, m, torch.zeros(1))
    raises(ValueError, e5, (torch.tensor([[-5.01, 0, 0, 0, 0]]) - MU) / SD, m, torch.zeros(1))
    # normalization must be set (no silent NaN encoding)
    raises(RuntimeError, SPDEncoder(dict(mode="positive_zero")), z, m, torch.zeros(1))


def test_missing_truth_does_not_change_encoding_or_prediction():
    fwd = _fwd()
    x = _x()
    for arm in ("S1", "S2", "S3"):
        model = _model(arm)
        _randomize_out(model)
        for k in (8, 24):
            m = torch.as_tensor(fwd.mask(k))
            x2 = x.clone()
            x2[:, ~m] = 3.0                      # mutate the unobserved truth only
            eps = draw_train_eps(torch.Generator().manual_seed(0), len(x), N, 1e-6)
            kw = dict(eps=eps) if arm != "S1" else {}
            c = _t([k] * len(x))
            p1 = model(F.degrade(x, m), m.expand_as(x), c, **kw)
            p2 = model(F.degrade(x2, m), m.expand_as(x), c, **kw)
            assert torch.equal(p1, p2)


# ------------------------------------------------------------------ 2. masks and signs
def test_masks_exact_and_sign_separation():
    fwd = _fwd()
    x = _x()
    eps = draw_train_eps(torch.Generator().manual_seed(3), len(x), N, 1e-6)
    eps2 = draw_train_eps(torch.Generator().manual_seed(4), len(x), N, 1e-6)
    for k in BUD:
        m = torch.as_tensor(fwd.mask(k))
        assert int(m.sum()) == k
        mb = m.expand_as(x)
        y = F.degrade(x, m)
        t = _t([k] * len(x))
        q = {"S0": _enc("positive_zero")(y, mb, t), "S1": _enc("negative_constant")(y, mb, t),
             "S2": _enc("negative_noise")(y, mb, t, eps=eps), "S2b": _enc("negative_noise")(y, mb, t, eps=eps2),
             "S3": _enc("negative_noise", "learned_power")(y, mb, t, eps=eps)}
        for name, qq in q.items():
            assert torch.all(qq[mb] > 0), name                                   # genuine values positive
            assert torch.equal(qq[mb], q["S0"][mb]), name                        # same observed encoding, eps-free
        assert torch.all(q["S0"][~mb] == 0)
        if k < N:
            for name in ("S1", "S2", "S2b", "S3"):
                assert torch.all(q[name][~mb] < 0), name                         # strictly negative fills
                assert torch.equal(q[name] > 0, mb), name                        # sign recovers the mask
            assert torch.allclose(q["S1"][~mb], -t[0].expand(int((~mb).sum())))
            assert not torch.equal(q["S2"], q["S2b"])                            # eps changes only the fill
        else:
            assert all(torch.all(qq > 0) for qq in q.values())                   # K = N: fill unused


# ------------------------------------------------------------------ 3. schedule
def test_t_endpoints_and_schedule_equivalence():
    ks = sorted(BUD, reverse=True)
    t = _t(ks)
    assert t[0] == 0 and t[-1] == 1 and torch.all(t[1:] > t[:-1])           # t(N)=0, t(K_min)=1, monotone
    fixed = AmplitudeSchedule("fixed")
    learned = AmplitudeSchedule("learned_power", 0.25, 4.0, 1.0)
    assert abs(float(learned.alpha().detach()) - 1.0) < 1e-6
    tt = torch.linspace(0, 1, 101)
    assert float((learned(tt) - fixed(tt)).abs().max()) < 2e-6                 # alpha = 1: same g (fp32 roundoff)
    assert learned(torch.tensor([0.0, 1.0])).tolist() == [0.0, 1.0]           # exact endpoints
    # identical q for S2 and S3 at init with the same eps (within fp32 roundoff)
    x = _x()
    m = torch.as_tensor(_fwd().mask(16)).expand_as(x)
    eps = draw_train_eps(torch.Generator().manual_seed(0), len(x), N, 1e-6)
    tq = _t([16] * len(x))
    q2 = _enc("negative_noise")(F.degrade(x, m[0]), m, tq, eps=eps)
    q3 = _enc("negative_noise", "learned_power")(F.degrade(x, m[0]), m, tq, eps=eps)
    assert float((q2 - q3).abs().max()) < 1e-5
    # alpha constrained; gradients finite including t = 0 and t = 1
    for r in (-80.0, -3.0, 0.0, 3.0, 80.0):
        with torch.no_grad():
            learned.rho.fill_(r)
        a = float(learned.alpha().detach())
        assert 0.25 <= a <= 4.0
        learned.rho.grad = None
        learned(torch.tensor([0.0, 1e-9, 0.3, 1.0])).sum().backward()
        assert torch.isfinite(learned.rho.grad)


def test_rho_gradient_and_optimizer_update():
    fwd = _fwd()
    x = _x(8)
    k = 16
    m = torch.as_tensor(fwd.mask(k))
    eps = draw_train_eps(torch.Generator().manual_seed(0), len(x), N, 1e-6)
    c = _t([k] * len(x))
    model = _model("S3")
    loss = ((model(F.degrade(x, m), m.expand_as(x), c, eps=eps) - x) ** 2).mean()
    loss.backward()
    rho = spd_encoder_of(model).schedule.rho
    assert float(rho.grad) == 0.0                         # zero-init output layer: no gradient yet (expected)
    _randomize_out(model)                                 # nonzero residual layer
    model.zero_grad()
    loss = ((model(F.degrade(x, m), m.expand_as(x), c, eps=eps) - x) ** 2).mean()
    loss.backward()
    assert math.isfinite(float(rho.grad)) and float(rho.grad) != 0.0
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    before = float(rho.detach())
    opt.step()
    assert float(rho.detach()) != before


# ------------------------------------------------------------------ 4. eps reaches the network; init
def test_eps_reaches_network_and_interpolation_invariant():
    fwd = _fwd()
    x = _x()
    k = 16
    m = torch.as_tensor(fwd.mask(k))
    mb = m.expand_as(x)
    y = F.degrade(x, m)
    c = _t([k] * len(x))
    e1 = draw_train_eps(torch.Generator().manual_seed(1), len(x), N, 1e-6)
    e2 = draw_train_eps(torch.Generator().manual_seed(2), len(x), N, 1e-6)
    lin = linear_interp_torch(y, mb)
    for arm in ARMS:
        model = _model(arm)
        kw1 = dict(eps=e1) if arm in ("S2", "S3") else {}
        # zero-init: every arm equals linear interpolation in normalized units
        assert torch.allclose(model(y, mb, c, **kw1), lin, atol=1e-6), arm
        assert torch.equal(model.interpolate(y, mb), lin)                   # p never sees fills / eps
    model = _model("S2")
    _randomize_out(model)
    seen = []
    h = model.inp.register_forward_hook(lambda mod, inp, out: seen.append(inp[0].detach().clone()))
    p1, p2 = model(y, mb, c, eps=e1), model(y, mb, c, eps=e2)
    h.remove()
    first1 = seen[0][:, :N]
    assert torch.all(first1[~mb] < 0)                     # negative fills are NOT multiplied away by m
    assert torch.allclose(first1[~mb], (-c[:, None] * e1)[~mb])
    assert not torch.equal(seen[0], seen[1]) and not torch.equal(p1, p2)
    # what the legacy channel x*m would do to a negative-filled vector: erase every fill
    assert torch.all((first1 * mb)[~mb] == 0)
    # decoder initialization and parameter counts
    hashes = {arm: _param_hash(_model(arm), "encoder.") for arm in ARMS}
    assert len(set(hashes.values())) == 1, hashes
    pc = {arm: count_parameters(_model(arm)) for arm in ARMS}
    assert pc["S0"] == pc["S1"] == pc["S2"] == pc["P0"] and pc["S3"] == pc["P0"] + 1


# ------------------------------------------------------------------ 5. RNG and noise banks
def _data():
    cfg = dict(max_waveforms=600, segments=list(D.SEGMENT_IDS),
               synthetic=dict(grid=20, n=N, seed=0, block_size=5, buffer=1), split=dict(fractions=[0.6, 0.2, 0.2]))
    ws = D.synthetic_waveform_set(cfg, seed=0)
    norm = D.AffineNorm.fit(ws.x[ws.idx("train")])
    return ws, norm


def _train_arm(arm, epochs=2, extra=None, meta=False, seed=7, max_batches=6):
    ws, norm = _data()
    fwd = _fwd()
    torch.manual_seed(0)
    model = build_model(_mc(arm), N)
    enc = spd_encoder_of(model)
    if enc is not None:
        enc.set_norm(norm.mean, norm.std)
    vi = ws.idx("val")
    val_eps = noise_bank(ws_keys(ws, vi), N, seed + VAL_NOISE_SEED_OFFSET, 0, 1e-6) if arm in ("S2", "S3") else None
    ct = dict(batch_size=32, epochs=epochs, lr=1e-3, max_batches_per_epoch=max_batches, **(extra or {}))
    ck_extra = {}
    if meta:
        ck_extra = dict(meta=build_meta(model, _mc(arm), N, fwd, training_budgets(fwd, ct), ct, "log_budget",
                                        norm.to_dict(), "h", dict(source="synthetic"), seed,
                                        dict(commit=None, dirty=None)))
    with tempfile.TemporaryDirectory() as tmp:
        info = train_model(model, norm.apply(ws.x[ws.idx("train")]).astype(np.float32),
                           norm.apply(ws.x[vi]).astype(np.float32), fwd, ct, "log_budget", Path(tmp),
                           torch.device("cpu"), seed, ck_extra, LOG, val_eps=val_eps)
        info["_best"] = torch.load(Path(tmp) / "checkpoints" / "best.pt", weights_only=True)
        info["_last"] = torch.load(Path(tmp) / "checkpoints" / "last.pt", weights_only=True)
    info["_model"] = model
    info["_ws"], info["_norm"], info["_fwd"], info["_val_eps"] = ws, norm, fwd, val_eps
    return info


def test_all_arms_train_same_protocol_and_matched_noise():
    runs = {arm: _train_arm(arm, epochs=3) for arm in ARMS}
    # 8. tiny synthetic training: finite losses / validation for every arm
    for arm, info in runs.items():
        assert all(np.isfinite(h["train_loss"]) and np.isfinite(h["val_missing_rmse_norm"]) for h in info["history"])
    # 5. identical decoder init, batch order and K draws in every epoch (noise generator separate)
    assert len({info["init_decoder_sha256"] for info in runs.values()}) == 1
    assert runs["P0"]["init_param_sha256"] == runs["P0"]["init_decoder_sha256"]
    for ep in range(3):
        assert len({info["history"][ep]["batch_order_sha256"] for info in runs.values()}) == 1
    assert len({info["cost"]["optimizer_updates"] for info in runs.values()}) == 1
    # matched train noise S2 / S3; deterministic arms draw nothing
    h2 = runs["S2"]["spd"]["train_noise_sha256_by_epoch"]
    assert h2 == runs["S3"]["spd"]["train_noise_sha256_by_epoch"] and len(set(h2)) == 3   # new eps each epoch
    assert runs["S1"]["spd"]["train_noise_sha256_by_epoch"] == [None] * 3
    assert runs["P0"]["spd"] is None
    assert runs["S2"]["spd"]["val_eps_sha256"] == runs["S3"]["spd"]["val_eps_sha256"]
    # first epoch: alpha = 1 at init -> S2 and S3 match closely only before rho moves; at least check finite logs
    s3 = runs["S3"]["spd"]
    assert s3["param_groups"][0]["contains_rho"] and s3["param_groups"][0]["lr"] == 1e-3
    assert abs(s3["schedule_init"]["alpha"] - 1.0) < 1e-6
    rg = [h["spd"]["rho_grad"] for h in runs["S3"]["history"]]
    assert all(r["n"] == 6 and r["nonfinite"] == 0 for r in rg)
    assert rg[0]["nonzero_frac"] > 0 and rg[0]["max_abs"] > 0          # nonzero after the first update
    assert s3["alpha_by_epoch"][-1] != 1.0
    for h in runs["S3"]["history"]:
        g = h["spd"]["g_by_K"]
        assert g["96"] == 0.0 and g["8"] == 1.0 and set(h["spd"]["fill_abs_val_bank_by_K"]) == {"48", "24", "16", "8"}
    # checkpoint alpha: best.pt stores the alpha of ITS epoch, last.pt the last one
    be = runs["S3"]["best_epoch"]
    assert runs["S3"]["_best"]["spd_schedule"]["alpha"] == s3["alpha_by_epoch"][be - 1] == s3["alpha_best_epoch"]
    assert runs["S3"]["_last"]["spd_schedule"]["alpha"] == s3["alpha_by_epoch"][-1] == s3["alpha_last"]
    assert "spd_schedule" not in runs["S2"]["_best"]


def test_train_noise_generator_independent_of_data_order():
    g1, g2 = torch.Generator().manual_seed(7), torch.Generator().manual_seed(7)
    torch.randint(5, (32,), generator=g2)                # consuming the data generator ...
    a = draw_train_eps(torch.Generator().manual_seed(7 + 104729), 4, N, 1e-6)
    b = draw_train_eps(torch.Generator().manual_seed(7 + 104729), 4, N, 1e-6)
    assert torch.equal(a, b)                             # ... does not touch the dedicated noise stream
    assert torch.all(a >= 1e-6) and abs(float(draw_train_eps(g1, 2000, N, 1e-6).mean()) - 1.0) < 0.01


def test_noise_bank_keyed_and_batch_invariant():
    keys = [("f", "scan_forward", b) for b in range(10)] + [("f", "scan_backward", b) for b in range(10)]
    full = noise_bank(keys, N, 42, 0, 1e-6)
    rev = noise_bank(keys[::-1], N, 42, 0, 1e-6)
    assert torch.equal(full, rev.flip(0))                                     # order invariant
    assert torch.equal(full[5:8], noise_bank(keys[5:8], N, 42, 0, 1e-6))      # subset invariant
    assert not torch.equal(full, noise_bank(keys, N, 42, 1, 1e-6))            # draws differ
    assert not torch.equal(full, noise_bank(keys, N, 43, 0, 1e-6))            # base seed matters
    assert not torch.equal(full[0], full[10])                                 # F and B get different eps
    assert torch.all(full > 0)


def test_validation_and_eval_deterministic_and_batch_invariant():
    info = _train_arm("S3", epochs=1)
    model, ws, norm, fwd, veps = info["_model"].eval(), info["_ws"], info["_norm"], info["_fwd"], info["_val_eps"]
    xva = torch.as_tensor(norm.apply(ws.x[ws.idx("val")]).astype(np.float32))
    v1, _ = validate(model, xva, fwd, [8, 16, 24], "log_budget", val_eps=veps)
    v2, _ = validate(model, xva, fwd, [8, 16, 24], "log_budget", val_eps=veps)
    v3, _ = validate(model, xva, fwd, [8, 16, 24], "log_budget", batch=17, val_eps=veps)
    assert v1 == v2
    assert all(abs(v1[k] - v3[k]) < 1e-6 for k in v1)      # batch partition: fp32 roundoff only
    raises(ValueError, validate, model, xva, fwd, [8], "log_budget")         # noise arm without a bank
    # direct eval with a keyed bank is invariant to batching
    pred = make_predict_fn(model, N, 8, "log_budget")
    ti = ws.idx("test")[:40]
    x0 = torch.as_tensor(norm.apply(ws.x[ti]).astype(np.float32))
    bank = noise_bank(ws_keys(ws, ti), N, 1, 0, 1e-6)
    m = torch.as_tensor(fwd.mask(16))
    whole = R.direct(bind_predict(pred, bank, m), F.degrade(x0, m), m, 16).x_hat
    parts = torch.cat([R.direct(bind_predict(pred, bank[i:i + 13], m), F.degrade(x0[i:i + 13], m), m, 16).x_hat
                       for i in range(0, 40, 13)])
    assert float((whole - parts).abs().max()) < 1e-6


# ------------------------------------------------------------------ 6. DC, leakage, progressive
def test_direct_dc_exact_and_progressive_eps_shared():
    fwd = _fwd()
    model = _model("S2")
    _randomize_out(model)
    model.eval()
    pred = make_predict_fn(model, N, 8, "log_budget")
    x = _x()
    eps = draw_train_eps(torch.Generator().manual_seed(5), len(x), N, 1e-6)
    m = torch.as_tensor(fwd.mask(8))
    y = F.degrade(x, m)
    xh = R.direct(bind_predict(pred, eps, m), y, m, 8).x_hat
    assert torch.equal(xh[:, m], y[:, m])                                   # exact DC (normalized)
    # every reverse step: same eps, that step's t(K), m_obs immutable
    calls = []
    hk = model.inp.register_forward_hook(lambda mod, inp, out: calls.append(inp[0][:, :N].detach().clone()))
    path = [(k, torch.as_tensor(fwd.mask(k))) for k in (8, 16, 48, 96)]
    for alg in (R.refresh, R.cold):
        calls.clear()
        cnt = {}
        res = alg(bind_predict(pred, eps, m, spd_encoder_of(model), cnt), y, m, path)
        assert torch.equal(res.x_hat[:, m], y[:, m])
        assert len(calls) == 3 and sorted(cnt) == [8, 16, 48]
        for q, (k, mk) in zip(calls, path[:-1]):
            miss = ~mk.expand_as(x)
            assert torch.allclose(q[miss], (-_t(k) * eps)[miss])           # same eps, g(t(K_j)) = t(K_j)
            assert torch.all(q[mk.expand_as(x)] > 0)
        assert cnt[8]["generated"] == 0 and cnt[16]["generated"] == len(x) * (16 - 8)
    hk.remove()


def test_pseudo_value_floor_only_on_generated_values():
    e = _enc("negative_noise")
    fwd = _fwd()
    x = _x(4)
    m_obs = torch.as_tensor(fwd.mask(8))
    m_act = torch.as_tensor(fwd.mask(16))
    z = F.degrade(x, m_obs)
    gen = m_act & ~m_obs
    z[:, gen] = -100.0                                    # generated values far below the ADC range
    z[:, torch.nonzero(gen).flatten()[:1]] = 100.0              # and one far above (not clipped)
    eps = torch.ones(4, N)
    q = e(z, m_act.expand_as(z), _t([16] * 4), eps=eps, m_obs=m_obs)
    c = e.last_counts
    assert c["generated"] == 4 * 8 and c["floored"] == 4 * 7 and c["above"] == 4
    assert torch.all(q[:, torch.nonzero(gen).flatten()[1:]] == e.delta)              # floored at delta in q only
    assert torch.equal(q[:, m_obs], e.u_from_z(z)[:, m_obs])                   # originals untouched
    assert torch.all(z[:, gen][:, 1:] == -100.0)                               # canonical state untouched
    assert torch.equal(q > 0, m_act.expand_as(q))
    # without m_obs the same state would be treated as genuine -> error, never clamped
    raises(ValueError, e, z, m_act.expand_as(z), _t([16] * 4), eps=eps)
    # membership comes from m_obs, not from the sign: a generated value inside the range stays "generated"
    z2 = F.degrade(x, m_obs)
    z2[:, gen] = 0.0
    e(z2, m_act.expand_as(z2), _t([16] * 4), eps=eps, m_obs=m_obs)
    assert e.last_counts["generated"] == 4 * 8 and e.last_counts["floored"] == 0
    assert merge_counts([{16: dict(calls=1, generated=2, floored=1, above=0)},
                         {16: dict(calls=1, generated=3, floored=0, above=1)}])[16] == \
        dict(calls=2, generated=5, floored=1, above=1)


# ------------------------------------------------------------------ 7. checkpoint
def test_checkpoint_roundtrip_and_rejections():
    info = _train_arm("S3", epochs=2, meta=True)
    ws, norm, fwd = info["_ws"], info["_norm"], info["_fwd"]
    ck = info["_best"]
    meta = load_meta(ck)
    enc_meta = meta["encoding"]
    assert enc_meta["mode"] == "negative_noise" and enc_meta["schedule"] == "learned_power"
    assert enc_meta["representation_version"] == "spd-v1" and enc_meta["train_noise_seed"] == 7 + 104729
    assert enc_meta["voltage_min"] == -5.0 and enc_meta["delta"] == 1e-4 and enc_meta["alpha_init"] == 1.0
    kw = dict(n=N, fwd=fwd, cond_mode="log_budget", norm=norm, split_hash="h", eval_budgets=[8, 16, 24])
    check_compat(meta, model_cfg=_mc("S3"), **kw)
    for other in ("S2", "S1", "P0"):
        e = raises(CheckpointIncompatible, check_compat, meta, model_cfg=_mc(other), **kw)
        assert "input encoding" in str(e)
    re = build_model(meta["model"]["cfg"], N)
    re.load_state_dict(ck["model_state"])
    eff = check_spd_schedule(ck, re)                     # alpha from the loaded weights
    assert eff["alpha"] == ck["spd_schedule"]["alpha"] and eff["alpha"] != 1.0
    assert float(spd_encoder_of(re).norm_mean) == np.float32(norm.mean)
    bad = dict(ck, spd_schedule=dict(alpha=1.0, rho=0.0))
    raises(CheckpointIncompatible, check_spd_schedule, bad, re)
    raises(CheckpointIncompatible, check_spd_schedule, {k: v for k, v in ck.items() if k != "spd_schedule"}, re)
    # identical deterministic predictions after reload
    model = info["_model"]
    model.load_state_dict(ck["model_state"])
    p1 = make_predict_fn(model.eval(), N, 8, "log_budget")
    p2 = make_predict_fn(re.eval(), meta["cond"]["n"], meta["cond"]["k_min"], meta["cond"]["mode"])
    ti = ws.idx("test")[:12]
    x0 = torch.as_tensor(norm.apply(ws.x[ti]).astype(np.float32))
    bank = noise_bank(ws_keys(ws, ti), N, 9, 0, 1e-6)
    for k in (8, 24):
        m = torch.as_tensor(fwd.mask(k))
        a = R.direct(bind_predict(p1, bank, m), F.degrade(x0, m), m, k).x_hat
        b = R.direct(bind_predict(p2, bank, m), F.degrade(x0, m), m, k).x_hat
        assert torch.equal(a, b)


def test_legacy_checkpoint_and_config_unchanged():
    # legacy encoding is omitted from the resolved model cfg -> v0.1-v0.3 checkpoints still compare equal
    base = dict(name="interpolation_residual", hidden=32, depth=1)
    assert resolve_model_cfg(dict(base, input_encoding=dict(mode="legacy", schedule="fixed"))) == resolve_model_cfg(base)
    p0 = _train_arm("P0", epochs=1, meta=True)
    meta = load_meta(p0["_best"])
    assert meta["encoding"]["mode"] == "legacy" and "input_encoding" not in meta["model"]["cfg"]
    old = dict(meta)
    old.pop("encoding")                                   # v0.3-style metadata
    kw = dict(n=N, fwd=p0["_fwd"], cond_mode="log_budget", norm=p0["_norm"], split_hash="h", eval_budgets=[8, 16])
    check_compat(old, model_cfg=dict(base, input_encoding=dict(mode="legacy")), **kw)
    e = raises(CheckpointIncompatible, check_compat, old, model_cfg=_mc("S2"), **kw)
    assert "input encoding" in str(e)
    assert check_spd_schedule(p0["_best"], p0["_model"]) is None
    assert "spd_schedule" not in p0["_best"] and not hasattr(p0["_model"], "encoder")
    # legacy forward rejects SPD arguments
    raises(ValueError, p0["_model"], torch.zeros(2, N), torch.ones(2, N, dtype=torch.bool), torch.zeros(2),
           eps=torch.ones(2, N))


def test_p0_regression_bitwise_with_and_without_legacy_key():
    a = _train_arm("P0", epochs=2)
    ws, norm = _data()
    fwd = _fwd()
    torch.manual_seed(0)
    model = build_model(dict(_mc("P0"), input_encoding=dict(mode="legacy")), N)
    ct = dict(batch_size=32, epochs=2, lr=1e-3, max_batches_per_epoch=6)
    with tempfile.TemporaryDirectory() as tmp:
        b = train_model(model, norm.apply(ws.x[ws.idx("train")]).astype(np.float32),
                        norm.apply(ws.x[ws.idx("val")]).astype(np.float32), fwd, ct, "log_budget", Path(tmp),
                        torch.device("cpu"), 7, {}, LOG)
    assert [h["train_loss"] for h in a["history"]] == [h["train_loss"] for h in b["history"]]
    assert [h["val_missing_rmse_norm"] for h in a["history"]] == [h["val_missing_rmse_norm"] for h in b["history"]]
    assert _param_hash(a["_model"]) == _param_hash(model)


# ------------------------------------------------------------------ guards and bounds
def test_config_guards():
    raises(ValueError, resolve_encoding_cfg, dict(mode="gaussian"))
    raises(ValueError, resolve_encoding_cfg, dict(mode="negative_noise", schedule="cosine"))
    raises(ValueError, resolve_encoding_cfg, dict(mode="positive_zero", schedule="learned_power"))
    raises(ValueError, resolve_encoding_cfg, dict(mode="negative_noise", bogus=1))
    raises(ValueError, resolve_encoding_cfg, dict(mode="negative_noise", schedule="learned_power", alpha_init=5.0))
    raises(ValueError, resolve_encoding_cfg, dict(mode="negative_noise", voltage_min=5.0, voltage_max=-5.0))
    raises(NotImplementedError, resolve_encoding_cfg, dict(mode="negative_noise", mask_channel="zero_placeholder"))
    r = resolve_encoding_cfg(dict(mode="negative_noise", schedule="learned_power"))
    assert resolve_encoding_cfg(r) == r                                       # idempotent (checkpoint cfg)
    assert resolve_encoding_cfg(dict(mode="positive_zero"))["schedule"] == "none"
    raises(ValueError, build_model, dict(name="mlp", input_encoding=dict(mode="negative_constant")), N)
    raises(ValueError, build_model, dict(_mc("S1"), input_mode="mp"), N)
    raises(ValueError, build_model, dict(_mc("S1"), cond="linear_budget"), N)
    # SPD + rollout / unrolled rejected; noise arms need a validation bank
    raises(ValueError, _train_arm, "S1", 1, dict(state_mode="rollout"))
    raises(ValueError, _train_arm, "S2", 1, dict(state_mode="unrolled"))
    e = _enc("negative_noise")
    x = _x(2)
    mb = torch.as_tensor(_fwd().mask(16)).expand_as(x)
    raises(ValueError, e, x * mb, mb, _t([16, 16]))                           # no eps -> error (no hidden RNG)
    raises(ValueError, _enc("negative_constant"), x * mb, mb, _t([16, 16]), eps=torch.ones_like(x))
    raises(ValueError, e, x * mb, mb, torch.tensor([1.2, 1.2]), eps=torch.ones_like(x))   # t > 1 (K < K_min)


def test_bounds_check_uses_declared_calibration():
    ws, _ = _data()
    enc = resolve_encoding_cfg(dict(mode="negative_constant"))
    rep = check_bounds(ws, enc, "synthetic")
    assert rep["data_max_V"] <= 5.0 and rep["data_min_V"] >= -5.0
    ws.report["segments"] = ["scan_forward"]
    ws.report["inspection"] = {"f.nhf": dict(segments=dict(scan_forward=dict(
        calibration=dict(unit="volt (V)", phys_lo=-5.0, phys_hi=5.0))))}
    check_bounds(ws, enc, "nhf")
    ws.report["inspection"]["f.nhf"]["segments"]["scan_forward"]["calibration"]["phys_hi"] = 10.0
    raises(ValueError, check_bounds, ws, enc, "nhf")
    ws.report["inspection"]["f.nhf"]["segments"]["scan_forward"]["calibration"].update(phys_hi=5.0, unit="meter (m)")
    raises(ValueError, check_bounds, ws, enc, "nhf")
    ws.x = ws.x.copy()
    ws.x[0, 0] = 5.5
    raises(ValueError, check_bounds, ws, enc, "synthetic")


if __name__ == "__main__":
    torch.set_num_threads(1)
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
