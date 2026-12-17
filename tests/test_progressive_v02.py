"""v0.2 regression tests for the progressive track (synthetic inputs only; no real NHF needed).

Run:  python tests/test_progressive_v02.py        (built-in runner; pytest not required)
Covers instruction.md v0.2: P0-1 group subsets, P0-2 checkpoint compatibility and
validation safety, P1 rollout-aware training, P1 interpolation-guided residual model.
All numbers come from synthetic arrays, not from real data.
"""
from __future__ import annotations

import logging
import sys
import tempfile
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.progressive import data as D  # noqa: E402
from src.progressive import evaluation as E  # noqa: E402
from src.progressive import forward as F  # noqa: E402
from src.progressive import reverse as R  # noqa: E402
from src.progressive.checkpoint import (CheckpointIncompatible, build_meta, check_compat, load_meta,  # noqa: E402
                                        migrate_v01)
from src.progressive.model import (InterpolationResidualMLP, build_model, linear_interp_torch,  # noqa: E402
                                   pchip_interp_torch, resolve_model_cfg)
from src.progressive.train import make_predict_fn, train_model, training_budgets, validate  # noqa: E402
from src.progressive.utils import save_csv  # noqa: E402

SEGS = list(D.SEGMENT_IDS)
LOG = logging.getLogger("t")


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return e
    raise AssertionError(f"{fn.__name__} did not raise {exc.__name__}")


def _ws(grid=48, n=96, max_wf=4000):
    cfg = dict(max_waveforms=max_wf, segments=SEGS, synthetic=dict(grid=grid, n=n, seed=0, block_size=8, buffer=1),
               split=dict(fractions=[0.6, 0.2, 0.2]))
    return D.synthetic_waveform_set(cfg, seed=0)


def _permuted(ws, seed=3):
    p = np.random.default_rng(seed).permutation(len(ws.split))
    return replace(ws, x=ws.x[p], split=ws.split[p], file=ws.file[p], segment=ws.segment[p], block=ws.block[p],
                   row=ws.row[p], col=ws.col[p])


def _key_rows(info):
    return [(r["file"], r["segment"], r["block"]) for r in info["rows"]]


# ---------------------------------------------------------------- P0-1 subsets
def test_subset_cap128_balanced_fb():
    ws = _ws()
    idx, info = D.select_group_subset(ws, ws.idx("test"), 128, 42, SEGS, "test")
    assert len(idx) == 128 and info["n_groups"] == 64
    assert info["segment_counts"] == {SEGS[0]: 64, SEGS[1]: 64}
    assert set(ws.split[idx]) == {"test"}
    # every chosen position has both segments, and the pair is adjacent in canonical order
    for a, b in zip(idx[0::2], idx[1::2]):
        assert ws.file[a] == ws.file[b] and ws.block[a] == ws.block[b] and ws.segment[a] != ws.segment[b]


def test_subset_odd_small_and_null_cap():
    ws = _ws()
    t = ws.idx("test")
    idx, info = D.select_group_subset(ws, t, 129, 42, SEGS)
    assert len(idx) == 128 and info["rounded_down"]
    raises(D.SubsetError, D.select_group_subset, ws, t, 1, 42, SEGS)
    all_idx, all_info = D.select_group_subset(ws, t, None, 42, SEGS)
    assert sorted(all_idx.tolist()) == sorted(t.tolist()) and not all_info["rounded_down"]
    big, big_info = D.select_group_subset(ws, t, 10 ** 9, 42, SEGS)       # cap larger than available -> all
    assert len(big) == len(t) and big_info["n_groups"] == big_info["available_complete_groups"]


def test_subset_seed_determinism():
    ws = _ws()
    a, ia = D.select_group_subset(ws, ws.idx("test"), 64, 42, SEGS)
    b, ib = D.select_group_subset(ws, ws.idx("test"), 64, 42, SEGS)
    c, ic = D.select_group_subset(ws, ws.idx("test"), 64, 7, SEGS)
    assert np.array_equal(a, b) and ia["hash"] == ib["hash"]
    assert ia["hash"] != ic["hash"]


def test_subset_storage_order_invariant():
    ws = _ws()
    pw = _permuted(ws)
    _, ia = D.select_group_subset(ws, ws.idx("test"), 100, 42, SEGS)
    ip_idx, ip = D.select_group_subset(pw, pw.idx("test"), 100, 42, SEGS)
    assert _key_rows(ia) == _key_rows(ip) and ia["hash"] == ip["hash"]
    # also the waveform values are the same rows
    a_idx, _ = D.select_group_subset(ws, ws.idx("test"), 100, 42, SEGS)
    assert np.array_equal(ws.x[a_idx], pw.x[ip_idx])
    # v0.1 rule test_idx[:cap] was storage-order dependent (documented regression reason)
    assert [(ws.file[i], ws.segment[i], ws.block[i]) for i in ws.idx("test")[:100]] != \
           [(pw.file[i], pw.segment[i], pw.block[i]) for i in pw.idx("test")[:100]]


def test_subset_single_segment_and_incomplete_groups():
    ws = _ws()
    t = ws.idx("test")
    fwd_only = t[ws.segment[t] == SEGS[0]]
    idx, info = D.select_group_subset(ws, fwd_only, 11, 42, [SEGS[0]])
    assert len(idx) == 11 and info["segment_counts"] == {SEGS[0]: 11} and not info["rounded_down"]
    # drop one backward row -> that position is excluded, not half-used
    drop = t[ws.segment[t] == SEGS[1]][0]
    cand = t[t != drop]
    idx2, info2 = D.select_group_subset(ws, cand, None, 42, SEGS)
    assert info2["incomplete_groups_excluded"] == 1 and len(idx2) == len(t) - 2
    assert (ws.file[drop], ws.block[drop]) not in {(ws.file[i], ws.block[i]) for i in idx2}


def test_subset_manifest_roundtrip():
    ws = _ws()
    idx, info = D.select_group_subset(ws, ws.idx("test"), 64, 42, SEGS)
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "test_eval.csv"
        save_csv(info["rows"], p)
        pw = _permuted(ws)
        idx2, info2 = D.load_subset_manifest(pw, p)
        assert info2["hash"] == info["hash"] and np.array_equal(pw.x[idx2], ws.x[idx])
        small = replace(ws, split=np.where(np.isin(np.arange(len(ws.split)), idx[:2]), "zz", ws.split),
                        block=np.where(np.isin(np.arange(len(ws.split)), idx[:2]), -1, ws.block))
        raises(D.SubsetError, D.load_subset_manifest, small, p)


# ---------------------------------------------------------------- P0-2 checkpoint / validation
def _tiny_setup(model_cfg=None, budgets=(96, 48, 24, 16, 8), cfg_train=None):
    ws = _ws(grid=20, max_wf=600)
    norm = D.AffineNorm.fit(ws.x[ws.idx("train")])
    fwd = F.build_forward(dict(k_min=budgets[-1], schedule="explicit", budgets=list(budgets)), 96)
    torch.manual_seed(0)
    mcfg = model_cfg or dict(name="mlp", hidden=32, depth=1)
    model = build_model(mcfg, 96)
    ct = dict(batch_size=32, epochs=1, lr=1e-3, loss="full_mse", max_batches_per_epoch=3, **(cfg_train or {}))
    return ws, norm, fwd, model, mcfg, ct


def _meta(model, mcfg, fwd, ct, norm, shash="h"):
    return build_meta(model, mcfg, 96, fwd, training_budgets(fwd, ct), ct, "log_budget", norm.to_dict(), shash,
                      dict(source="synthetic"), 0, dict(commit=None, dirty=None))


def test_checkpoint_roundtrip_identical_predictions():
    ws, norm, fwd, model, mcfg, ct = _tiny_setup()
    meta = _meta(model, mcfg, fwd, ct, norm)
    with tempfile.TemporaryDirectory() as tmp:
        info = train_model(model, norm.apply(ws.x[ws.idx("train")]).astype(np.float32),
                           norm.apply(ws.x[ws.idx("val")]).astype(np.float32), fwd, ct, "log_budget", Path(tmp),
                           torch.device("cpu"), 0, dict(meta=meta), LOG)
        ck = torch.load(info["best_checkpoint"], map_location="cpu", weights_only=True)
    m2 = load_meta(ck)
    check_compat(m2, n=96, fwd=fwd, cond_mode="log_budget", model_cfg=mcfg, norm=norm, split_hash="h",
                 eval_budgets=[8, 12, 16, 24, 40])
    re = build_model(m2["model"]["cfg"], 96)
    re.load_state_dict(ck["model_state"])
    model.load_state_dict(ck["model_state"])
    p1 = make_predict_fn(model.eval(), 96, 8, "log_budget")
    p2 = make_predict_fn(re.eval(), m2["cond"]["n"], m2["cond"]["k_min"], m2["cond"]["mode"])
    x0 = torch.as_tensor(norm.apply(ws.x[ws.idx("test")[:8]]).astype(np.float32))
    for k in (8, 12, 24):
        m = torch.as_tensor(fwd.mask(k))
        y = F.degrade(x0, m)
        assert torch.equal(R.direct(p1, y, m, k).x_hat, R.direct(p2, y, m, k).x_hat)


def test_checkpoint_rejects_kmin_pattern_model_norm():
    ws, norm, fwd, model, mcfg, ct = _tiny_setup()
    meta = _meta(model, mcfg, fwd, ct, norm)
    kw = dict(n=96, cond_mode="log_budget", model_cfg=mcfg, norm=norm, split_hash="h", eval_budgets=[16, 24])
    # K_min change (8 -> 12) changes c(K) at every K
    f_k = F.build_forward(dict(k_min=12, schedule="explicit", budgets=[96, 48, 24, 16, 12]), 96)
    e = raises(CheckpointIncompatible, check_compat, meta, **{**kw, "fwd": f_k})
    assert "K_min" in str(e) and "c(K)" in str(e)
    # pattern change
    f_p = F.build_forward(dict(k_min=8, schedule="explicit", budgets=[96, 48, 24, 16, 8], pattern="nested_random"), 96)
    e = raises(CheckpointIncompatible, check_compat, meta, **{**kw, "fwd": f_p})
    assert "pattern" in str(e) and "mask differs" in str(e)
    # model change
    e = raises(CheckpointIncompatible, check_compat, meta, **{**kw, "fwd": fwd,
                                                             "model_cfg": dict(name="mlp", hidden=64, depth=1)})
    assert "model config" in str(e)
    e = raises(CheckpointIncompatible, check_compat, meta, **{**kw, "fwd": fwd,
                                                             "model_cfg": dict(name="interpolation_residual",
                                                                               hidden=32, depth=1)})
    # normalization / split / cond mode
    raises(CheckpointIncompatible, check_compat, meta, **{**kw, "fwd": fwd, "norm": D.AffineNorm(0.5, 2.0)})
    raises(CheckpointIncompatible, check_compat, meta, **{**kw, "fwd": fwd, "split_hash": "other"})
    raises(CheckpointIncompatible, check_compat, meta, **{**kw, "fwd": fwd, "cond_mode": "linear_budget"})


def test_checkpoint_accepts_eval_only_changes():
    ws, norm, fwd, model, mcfg, ct = _tiny_setup()
    meta = _meta(model, mcfg, fwd, ct, norm)
    # held-out budgets / extra reverse budgets / unrelated model sub-mapping are evaluation-only
    mc = dict(mcfg, interpolation_residual=dict(interpolation="pchip"))
    check_compat(meta, n=96, fwd=fwd, cond_mode="log_budget", model_cfg=mc, norm=norm, split_hash="h",
                 eval_budgets=[8, 10, 12, 20, 32, 40, 64, 96])
    # eval-only reverse path with budgets outside the schedule is realizable and NFE changes accordingly
    rev = sorted({96, 64, 40, 20, 12, 8}, reverse=True)
    assert F.reverse_budget_path(rev, 8, "all") == [8, 12, 20, 40, 64, 96]
    assert F.reverse_budget_path(rev, 8, 2) == [8, 40, 96]


def test_checkpoint_v01_migration():
    ws, norm, fwd, model, mcfg, ct = _tiny_setup()
    v01 = dict(model_state=model.state_dict(), epoch=1, val_score=0.1, model_cfg=mcfg, n=96, forward=fwd.to_dict(),
               norm=norm.to_dict(), split_hash="h", seed=0, cond_mode="log_budget",
               train_budgets=training_budgets(fwd, ct), loss="full_mse")
    meta = load_meta(v01)
    assert meta["migrated_from"] == "v0.1" and meta["cond"]["k_min"] == 8
    check_compat(meta, n=96, fwd=fwd, cond_mode="log_budget", model_cfg=mcfg, norm=norm, split_hash="h",
                 eval_budgets=[8, 16, 24])
    bad = {k: v for k, v in v01.items() if k != "train_budgets"}
    raises(CheckpointIncompatible, migrate_v01, bad)
    raises(CheckpointIncompatible, load_meta, dict(meta=dict(ckpt_version="future")))


def test_validation_skips_full_rate_budget():
    ws, norm, fwd, model, mcfg, ct = _tiny_setup()
    xv = torch.as_tensor(norm.apply(ws.x[ws.idx("val")]).astype(np.float32))
    out, skipped = validate(model, xv, fwd, [96, 48, 8], "log_budget")
    assert skipped == [96] and set(out) == {48, 8} and all(np.isfinite(v) for v in out.values())
    raises(ValueError, validate, model, xv, fwd, [96], "log_budget")
    # training with K=N included in train / val budgets keeps a finite score
    with tempfile.TemporaryDirectory() as tmp:
        info = train_model(model, norm.apply(ws.x[ws.idx("train")]).astype(np.float32), xv.numpy(), fwd,
                           dict(ct, include_full_budget=True), "log_budget", Path(tmp), torch.device("cpu"), 0, {},
                           LOG)
    assert np.isfinite(info["best_val_score"]) and info["history"][0]["val_budgets_skipped_full_rate"] == [96]


# ---------------------------------------------------------------- P1 rollout
def test_partial_reverse_preserves_obs_and_no_truth_leak():
    fwd = F.build_forward(dict(k_min=8, schedule="explicit", budgets=[96, 48, 24, 16, 8]), 96)
    x0 = torch.randn(5, 96)
    m_obs = torch.as_tensor(fwd.mask(8))
    y = F.degrade(x0, m_obs)
    const = lambda z, m, k: torch.full_like(z, 7.0)  # noqa: E731  (never returns truth)
    for mode in ("refresh", "cold"):
        path = [(k, torch.as_tensor(fwd.mask(k))) for k in (8, 16, 24)]
        z = R.partial_reverse(const, y, m_obs, path, mode).x_hat
        m_l = path[-1][1]
        assert torch.equal(z[:, m_obs], x0[:, m_obs])                     # exact observed copy
        assert bool((z[:, m_l & ~m_obs] == 7.0).all())                    # generated, not truth
        assert bool((z[:, ~m_l] == 0.0).all())                            # inactive = zero placeholder
    raises(ValueError, R.partial_reverse, const, y, m_obs, [(8, m_obs), (16, torch.as_tensor(fwd.mask(16)))], "x")


class _ConstModel(torch.nn.Module):
    """Learnable constant output; records the inputs of every call (for leakage checks)."""

    def __init__(self, n):
        super().__init__()
        self.b = torch.nn.Parameter(torch.tensor(3.0))
        self.lin = torch.nn.Linear(1, 1)  # unused, keeps a normal parameter set
        self.n = n
        self.calls = []

    def forward(self, z, m, c):
        self.calls.append((z.detach().clone(), m.detach().clone(), float(self.b.detach()), torch.is_grad_enabled()))
        return self.b * torch.ones_like(z)


def test_rollout_training_no_leak_finite_grad_and_costs():
    ws, norm, fwd, _, _, ct = _tiny_setup()
    xtr = norm.apply(ws.x[ws.idx("train")]).astype(np.float32)
    xva = norm.apply(ws.x[ws.idx("val")]).astype(np.float32)
    model = _ConstModel(96)
    rct = dict(ct, epochs=2, state_mode="rollout", rollout_prob=1.0, rollout_steps=2, rollout_warmup_epochs=1,
               rollout_method="refresh")
    with tempfile.TemporaryDirectory() as tmp:
        info = train_model(model, xtr, xva, fwd, rct, "log_budget", Path(tmp), torch.device("cpu"), 0, {}, LOG)
    h = info["history"]
    assert h[0]["rollout_loss"] is None and not h[0]["rollout_active"]        # warm-up epoch
    assert h[1]["rollout_active"] and np.isfinite(h[1]["rollout_loss"]) and np.isfinite(h[1]["train_loss"])
    c = info["cost"]
    assert c["nograd_rollout_calls"] > 0 and c["rollout_rows_selected"] > 0
    assert c["optimizer_updates"] == sum(r["batches"] for r in h)
    # leakage: in every grad-enabled input row, active values are either truth at a
    # NESTED observation mask m_obs (strictly smaller than the active mask for rollout
    # rows) or the generated constant b; inactive positions are 0. A truth copy at
    # unobserved positions would make the non-generated set larger than any m_obs < m_t.
    obs_masks = {k: torch.as_tensor(fwd.mask(k)) for k in fwd.schedule.budgets}
    xt = torch.as_tensor(xtr)
    n_roll = 0
    for z, m, b, grad in model.calls:
        if not grad:
            continue
        for zi, mi in zip(z, m):
            assert bool((zi[~mi] == 0).all())
            is_gen = mi & (zi == b)
            if not bool(is_gen.any()):
                continue  # teacher-forced input D_K(x0)
            n_roll += 1
            truth_pos = mi & ~is_gen
            k_obs = int(truth_pos.sum())
            assert k_obs < int(mi.sum()) and k_obs in obs_masks and torch.equal(truth_pos, obs_masks[k_obs])
            row = xt[(xt[:, truth_pos] == zi[truth_pos]).all(dim=1)]
            assert len(row) >= 1                                           # observed values are real data
    assert n_roll > 0
    assert float(model.b.detach()) != 3.0                                    # gradient reached the parameter


def test_rollout_real_model_and_default_regression():
    ws, norm, fwd, _, mcfg, ct = _tiny_setup()
    xtr = norm.apply(ws.x[ws.idx("train")]).astype(np.float32)
    xva = norm.apply(ws.x[ws.idx("val")]).astype(np.float32)

    def run(extra, mc=mcfg):
        torch.manual_seed(0)
        m = build_model(mc, 96)
        with tempfile.TemporaryDirectory() as tmp:
            info = train_model(m, xtr, xva, fwd, dict(ct, epochs=2, **extra), "log_budget", Path(tmp),
                               torch.device("cpu"), 0, {}, LOG)
        return info, torch.cat([p.detach().flatten() for p in m.parameters()])

    base, pb = run({})
    tf, pt = run(dict(state_mode="teacher_forced", rollout_prob=0.9, rollout_steps=3, rollout_warmup_epochs=0))
    assert [r["train_loss"] for r in base["history"]] == [r["train_loss"] for r in tf["history"]]
    assert torch.equal(pb, pt) and tf["cost"]["nograd_rollout_calls"] == 0
    for method in ("refresh", "cold"):
        ro, pr = run(dict(state_mode="rollout", rollout_prob=0.5, rollout_steps=1, rollout_warmup_epochs=0,
                          rollout_method=method))
        assert all(np.isfinite(r["train_loss"]) for r in ro["history"]) and not torch.equal(pb, pr)
        assert ro["cost"]["grad_forward_calls"] > base["cost"]["grad_forward_calls"]
    raises(ValueError, run, dict(state_mode="bogus"))
    raises(ValueError, run, dict(state_mode="rollout", rollout_method="direct"))


# ---------------------------------------------------------------- P1 interpolation residual
def test_linear_interp_torch_matches_numpy_baseline():
    fwd = F.build_forward(dict(k_min=8, schedule="explicit", budgets=[96, 48, 24, 16, 8]), 96)
    x = torch.randn(4, 96, dtype=torch.float64)
    for k in (8, 16, 24, 48, 96):
        m = torch.as_tensor(fwd.mask(k))
        ref = E.interp_linear(x.numpy() * m.numpy(), m.numpy())
        got = linear_interp_torch(x * m, m.expand_as(x))
        assert np.allclose(got.numpy(), ref, atol=1e-12)
        assert torch.equal(got[:, m], x[:, m])
        refp = E.interp_pchip(x.numpy() * m.numpy(), m.numpy())
        assert np.allclose(pchip_interp_torch(x * m, m.expand_as(x)).numpy(), refp, atol=1e-10)
    # endpoint hold when the first/last samples are missing (random nested pattern)
    fr = F.build_forward(dict(k_min=8, schedule="explicit", budgets=[96, 48, 8], pattern="nested_random",
                              include_endpoints=False), 96)
    m = torch.as_tensor(fr.mask(8))
    assert np.allclose(linear_interp_torch(x * m, m.expand_as(x)).numpy(),
                       E.interp_linear(x.numpy() * m.numpy(), m.numpy()), atol=1e-12)
    raises(ValueError, linear_interp_torch, x, torch.zeros_like(x, dtype=torch.bool))


def test_residual_zero_init_equals_interpolation_baseline():
    fwd = F.build_forward(dict(k_min=8, schedule="explicit", budgets=[96, 48, 24, 16, 8]), 96)
    x0 = torch.randn(6, 96)
    for interp in ("linear", "pchip"):
        for mode in ("xmp", "mp"):
            torch.manual_seed(0)
            model = build_model(dict(name="interpolation_residual", hidden=32, depth=2,
                                     interpolation_residual=dict(interpolation=interp, input_mode=mode)), 96)
            assert isinstance(model, InterpolationResidualMLP)
            predict = make_predict_fn(model.eval(), 96, 8, "log_budget")
            for k in (8, 24):
                m = torch.as_tensor(fwd.mask(k))
                y = F.degrade(x0, m)
                xh = R.direct(predict, y, m, k).x_hat
                base = E.INTERPOLATORS[interp](y.numpy(), m.numpy())
                assert np.allclose(xh.numpy(), base, atol=1e-5)
                assert torch.equal(xh[:, m], x0[:, m])                       # exact DC
                path = [(kk, torch.as_tensor(fwd.mask(kk))) for kk in F.reverse_budget_path(fwd.schedule.budgets, k, "all")]
                for res in (R.cold(predict, y, m, path), R.refresh(predict, y, m, path)):
                    assert torch.equal(res.x_hat[:, m], x0[:, m]) and torch.isfinite(res.x_hat).all()


def test_residual_trains_and_cfg_resolution():
    mc = dict(name="interpolation_residual", hidden=32, depth=1, interpolation_residual=dict(interpolation="linear"))
    assert resolve_model_cfg(mc) == dict(name="interpolation_residual", hidden=32, depth=1, interpolation="linear")
    assert resolve_model_cfg(dict(name="mlp", hidden=32, interpolation_residual=dict(interpolation="pchip"))) == \
        dict(name="mlp", hidden=32)
    raises(TypeError, build_model, dict(name="mlp", interpolation="linear"), 96)   # residual-only key on mlp
    ws, norm, fwd, model, _, ct = _tiny_setup(model_cfg=mc)
    w0 = model.out.weight.detach().clone()
    with tempfile.TemporaryDirectory() as tmp:
        info = train_model(model, norm.apply(ws.x[ws.idx("train")]).astype(np.float32),
                           norm.apply(ws.x[ws.idx("val")]).astype(np.float32), fwd, ct, "log_budget", Path(tmp),
                           torch.device("cpu"), 0, {}, LOG)
    assert np.isfinite(info["best_val_score"]) and not torch.equal(w0, model.out.weight.detach())
    assert info["n_params"] == sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------- runner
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
