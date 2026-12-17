"""v0.3 tests: intermediate-state supervision on the actual reverse trajectory (synthetic inputs only).

Run:  python tests/test_progressive_v03.py        (built-in runner; pytest not required)
All numbers come from synthetic arrays, not from real data.
"""
from __future__ import annotations

import logging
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
from src.progressive.model import build_model  # noqa: E402
from src.progressive.train import train_model, training_budgets  # noqa: E402
from src.progressive.unroll import resolve_unroll_cfg, step_losses, trajectory_loss, unroll_path  # noqa: E402

LOG = logging.getLogger("t")
BUD = [96, 48, 24, 16, 8]


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return e
    raise AssertionError(f"{fn.__name__} did not raise {exc.__name__}")


def _fwd(budgets=BUD):
    return F.build_forward(dict(k_min=budgets[-1], schedule="explicit", budgets=list(budgets)), 96)


def _path(fwd, ks):
    return [(k, torch.as_tensor(fwd.mask(k))) for k in ks]


class _StepParams:
    """predict(z, m, k) = 0.5 * z + b_k  with one learnable scalar per budget."""

    def __init__(self, ks):
        self.b = {k: torch.nn.Parameter(torch.tensor(0.1 * (i + 1))) for i, k in enumerate(ks)}

    def __call__(self, z, m, k):
        return 0.5 * z + self.b[int(k)]


# ---------------------------------------------------------------- path rule
def test_unroll_path_rule_and_excluded_budgets():
    allowed = [48, 24, 16, 8]
    assert unroll_path(allowed, 8, 96, 2) == [8, 16, 96]
    assert unroll_path(allowed, 8, 96, 3) == [8, 16, 24, 96]
    assert unroll_path(allowed, 8, 96, "all") == [8, 16, 24, 48, 96]
    assert unroll_path(allowed, 48, 96, 2) is None                   # no intermediate < N -> skipped
    assert unroll_path(allowed, 24, 96, 4) is None                   # not enough intermediates -> skipped
    assert unroll_path(allowed, 24, 96, 1) == [24, 96]               # L = 1
    fwd = _fwd()
    tb = training_budgets(fwd, dict(exclude_budgets=[16]))
    p = unroll_path([k for k in tb if k < 96], 8, 96, 2)
    assert p == [8, 24, 96] and 16 not in p                          # excluded budget never visited
    raises(ValueError, resolve_unroll_cfg, dict(bogus=1))
    raises(ValueError, resolve_unroll_cfg, dict(supervision="x"))
    raises(ValueError, resolve_unroll_cfg, dict(prob=2.0))


# ---------------------------------------------------------------- losses
def test_oracle_zero_loss_and_dc_every_step():
    fwd = _fwd()
    x = torch.randn(5, 96)
    oracle = lambda z, m, k: x.clone()  # noqa: E731
    for mode in ("refresh", "cold"):
        m_obs = torch.as_tensor(fwd.mask(8))
        y = F.degrade(x, m_obs)
        path = _path(fwd, [8, 16, 24, 96])
        states = R.unroll_reverse(oracle, y, m_obs, path, mode)
        assert len(states) == 3
        for z in states:
            assert torch.equal(z[:, m_obs], x[:, m_obs])               # exact DC at every step
        e, v = step_losses(states, [m for _, m in path[1:]], x, m_obs)
        assert bool(v.all()) and float(e.abs().max()) == 0.0
        for sup in ("final", "multi"):
            assert float(trajectory_loss(e, v, sup)[0]) == 0.0


def test_hand_computed_step_losses():
    n = 6
    m_obs = torch.tensor([1, 0, 0, 0, 0, 1], dtype=torch.bool)
    m1 = torch.tensor([1, 0, 1, 0, 0, 1], dtype=torch.bool)
    m2 = torch.ones(n, dtype=torch.bool)
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]])
    z1 = torch.tensor([[1.0, 0.0, 5.0, 0.0, 0.0, 6.0]])               # a_1 = {2}: (5-3)^2 = 4
    z2 = torch.tensor([[1.0, 3.0, 3.0, 1.0, 5.0, 6.0]])               # a_2 = {1,2,3,4}: (1+0+9+0)/4 = 2.5
    e, v = step_losses([z1, z2], [m1, m2], x, m_obs)
    assert torch.allclose(e, torch.tensor([[4.0, 2.5]]))
    assert float(trajectory_loss(e, v, "final")[0]) == 2.5
    assert float(trajectory_loss(e, v, "multi", 0.5)[0]) == 0.5 * 2.5 + 0.5 * 4.0
    assert abs(float(trajectory_loss(e, v, "multi", 0.25)[0]) - (0.25 * 2.5 + 0.75 * 4.0)) < 1e-12
    # inactive / observed positions never enter: change x there -> same e_1
    x2 = x.clone()
    x2[0, [0, 1, 3, 4, 5]] += 100.0
    e2, _ = step_losses([z1], [m1], x2, m_obs)
    assert float(e2[0, 0]) == 4.0
    # rows with an empty denominator are excluded
    e3, v3 = step_losses([z1], [m_obs], x, m_obs)
    assert not bool(v3.any())
    loss, parts = trajectory_loss(e3, v3, "multi")
    assert float(loss) == 0.0 and parts["rows"] == 0


def test_L1_multi_equals_final():
    fwd = _fwd()
    x = torch.randn(4, 96)
    m_obs = torch.as_tensor(fwd.mask(48))
    y = F.degrade(x, m_obs)
    pred = _StepParams([48])
    states = R.unroll_reverse(pred, y, m_obs, _path(fwd, [48, 96]), "refresh")
    e, v = step_losses(states, [torch.ones(96, dtype=torch.bool)], x, m_obs)
    assert e.shape == (4, 1)
    assert float(trajectory_loss(e, v, "multi")[0].detach()) == float(trajectory_loss(e, v, "final")[0].detach())


def test_trajectory_independent_of_unobserved_truth():
    fwd = _fwd()
    torch.manual_seed(0)
    model = build_model(dict(name="interpolation_residual", hidden=16, depth=1), 96)
    with torch.no_grad():
        model.out.weight.normal_(0, 0.1)                                # non-trivial residual
    c = lambda z: torch.zeros(z.shape[0])  # noqa: E731
    pred = lambda z, m, k: model(z, m, c(z))  # noqa: E731
    x = torch.randn(3, 96)
    m_obs = torch.as_tensor(fwd.mask(8))
    x_alt = x.clone()
    x_alt[:, ~m_obs] = torch.randn(3, int((~m_obs).sum()))           # different truth, same observation
    path = _path(fwd, [8, 16, 24, 96])
    for mode in ("refresh", "cold"):
        s1 = R.unroll_reverse(pred, F.degrade(x, m_obs), m_obs, path, mode)
        s2 = R.unroll_reverse(pred, F.degrade(x_alt, m_obs), m_obs, path, mode)
        assert all(torch.equal(a, b) for a, b in zip(s1, s2))


def test_shared_update_matches_inference():
    fwd = _fwd()
    torch.manual_seed(1)
    model = build_model(dict(name="mlp", hidden=16, depth=1), 96)
    pred = lambda z, m, k: model(z, m, torch.zeros(z.shape[0]))  # noqa: E731
    x = torch.randn(4, 96)
    m_obs = torch.as_tensor(fwd.mask(8))
    y = F.degrade(x, m_obs)
    path = _path(fwd, [8, 16, 24, 48, 96])
    with torch.no_grad():
        for mode, alg in (("refresh", R.refresh), ("cold", R.cold)):
            states = R.unroll_reverse(pred, y, m_obs, path, mode)
            res = alg(pred, y, m_obs, path, return_trajectory=True)
            assert torch.equal(states[-1], res.x_hat)
            assert all(torch.equal(s, t["z_s"]) for s, t in zip(states, res.trajectory))


# ---------------------------------------------------------------- gradients
def _grads(supervision, detach, mode="refresh"):
    fwd = _fwd()
    x = torch.randn(4, 96)
    m_obs = torch.as_tensor(fwd.mask(8))
    y = F.degrade(x, m_obs)
    ks = [8, 16, 96]
    pred = _StepParams(ks)
    path = _path(fwd, ks)
    states = R.unroll_reverse(pred, y, m_obs, path, mode, detach_between_steps=detach)
    e, v = step_losses(states, [m for _, m in path[1:]], x, m_obs)
    loss, _ = trajectory_loss(e, v, supervision)
    assert torch.isfinite(loss)
    loss.backward()
    return {k: (None if p.grad is None else float(p.grad)) for k, p in pred.b.items()}


def test_final_only_gradient_reaches_earlier_steps_and_detach_blocks_it():
    g = _grads("final", detach=False)
    assert g[8] is not None and g[8] != 0.0 and g[16] not in (None, 0.0)   # BPTT through step 1
    g = _grads("final", detach=True)
    assert g[8] in (None, 0.0) and g[16] not in (None, 0.0)                 # detached: step-1 path blocked


def test_intermediate_loss_gradient():
    g = _grads("multi", detach=True)
    assert g[8] not in (None, 0.0)                                           # e_1 trains step 1 locally
    gc = _grads("multi", detach=False, mode="cold")
    assert gc[8] not in (None, 0.0) and gc[16] not in (None, 0.0)


# ---------------------------------------------------------------- training integration
def _setup():
    cfg = dict(max_waveforms=600, segments=list(D.SEGMENT_IDS),
               synthetic=dict(grid=20, n=96, seed=0, block_size=5, buffer=1), split=dict(fractions=[0.6, 0.2, 0.2]))
    ws = D.synthetic_waveform_set(cfg, seed=0)
    norm = D.AffineNorm.fit(ws.x[ws.idx("train")])
    return (norm.apply(ws.x[ws.idx("train")]).astype(np.float32),
            norm.apply(ws.x[ws.idx("val")]).astype(np.float32), _fwd())


def _train(extra, mc=None, epochs=3, ckpt_extra=None):
    xtr, xva, fwd = _setup()
    torch.manual_seed(0)
    model = build_model(mc or dict(name="interpolation_residual", hidden=32, depth=1), 96)
    ct = dict(batch_size=32, epochs=epochs, lr=1e-3, max_batches_per_epoch=6, **extra)
    with tempfile.TemporaryDirectory() as tmp:
        info = train_model(model, xtr, xva, fwd, ct, "log_budget", Path(tmp), torch.device("cpu"), 7,
                           ckpt_extra or {}, LOG)
        ck2 = Path(tmp) / "checkpoints" / "best_refresh2.pt"
        info["_r2"] = torch.load(ck2, weights_only=True) if ck2.exists() else None
    return info, torch.cat([p.detach().flatten() for p in model.parameters()])


def test_uf_um_identical_protocol_and_p0_alignment():
    u = dict(prob=0.5, warmup_epochs=1, nfe=2)
    p0, w0 = _train({})
    uf, wf = _train(dict(state_mode="unrolled", unroll=dict(u, supervision="final")))
    um, wm = _train(dict(state_mode="unrolled", unroll=dict(u, supervision="multi")))
    dm, wd = _train(dict(state_mode="unrolled", unroll=dict(u, supervision="multi", detach_between_steps=True)))
    # same initial weights, same batch order and K draws in every epoch (separate selection generator)
    assert p0["init_param_sha256"] == uf["init_param_sha256"] == um["init_param_sha256"] == dm["init_param_sha256"]
    for h in zip(p0["history"], uf["history"], um["history"], dm["history"]):
        assert len({r["batch_order_sha256"] for r in h}) == 1
    # warm-up epoch = teacher forcing exactly
    assert p0["history"][0]["train_loss"] == uf["history"][0]["train_loss"] == um["history"][0]["train_loss"]
    # identical paths, selected rows, calls and updates between U-F / U-M / D-M
    assert uf["unroll_paths"] == um["unroll_paths"] == dm["unroll_paths"]
    assert uf["cost"] == um["cost"] == dm["cost"]
    assert uf["cost"]["unroll_rows_selected"] > 0 and uf["cost"]["unroll_step_calls"] > 0
    assert uf["cost"]["optimizer_updates"] == p0["cost"]["optimizer_updates"]
    # supervision changes the result; everything finite; logs keep TF and trajectory losses apart
    assert not torch.equal(wf, wm) and not torch.equal(wf, w0) and not torch.equal(wm, wd)
    for info in (uf, um, dm):
        h = info["history"][-1]
        assert h["unroll_active"] and all(np.isfinite(h[k]) for k in ("train_loss", "tf_loss", "traj_loss",
                                                                       "traj_final_e_L"))
    assert uf["history"][-1]["traj_mid_mean_e"] is None and um["history"][-1]["traj_mid_mean_e"] is not None
    assert uf["history"][0]["traj_loss"] is None                                   # warm-up: no trajectory


def test_refresh2_criterion_and_checkpoint():
    info, _ = _train(dict(extra_val_criteria=["refresh2"]), epochs=2)
    h = info["history"]
    assert all(np.isfinite(r["val_refresh2_missing_rmse_norm"]) for r in h)
    assert h[0]["val_refresh2_budgets_skipped"] == [48]                           # no intermediate below N
    br = info["best_refresh2"]
    assert br["val_score"] == min(r["val_refresh2_missing_rmse_norm"] for r in h)
    assert info["_r2"]["selection_criterion"] == "val_refresh2_missing_rmse" and info["_r2"]["epoch"] == br["epoch"]
    raises(ValueError, _train, dict(extra_val_criteria=["test_rmse"]), epochs=1)


def test_unrolled_guards_and_excluded_budget_paths():
    raises(ValueError, _train, dict(state_mode="unrolled",
                                    unroll=dict(prob=1.0)), dict(name="interpolation_residual", hidden=16, depth=1,
                                                                 interpolation_residual=dict(interpolation="pchip")), 1)
    raises(ValueError, _train, dict(state_mode="unrolled", unroll=dict(nfe=0)), None, 1)
    info, _ = _train(dict(state_mode="unrolled", exclude_budgets=[16], unroll=dict(prob=1.0, warmup_epochs=0)),
                     dict(name="mlp", hidden=16, depth=1), 1)
    assert all(16 not in (p or []) for p in info["unroll_paths"].values())
    assert info["unroll_paths"]["8"] == [8, 24, 96] and info["unroll_paths"]["48"] is None
    assert info["cost"]["unroll_rows_skipped_no_path"] > 0


# ---------------------------------------------------------------- progress output (display only)
def test_progress_log_mode_has_no_carriage_returns():
    import io
    import time as _time

    from src.progressive import utils as U

    buf, old = io.StringIO(), sys.stderr
    sys.stderr = buf
    try:
        U.set_progress("log", 0.05)
        bar = U.progress(total=200, desc="eval", unit="K")
        for i in range(200):
            bar.set_postfix_str(f"K={i}")                 # forces refresh in tqdm; throttled here
            bar.update(1)
        bar.close()
        for _ in U.progress(range(20), desc="epoch", leave=False):
            _time.sleep(0.01)
    finally:
        sys.stderr = old
        U.set_progress(False)
    out = buf.getvalue()
    lines = out.splitlines()
    assert "\r" not in out and "\x1b" not in out and out.endswith("\n")
    assert all(" PROGRESS " in ln for ln in lines)
    assert any("200/200" in ln for ln in lines) and any("20/20" in ln for ln in lines)
    assert sum("200/200" in ln for ln in lines) == 1                 # final state printed once
    assert len([ln for ln in lines if ln.split(" PROGRESS ")[1].startswith("eval")]) < 20   # throttled, not 200
    raises(ValueError, U.set_progress, "sometimes")
    raises(ValueError, U.set_progress, "log", 0)
    assert U._PROGRESS["disable"] is True and not U._PROGRESS["line"]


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
