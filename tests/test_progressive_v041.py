"""v0.4.1 tests: fill amplitude, fixed_power schedule, schedule LR group, milestone checkpoints,
--train-only, selection manifest and the extended summarizer (synthetic inputs only).

Run:  python tests/test_progressive_v041.py        (built-in runner; pytest not required)
All numbers come from synthetic arrays, not from real data. Numbered comments refer to
instruction.md v0.4.1 §7.
"""
from __future__ import annotations

import copy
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

from src.progressive import data as D  # noqa: E402
from src.progressive import forward as F  # noqa: E402
from src.progressive import reverse as R  # noqa: E402
from src.progressive.checkpoint import (CheckpointIncompatible, build_meta, check_compat,  # noqa: E402
                                        check_spd_schedule, encoding_of, load_meta)
from src.progressive.model import build_model, count_parameters, linear_interp_torch  # noqa: E402
from src.progressive.spd import (VAL_NOISE_SEED_OFFSET, AmplitudeSchedule, SPDEncoder, bind_predict,  # noqa: E402
                                 draw_train_eps, noise_bank, resolve_encoding_cfg, spd_encoder_of, ws_keys)
from src.progressive.train import (_file_sha256, _param_hash, build_optimizer, make_predict_fn,  # noqa: E402
                                   resolve_save_epochs, train_model, training_budgets)

LOG = logging.getLogger("t")
N = 96
BUD = [96, 48, 24, 16, 8]
MU, SD = 0.12985037723794798, 1.0854406967788737
RUNNER = REPO / "experiments" / "01_progressive_benchmark.py"
SUMM = REPO / "experiments" / "summarize_progressive_spd_extended.py"


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return e
    raise AssertionError(f"{getattr(fn, '__name__', fn)} did not raise {exc.__name__}")


def _fwd():
    return F.build_forward(dict(k_min=8, schedule="explicit", budgets=BUD), N)


def _t(ks):
    return torch.as_tensor(F.budget_code(np.array(ks), N, 8, "log_budget"), dtype=torch.float32).reshape(-1)


def _x(b=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    v = 2.0 * torch.sin(torch.linspace(0, 6.28, N))[None] + 0.5 * torch.randn(b, N, generator=g)
    return ((v.clamp(-4.9, 4.9) - MU) / SD).float()


def _enc(**cfg):
    e = SPDEncoder(cfg)
    e.set_norm(MU, SD)
    return e


def _mc(enc=None):
    mc = dict(name="interpolation_residual", hidden=32, depth=1)
    if enc is not None:
        mc["input_encoding"] = dict(enc)
    return mc


def _eps(b, seed=0):
    return draw_train_eps(torch.Generator().manual_seed(seed), b, N, 1e-6)


# ------------------------------------------------------------------ 1. amplitude
def test_amplitude_one_is_v04_bitwise_and_lambda_scales_fill_only():
    x = _x()
    m = torch.as_tensor(_fwd().mask(16)).expand_as(x)
    y = x * m
    t = _t([16] * len(x))
    eps = _eps(len(x))
    for mode in ("negative_constant", "negative_noise"):
        for sched in ("fixed", "learned_power"):
            kw = dict(eps=eps) if mode == "negative_noise" else {}
            a = _enc(mode=mode, schedule=sched)                       # v0.4 description (no amplitude key)
            b = _enc(mode=mode, schedule=sched, amplitude=1.0)
            assert a.cfg == b.cfg and a.cfg["amplitude"] == 1.0
            qa, qb = a(y, m, t, **kw), b(y, m, t, **kw)
            assert torch.equal(qa, qb)
            if sched == "learned_power":                              # identical gradient path
                qa.sum().backward()
                qb.sum().backward()
                assert torch.equal(a.schedule.rho.grad, b.schedule.rho.grad)
            base = a(y, m, t, **kw).detach()
            for lam in (0.1, 0.25):
                q = _enc(mode=mode, schedule=sched, amplitude=lam)(y, m, t, **kw).detach()
                assert torch.equal(q[m], base[m])                     # genuine values never scaled
                assert torch.allclose(q[~m], lam * base[~m], rtol=1e-6, atol=0)
                assert torch.all(q[~m] < 0) and torch.equal(q > 0, m)
    # constant vs noise at the same lambda: same mean fill magnitude (E[eps] ~ 1)
    big = _eps(4000, 3)[:, :N]
    yb = torch.zeros(4000, N)
    mb = torch.as_tensor(_fwd().mask(8)).expand(4000, N)
    tb = _t([8] * 4000)
    qc = _enc(mode="negative_constant", amplitude=0.25)(yb * mb, mb, tb)
    qn = _enc(mode="negative_noise", amplitude=0.25)(yb * mb, mb, tb, eps=big)
    assert torch.allclose(qc[~mb], torch.full_like(qc[~mb], -0.25))
    assert abs(float(qn[~mb].mean()) + 0.25) < 0.003
    # legacy / positive_zero unchanged and reject a non-default amplitude
    assert resolve_encoding_cfg(dict(mode="legacy")) == dict(mode="legacy")
    assert "amplitude" not in resolve_encoding_cfg(dict(mode="positive_zero"))
    for bad in (0, 0.0, -0.1, float("nan"), float("inf"), "x", None):
        raises(ValueError, resolve_encoding_cfg, dict(mode="negative_noise", amplitude=bad))
    raises(ValueError, resolve_encoding_cfg, dict(mode="positive_zero", amplitude=0.5))
    raises(ValueError, resolve_encoding_cfg, dict(mode="legacy", amplitude=0.5))
    r = resolve_encoding_cfg(dict(mode="negative_noise", amplitude=0.25))
    assert resolve_encoding_cfg(r) == r


def test_amplitude_model_invariances_and_dc():
    fwd = _fwd()
    x = _x()
    k = 16
    m = torch.as_tensor(fwd.mask(k))
    mb = m.expand_as(x)
    y = F.degrade(x, m)
    c = _t([k] * len(x))
    eps = _eps(len(x))
    for lam in (1.0, 0.25, 0.1):
        torch.manual_seed(0)
        model = build_model(_mc(dict(mode="negative_noise", amplitude=lam)), N)
        spd_encoder_of(model).set_norm(MU, SD)
        assert torch.allclose(model(y, mb, c, eps=eps), linear_interp_torch(y, mb), atol=1e-6)   # zero-init
        assert torch.equal(model.interpolate(y, mb), linear_interp_torch(y, mb))
        with torch.no_grad():
            model.out.weight.normal_(0, 0.05)
        pred = make_predict_fn(model.eval(), N, 8, "log_budget")
        xh = R.direct(bind_predict(pred, eps, m), y, m, k).x_hat
        assert torch.equal(xh[:, m], y[:, m])                                                # exact DC


def test_amplitude_one_training_bitwise_equal_to_v04_config():
    a = _train(dict(mode="negative_noise", schedule="learned_power"), epochs=2)
    b = _train(dict(mode="negative_noise", schedule="learned_power", amplitude=1.0), epochs=2)
    assert [h["val_missing_rmse_norm"] for h in a["history"]] == [h["val_missing_rmse_norm"] for h in b["history"]]
    assert a["spd"]["alpha_by_epoch"] == b["spd"]["alpha_by_epoch"]
    assert _param_hash(a["_model"]) == _param_hash(b["_model"])
    c = _train(dict(mode="negative_noise", schedule="fixed", amplitude=0.25), epochs=2)
    assert c["init_decoder_sha256"] == a["init_decoder_sha256"]
    assert [h["batch_order_sha256"] for h in c["history"]] == [h["batch_order_sha256"] for h in a["history"]]
    assert c["spd"]["train_noise_sha256_by_epoch"] == a["spd"]["train_noise_sha256_by_epoch"]   # same eps
    assert c["spd"]["val_eps_sha256"] == a["spd"]["val_eps_sha256"]
    h = c["history"][-1]["spd"]
    assert h["amplitude"] == 0.25 and h["effective_amplitude_by_K"]["8"] == 0.25 and h["g_by_K"]["8"] == 1.0
    assert abs(h["effective_amplitude_by_K"]["24"] - 0.25 * h["g_by_K"]["24"]) < 1e-7
    fa = h["fill_abs_val_bank_by_K"]["8"]["mean"]
    fb = b["history"][-1]["spd"]["fill_abs_val_bank_by_K"]["8"]["mean"]
    assert abs(fa - 0.25 * fb) < 1e-6 * fb


# ------------------------------------------------------------------ 2. metadata / fixed_power
def test_v04_metadata_without_amplitude_loads_and_mismatch_rejected():
    info = _train(dict(mode="negative_noise", schedule="learned_power"), epochs=1, meta=True)
    ck = info["_best"]
    meta = load_meta(ck)
    v04 = copy.deepcopy(meta)
    v04["model"]["cfg"]["input_encoding"].pop("amplitude")                  # what v0.4 wrote
    assert "amplitude" in meta["model"]["cfg"]["input_encoding"]           # original metadata not modified
    assert encoding_of(v04)["amplitude"] == 1.0
    kw = dict(n=N, fwd=info["_fwd"], cond_mode="log_budget", norm=info["_norm"], split_hash="h", eval_budgets=[8, 16])
    enc = dict(mode="negative_noise", schedule="learned_power")
    check_compat(v04, model_cfg=_mc(enc), **kw)
    check_compat(v04, model_cfg=_mc(dict(enc, amplitude=1.0)), **kw)
    for other in (dict(enc, amplitude=0.25), dict(mode="negative_noise", schedule="fixed"),
                  dict(mode="negative_noise", schedule="fixed_power", alpha_fixed=2.0)):
        e = raises(CheckpointIncompatible, check_compat, v04, model_cfg=_mc(other), **kw)
        assert "input encoding" in str(e)
    re = build_model(v04["model"]["cfg"], N)
    re.load_state_dict(ck["model_state"], strict=True)
    assert check_spd_schedule(ck, re)["alpha"] == ck["spd_schedule"]["alpha"]
    assert meta["train"]["schedule_lr"] is None and meta["encoding"]["amplitude"] == 1.0
    a2 = _train(dict(mode="negative_noise", amplitude=0.25), epochs=1, meta=True)
    m2 = load_meta(a2["_best"])
    raises(CheckpointIncompatible, check_compat, m2, model_cfg=_mc(dict(mode="negative_noise")), **kw)
    check_compat(m2, model_cfg=_mc(dict(mode="negative_noise", amplitude=0.25)), **kw)
    assert m2["encoding"]["fill_definition"].startswith("fill = -amplitude * g(t) * eps")


def test_fixed_power_schedule():
    t = torch.linspace(0, 1, 201)
    one = AmplitudeSchedule("fixed_power", alpha_fixed=1.0)
    assert float((one(t) - t).abs().max()) < 2e-6
    for a in (0.5, 2.0):
        s = AmplitudeSchedule("fixed_power", alpha_fixed=a)
        g = s(t)
        assert g[0] == 0 and g[-1] == 1 and torch.all(g[1:] >= g[:-1])
        assert torch.allclose(g[1:-1], t[1:-1] ** a, rtol=1e-5)
        assert list(s.parameters()) == []
    torch.manual_seed(0)
    p_fp = count_parameters(build_model(_mc(dict(mode="negative_noise", schedule="fixed_power", alpha_fixed=0.5)), N))
    assert p_fp == count_parameters(build_model(_mc(dict(mode="negative_noise")), N))
    for bad in (0, -1, float("nan"), float("inf")):
        raises(ValueError, resolve_encoding_cfg, dict(mode="negative_noise", schedule="fixed_power", alpha_fixed=bad))
    raises(ValueError, resolve_encoding_cfg, dict(mode="negative_noise", schedule="fixed", alpha_fixed=2.0))
    raises(ValueError, resolve_encoding_cfg, dict(mode="positive_zero", alpha_fixed=2.0))
    raises(ValueError, resolve_encoding_cfg, dict(mode="positive_zero", schedule="fixed_power"))
    r = resolve_encoding_cfg(dict(mode="negative_noise", schedule="fixed_power", alpha_fixed=0.5))
    assert r["alpha_fixed"] == 0.5 and "alpha_init" not in r and resolve_encoding_cfg(r) == r
    # encoder: same eps, fixed_power alpha=1 ~= fixed
    x = _x()
    m = torch.as_tensor(_fwd().mask(16)).expand_as(x)
    eps = _eps(len(x))
    tq = _t([16] * len(x))
    q1 = _enc(mode="negative_noise")(x * m, m, tq, eps=eps)
    q2 = _enc(mode="negative_noise", schedule="fixed_power", alpha_fixed=1.0)(x * m, m, tq, eps=eps)
    assert float((q1 - q2).abs().max()) < 1e-5


# ------------------------------------------------------------------ 3. schedule LR group
def test_schedule_lr_groups():
    torch.manual_seed(0)
    model = build_model(_mc(dict(mode="negative_noise", schedule="learned_power")), N)
    spd_encoder_of(model).set_norm(MU, SD)
    opt, groups = build_optimizer(model, dict(lr=1e-3, weight_decay=0.0))
    assert len(groups) == 1 and groups[0]["contains_rho"] and groups[0]["name"] == "all"
    opt, groups = build_optimizer(model, dict(lr=1e-3, weight_decay=0.0, schedule_lr=0.01))
    rho = spd_encoder_of(model).schedule.rho
    assert [g["name"] for g in groups] == ["decoder", "schedule_rho"]
    assert groups[0]["lr"] == 1e-3 and groups[1]["lr"] == 0.01 and groups[1]["n_values"] == 1
    assert not groups[0]["contains_rho"] and groups[1]["contains_rho"]
    ids = [id(q) for g in opt.param_groups for q in g["params"]]
    assert len(ids) == len(set(ids)) == len(list(model.parameters())) and opt.param_groups[1]["params"][0] is rho
    # Adam's first step moves each parameter by ~lr: rho moves ~0.01, decoder weights ~1e-3
    with torch.no_grad():
        model.out.weight.normal_(0, 0.05)
    x = _x(8)
    m = torch.as_tensor(_fwd().mask(16))
    r0 = float(rho.detach())
    w0 = model.inp.weight.detach().clone()
    loss = ((model(x * m, m.expand_as(x), _t([16] * 8), eps=_eps(8)) - x) ** 2).mean()
    loss.backward()
    assert torch.isfinite(rho.grad) and float(rho.grad) != 0
    opt.step()
    assert abs(abs(float(rho.detach()) - r0) - 0.01) < 1e-4
    assert float((model.inp.weight.detach() - w0).abs().max()) <= 1e-3 + 1e-6
    for cfg in (dict(mode="negative_noise"), dict(mode="negative_noise", schedule="fixed_power", alpha_fixed=2.0), None):
        torch.manual_seed(0)
        mm = build_model(_mc(cfg), N)
        raises(ValueError, build_optimizer, mm, dict(lr=1e-3, schedule_lr=0.01))
    raises(ValueError, build_optimizer, model, dict(lr=1e-3, schedule_lr=0.0))
    # training run with the separate group: recorded, finite, checkpoint roundtrip
    info = _train(dict(mode="negative_noise", schedule="learned_power"), epochs=2, meta=True,
                  extra=dict(schedule_lr=0.01))
    assert info["schedule_lr"] == 0.01 and [g["lr"] for g in info["optimizer_param_groups"]] == [1e-3, 0.01]
    assert all(h["lr_by_group"] == [1e-3, 0.01] for h in info["history"])
    assert load_meta(info["_best"])["train"]["schedule_lr"] == 0.01
    re = build_model(load_meta(info["_best"])["model"]["cfg"], N)
    re.load_state_dict(info["_best"]["model_state"])
    assert check_spd_schedule(info["_best"], re)["alpha"] == info["spd"]["alpha_best_epoch"]
    base = _train(dict(mode="negative_noise", schedule="learned_power"), epochs=2)
    assert abs(info["spd"]["alpha_last"] - 1) > abs(base["spd"]["alpha_last"] - 1)    # 10x lr moves alpha further
    assert all(h["lr_by_group"] == [1e-3] for h in base["history"])


# ------------------------------------------------------------------ 4. prefix and milestones
def test_prefix_identical_and_milestones():
    enc = dict(mode="negative_noise", schedule="learned_power")
    short = _train(enc, epochs=2)
    long = _train(enc, epochs=4, extra=dict(save_epochs=[1, 2, 9]))
    for a, b in zip(short["history"], long["history"][:2]):
        for key in ("train_loss", "val_missing_rmse_norm", "batch_order_sha256", "val_per_budget", "lr_by_group"):
            assert a[key] == b[key], key
        assert a["spd"]["train_noise_sha256"] == b["spd"]["train_noise_sha256"]
        assert a["spd"]["schedule"] == b["spd"]["schedule"]
    ex2 = long["_ckpts"]["epoch_002.pt"]
    assert all(torch.equal(ex2["model_state"][k], short["_last"]["model_state"][k]) for k in ex2["model_state"])
    assert ex2["epoch"] == 2 and ex2["spd_schedule"] == short["_last"]["spd_schedule"]
    assert long["save_epochs"] == [1, 2] and long["save_epochs_excluded"] == [9]
    ms = long["milestones"]
    assert [m["epoch"] for m in ms] == [1, 2]
    for m in ms:
        vals = [h["val_missing_rmse_norm"] for h in long["history"][:m["epoch"]]]
        assert m["best_through_val_score"] == min(vals) and m["best_through_epoch"] == 1 + int(np.argmin(vals))
        assert m["exact_val_score"] == vals[-1]
        assert m["exact_alpha"] == long["spd"]["alpha_by_epoch"][m["epoch"] - 1]
        bt = long["_ckpts"][Path(m["best_through_checkpoint"]).name]
        assert bt["epoch"] == m["best_through_epoch"]
        assert long["_sha"][Path(m["best_through_checkpoint"]).name] == m["best_through_sha256"]
        assert long["_sha"][Path(m["exact_checkpoint"]).name] == m["exact_sha256"]
    vals = [h["val_missing_rmse_norm"] for h in long["history"]]
    assert long["best_epoch"] == 1 + int(np.argmin(vals)) and long["_best"]["epoch"] == long["best_epoch"]
    assert json.loads(long["_progress"])["status"] == "complete"
    assert set(long["_ckpts"]) == {"best.pt", "last.pt", "epoch_001.pt", "epoch_002.pt", "best_through_001.pt",
                                   "best_through_002.pt"}
    # default: no milestone files (v0.4 behaviour)
    assert set(short["_ckpts"]) == {"best.pt", "last.pt"} and short["milestones"] == []
    for bad in ([0], [1, 1], ["a"], [True], [1.5]):
        raises(ValueError, resolve_save_epochs, bad, 5)
    assert resolve_save_epochs([50, 5, 10, 20, 30], 20) == ([5, 10, 20], [30, 50])


# ------------------------------------------------------------------ 5/6. runner + summarizer (integration)
def _run(args, check=True):
    r = subprocess.run([sys.executable, *map(str, args)], cwd=REPO, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise AssertionError(f"command failed ({r.returncode}): {args}\n{r.stdout[-2000:]}\n{r.stderr[-3000:]}")
    return r


SYN = ["--synthetic", "--smoke", "--set", "run.progress=false", "--set", "train.device=cpu",
       "--set", "model.name=interpolation_residual", "--set", "eval.methods=[linear,pchip,direct]",
       "--set", "eval.diagnostic_max_waveforms=null", "--set", "train.max_batches_per_epoch=4",
       "--set", "eval.max_test_waveforms=32", "--set", "train.val_max_waveforms=64"]
ARMSET = {"P0": ["--set", "model.input_encoding.mode=legacy"],
          "S2": ["--set", "model.input_encoding.mode=negative_noise"]}


def test_train_only_lock_evaluate_and_summarizer_checks():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        out = ["--set", f"run.output={tmp}"]
        e = _run([RUNNER, *SYN, *out, "--train-only", "--checkpoint", "x.pt"], check=False)
        assert e.returncode != 0 and "--train-only" in e.stderr
        runs = {}
        for arm in ("P0", "S2"):
            _run([RUNNER, *SYN, *out, *ARMSET[arm], "--train-only", "--set", "train.save_epochs=[1,2]",
                  "--run-id", f"tr_{arm}"])
            rd = tmp / f"tr_{arm}"
            rs = json.loads((rd / "run_summary.json").read_text())
            assert rs["evaluation_performed"] is False and rs["n_summary_rows"] == 0
            assert not (rd / "eval").exists() and (rd / "checkpoints" / "best_through_002.pt").exists()
            assert json.loads((rd / "train_progress.json").read_text())["status"] == "complete"
            assert (rd / "data" / "subsets" / "test_eval.csv").exists()          # manifest only, no metric
            runs[arm] = rd
        targs = [SUMM, "train", "--out", tmp / "ts", "--mode", "smoke", "--epochs", 2] + \
            sum([["--run", f"{a}={p}"] for a, p in runs.items()], [])
        _run(targs)
        ck = json.loads((tmp / "ts" / "checks.json").read_text())
        assert ck["all_invariants_pass"] and ck["no_test_evaluation"] and ck["milestones_ok"] and ck["updates_ok"]
        assert ck["updates"]["P0"]["actual_total"] == 8 and ck["arm_config_matches_spec"] == {"P0": True, "S2": True}
        assert ck["train_noise_matched"] is None or "noise_arms" in ck
        assert (tmp / "ts" / "milestones.csv").exists() and (tmp / "ts" / "validation_curves.png").exists()
        # wrong epoch cap / wrong label / incomplete run -> nonzero exit
        bad = _run([SUMM, "train", "--out", tmp / "b1", "--mode", "smoke", "--epochs", 3,
                    "--run", f"P0={runs['P0']}"], check=False)
        assert bad.returncode == 1
        bad = _run([SUMM, "train", "--out", tmp / "b2", "--mode", "smoke", "--epochs", 2,
                    "--run", f"A01={runs['S2']}"], check=False)
        assert bad.returncode == 1 and json.loads((tmp / "b2" / "checks.json").read_text())["arm_configs_ok"] is False
        inc = tmp / "inc_P0"
        shutil.copytree(runs["P0"], inc)
        pr = json.loads((inc / "train_progress.json").read_text())
        (inc / "train_progress.json").write_text(json.dumps(dict(pr, status="running")))
        bad = _run([SUMM, "train", "--out", tmp / "b3", "--mode", "smoke", "--epochs", 2, "--run", f"P0={inc}"],
                   check=False)
        assert bad.returncode == 1
        bad = _run([SUMM, "lock", "--out", tmp / "b4", "--run", f"P0={inc}"], check=False)
        assert bad.returncode != 0 and "incomplete" in bad.stderr + bad.stdout
        # lock, then evaluate the locked checkpoints on test
        _run([SUMM, "lock", "--out", tmp / "lp", "--progressive", "--run", f"P0={runs['P0']}",
              "--run", f"S2={runs['S2']}"])
        assert json.loads((tmp / "lp" / "selection_manifest.json").read_text())["progressive"]["arms"] == ["P0", "S2"]
        _run([SUMM, "lock", "--out", tmp, "--run", f"P0={runs['P0']}", "--run", f"S2={runs['S2']}"])
        man = json.loads((tmp / "selection_manifest.json").read_text())
        assert set(man["arms"]) == {"P0", "S2"} and not (man.get("progressive") or {}).get("arms")
        assert man["arms"]["S2"]["best_checkpoint_sha256"] == _file_sha256(Path(man["arms"]["S2"]["best_checkpoint"]))
        relock = _run([SUMM, "lock", "--out", tmp, "--run", f"P0={runs['P0']}"], check=False)
        assert relock.returncode != 0                                            # never overwritten
        ev = []
        for arm in ("P0", "S2"):
            _run([RUNNER, *SYN, *out, *ARMSET[arm], "--set", "eval.spd_noise_draws=[0,1]", "--run-id", f"ev_{arm}",
                  "--checkpoint", man["arms"][arm]["best_checkpoint"]])
            ev += ["--eval", f"{arm}={tmp / f'ev_{arm}'}"]
        _run([SUMM, "evaluate", "--out", tmp / "es", "--mode", "smoke", "--manifest", tmp / "selection_manifest.json",
              *ev])
        ce = json.loads((tmp / "es" / "checks.json").read_text())
        assert ce["all_invariants_pass"] and ce["checkpoints_ok"] and ce["hard_dc_exact"]
        assert ce["progressive_arms_match_manifest"] is True
        bad = _run([SUMM, "evaluate", "--out", tmp / "es3", "--mode", "smoke", "--manifest",
                    tmp / "lp" / "selection_manifest.json", *ev], check=False)
        assert bad.returncode == 1                                               # planned progressive eval missing
        import csv
        pr = list(csv.DictReader(open(tmp / "es" / "paired_differences.csv")))
        assert {r["comparison"] for r in pr} == {"S2-P0"}
        nd = list(csv.DictReader(open(tmp / "es" / "paired_not_performed.csv")))
        assert any(r["comparison"] == "A01-S2" and "not evaluated" in r["reason"] for r in nd)
        ts = list(csv.DictReader(open(tmp / "es" / "test_summary.csv")))
        assert {r["draw"] for r in ts if r["arm"] == "S2"} == {"0", "1"} and \
            {r["draw"] for r in ts if r["arm"] == "P0"} == {"none"}
        assert len([r for r in ts if r["arm"] == "B"]) == len([r for r in ts if r["arm"] == "P0"]) * 2   # baselines once
        # a checkpoint that differs from the manifest is rejected
        man2 = dict(man, arms=dict(man["arms"], S2=dict(man["arms"]["S2"], best_checkpoint_sha256="0" * 64)))
        (tmp / "m2.json").write_text(json.dumps(man2))
        bad = _run([SUMM, "evaluate", "--out", tmp / "es2", "--mode", "smoke", "--manifest", tmp / "m2.json", *ev],
                   check=False)
        assert bad.returncode == 1


def test_old_summarizer_and_launcher_syntax():
    import importlib.util
    spec = importlib.util.spec_from_file_location("s04", REPO / "experiments" / "summarize_progressive_spd.py")
    s04 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s04)
    assert s04.PILOT_EXPECT["optimizer_updates"] == 445                         # v0.4 5-epoch check kept
    for sh in ("run_progressive_spd.sh", "run_progressive_spd_extended.sh"):
        r = subprocess.run(["bash", "-n", str(REPO / "scripts" / sh)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
    assert "epochs=5" in (REPO / "scripts" / "run_progressive_spd.sh").read_text()  # v0.4 default unchanged
    r = subprocess.run(["bash", str(REPO / "scripts" / "run_progressive_spd_extended.sh"), "--stage", "evaluate"],
                       capture_output=True, text=True)
    assert r.returncode == 2 and "base-suite" in r.stderr                        # refuses without a base suite


# ------------------------------------------------------------------ helpers
def _data():
    cfg = dict(max_waveforms=600, segments=list(D.SEGMENT_IDS),
               synthetic=dict(grid=20, n=N, seed=0, block_size=5, buffer=1), split=dict(fractions=[0.6, 0.2, 0.2]))
    ws = D.synthetic_waveform_set(cfg, seed=0)
    return ws, D.AffineNorm.fit(ws.x[ws.idx("train")])


def _train(enc, epochs=2, extra=None, meta=False, seed=7):
    ws, norm = _data()
    fwd = _fwd()
    torch.manual_seed(0)
    mc = _mc(enc)
    model = build_model(mc, N)
    e = spd_encoder_of(model)
    if e is not None:
        e.set_norm(norm.mean, norm.std)
    vi = ws.idx("val")
    val_eps = (noise_bank(ws_keys(ws, vi), N, seed + VAL_NOISE_SEED_OFFSET, 0, 1e-6)
               if e is not None and e.needs_eps else None)
    ct = dict(batch_size=32, epochs=epochs, lr=1e-3, max_batches_per_epoch=6, **(extra or {}))
    ck_extra = {}
    if meta:
        ck_extra = dict(meta=build_meta(model, mc, N, fwd, training_budgets(fwd, ct), ct, "log_budget", norm.to_dict(),
                                        "h", dict(source="synthetic"), seed, dict(commit=None, dirty=None)))
    with tempfile.TemporaryDirectory() as tmp:
        info = train_model(model, norm.apply(ws.x[ws.idx("train")]).astype(np.float32),
                           norm.apply(ws.x[vi]).astype(np.float32), fwd, ct, "log_budget", Path(tmp),
                           torch.device("cpu"), seed, ck_extra, LOG, val_eps=val_eps)
        cdir = Path(tmp) / "checkpoints"
        info["_ckpts"] = {p.name: torch.load(p, weights_only=True) for p in cdir.glob("*.pt")}
        info["_sha"] = {p.name: _file_sha256(p) for p in cdir.glob("*.pt")}
        info["_progress"] = (Path(tmp) / "train_progress.json").read_text()
    info["_best"], info["_last"] = info["_ckpts"]["best.pt"], info["_ckpts"]["last.pt"]
    info["_model"], info["_fwd"], info["_norm"] = model, fwd, norm
    return info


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
