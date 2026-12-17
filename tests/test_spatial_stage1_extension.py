"""Spatial Stage 1 epoch-extension tests (instruction.md §7). Synthetic arrays, a generated synthetic Stage 0
run (fixture NHF) and a synthetic Stage 1 parent run only -- no real-data numbers. Real NHF smoke:
scripts/run_spatial_stage1_extension.sh --smoke.

Run:  python tests/test_spatial_stage1_extension.py     (built-in runner; pytest not required)

Item map (§7): 4 arms / param counts / init -> test_config_arms*, test_cli_pilot*; sparse-only / mask / DC ->
test_cli_pilot* (checks.json); 100-epoch-prefix plan -> test_truncated_plan*, test_cli_pilot*; checkpoint +
optimizer serialization -> test_resume_equivalence*, test_checkpoint_identity*; resume equivalence ->
test_resume_equivalence*, test_cli_interrupt*; metrics / paired / curves -> test_curve_summary*,
test_compare_metric_rows*, test_cli_pilot*; test-read refusal -> test_reader_refuses*, test_cli_force_rebuild*;
failure handling -> test_cli_config_*, test_cli_resume_refused*, test_cli_gate*; Stage 1 regression ->
test_resumable_equals_stage1_train_arm (+ tests/test_spatial_stage1.py run by the launcher).
"""
from __future__ import annotations

import csv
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

from src.progressive.utils import load_config  # noqa: E402
from src.spatial.data import SPLIT_CODE, BlockReader, TestReadError  # noqa: E402
from src.spatial.p_residual import p_forward  # noqa: E402
from src.spatial.stage05 import load_contract  # noqa: E402
from src.spatial.stage1_data import union_index  # noqa: E402
from src.spatial.stage1_ext import (CKPT_VERSION, ResumeRefused, compare_metric_rows, curve_summary,  # noqa: E402
                                    history_core, load_checkpoint, optimizer_sha256, primary_of, state_max_abs_diff,
                                    train_arm_resumable, truncated_plan)
from src.spatial.stage1_model import build_arm_model, reference_init, spatial_param_count, state_sha256  # noqa: E402
from src.spatial.stage1_train import ArmInputs, make_plan, train_arm  # noqa: E402

CFG = load_config(REPO / "configs" / "spatial_stage1_extension.yaml")
CFG1 = load_config(REPO / "configs" / "spatial_stage1.yaml")
TMP = Path(tempfile.mkdtemp(prefix="spatial1ext_test_"))
CLI = str(REPO / "experiments" / "spatial_stage1_extension.py")
CLI1 = str(REPO / "experiments" / "spatial_stage1.py")
CPU = torch.device("cpu")
LOG = logging.getLogger("spatial1ext_test")
N_SYN = 160
_S: dict = {}


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return e
    raise AssertionError(f"{getattr(fn, '__name__', fn)} did not raise {exc.__name__}")


def _csv(p):
    return list(csv.DictReader(open(p)))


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


def _small(ctx: str, hidden=16, seed=42):
    cfg_m = dict(CFG["model"], hidden=hidden)
    ref = reference_init(cfg_m, N_SYN, seed)
    return build_arm_model(ctx, hidden, cfg_m, N_SYN, seed, ref)


def _toy(ctx: str, m=40, seed=5):
    """(train ArmInputs, val ArmInputs, plan, fwd, masks, train budgets) for a tiny CPU problem."""
    fwd = _fwd()
    tb = [int(k) for k in fwd.schedule.budgets if int(k) < N_SYN]
    masks = {k: fwd.mask(k) for k in sorted(set(tb) | {16, 32})}
    u, _ = union_index(masks)
    xtr, xva = _smooth(m, N_SYN, seed), _smooth(12, N_SYN, seed + 1)
    ctr = cva = None
    if ctx != "none":
        rng = np.random.default_rng(seed + 2)
        ctr = (xtr[:, None, u] + 0.1 * rng.normal(size=(m, 8, u.size))).astype(np.float32)
        cva = (xva[:, None, u] + 0.1 * rng.normal(size=(12, 8, u.size))).astype(np.float32)
    return (ArmInputs(xtr, ctr, u, CPU), ArmInputs(xva, cva, u, CPU), tb, fwd, masks)


TR = dict(batch_size=16, lr=1e-3, weight_decay=0.0, grad_clip=1.0, loss="full_mse", loss_after_dc=False)


# ---------------------------------------------------------------------------- unit: config / plan / helpers
def test_config_arms_counts_and_fixed_keys():
    ids = [a["id"] for a in CFG["arms"]]
    assert ids == ["SP-B0", "SP-CONCAT-S1", "SP-CONCAT-S4", "SP-CONCAT-S16"]
    m = CFG["model"]
    dims = (int(m["depth"]), int(m["cond_dim"]), int(m["n_freq"]))
    assert spatial_param_count(612, 128, *dims, "none", m["cond"]) == 428356
    assert spatial_param_count(612, 128, *dims, "concat", m["cond"]) == 1055044
    tr = CFG["train"]
    assert tr["epochs"] == 300 and tr["primary_epoch"] == 300 and tr["save_epochs"] == [25, 50, 100, 150, 200, 250, 300]
    assert CFG["eval"]["primary"] == [16, 32] and CFG["eval"]["budgets"] == [16, 32, 64, 128]
    assert CFG["bootstrap"] == dict(seed=42, draws=2000, block_size=64)
    # the fixed settings equal the Stage 1 config (the parent's resolved config is checked at prepare)
    for k in ("model", "forward"):
        assert CFG[k] == CFG1[k], k
    for k in ("plan_seed", "batch_size", "lr", "weight_decay", "grad_clip", "loss", "loss_after_dc",
              "include_full_budget", "max_batches_per_epoch", "deterministic", "cpu_threads", "device"):
        assert CFG["train"][k] == CFG1["train"][k], k
    assert CFG["seed"] == CFG1["seed"] == 42
    assert {tuple(c) for c in CFG["comparisons"]} == {
        ("SP-CONCAT-S1", "SP-B0"), ("SP-CONCAT-S4", "SP-B0"), ("SP-CONCAT-S16", "SP-B0"),
        ("SP-CONCAT-S4", "SP-CONCAT-S1"), ("SP-CONCAT-S16", "SP-CONCAT-S1"), ("SP-CONCAT-S16", "SP-CONCAT-S4")}


def test_truncated_plan_prefix_equals_shorter_plan():
    """The 300-epoch plan's first 100 epochs are the 100-epoch plan (same generator, never re-seeded)."""
    long, short = make_plan(50, 16, 5, [128, 64, 32, 16], 42), make_plan(50, 16, 2, [128, 64, 32, 16], 42)
    tp = truncated_plan(long, 2)
    assert tp.sha256 == short.sha256 and tp.epoch_sha256 == short.epoch_sha256 and tp.n_updates == short.n_updates
    for e1, e2 in zip(tp.epochs, short.epochs):
        for (r1, j1), (r2, j2) in zip(e1, e2):
            assert np.array_equal(r1, r2) and np.array_equal(j1, j2)
    assert long.sha256 != short.sha256
    assert truncated_plan(make_plan(50, 16, 5, [128, 64, 32, 16], 43), 2).sha256 != short.sha256


def test_curve_summary_definitions():
    hist = [dict(epoch=e, val_logging_missing_rmse_norm=10.0 - 0.5 * e, train_loss_norm=1.0) for e in range(1, 13)]
    rows = {(r["metric"], r["window"]): r for r in curve_summary(hist, (10, 25))}
    r = rows[("val_logging_missing_rmse_norm", 10)]
    assert r["window_effective"] == 10 and r["last_epoch"] == 12 and r["last"] == 4.0
    assert abs(r["slope_per_epoch"] + 0.5) < 1e-12 and r["change"] == 4.0 - 9.0      # v[12] - v[2]
    assert r["best_epoch_in_window"] == 12 and r["min"] == 4.0 and r["max"] == 8.5
    r25 = rows[("val_logging_missing_rmse_norm", 25)]
    assert r25["window_effective"] == 12 and r25["change"] is None                 # no epoch before the window
    assert rows[("train_loss_norm", 10)]["std"] == 0.0


def test_compare_metric_rows_primary_of_and_state_diff():
    ref = [dict(split="val", K="16", stratum="all", missing_rmse="0.5", missing_mae="0.4", full_rmse="0.3",
                mean_wave_missing_rmse="0.45")]
    ours = [dict(split="val", K=16, stratum="all", missing_rmse=0.5, missing_mae=0.4, full_rmse=0.3,
                 mean_wave_missing_rmse=0.45)]
    c = compare_metric_rows(ours, ref)
    assert c["exact"] and c["n_values"] == 4 and c["max_abs_diff"] == 0.0
    ours2 = [dict(ours[0], missing_rmse=0.5 * (1 + 1e-5))]
    c2 = compare_metric_rows(ours2, ref)
    assert not c2["exact"] and abs(c2["max_rel_diff"] - 1e-5) < 1e-9
    c3 = compare_metric_rows(ours + [dict(ours[0], K=32)], ref)
    assert not c3["exact"] and c3["missing_rows"] == [["val", 32, "all"]]
    assert not compare_metric_rows([], ref)["exact"]                              # nothing compared != exact
    rows = [dict(arm="A", split="val", stratum="all", K=k, epoch=3, missing_rmse=v) for k, v in ((16, 2.0), (32, 4.0))]
    assert primary_of(rows, "A", "val", 3, [16, 32]) == 3.0
    assert primary_of(rows, "A", "val", 4, [16, 32]) is None and primary_of(rows, "A", "val", 3, [16, 64]) is None
    a = {"w": torch.zeros(3), "b": torch.ones(2)}
    b = {"w": torch.tensor([0.0, 0.25, 0.0]), "b": torch.ones(2)}
    assert state_max_abs_diff(a, b) == dict(same_keys=True, max_abs_diff=0.25)
    assert state_max_abs_diff(a, {"b": b["b"], "w": b["w"]})["same_keys"] is False


# ---------------------------------------------------------------------------- unit: training / checkpoints
def test_resumable_equals_stage1_train_arm():
    """Uninterrupted train_arm_resumable == the Stage 1 train_arm (same plan / init): weights, losses,
    validation logging and batch hashes, bit for bit (center-only and concat)."""
    for ctx in ("none", "concat"):
        tin, vin, tb, fwd, masks = _toy(ctx)
        plan = make_plan(40, 16, 3, tb, 7)
        a, _ = _small(ctx)
        b, _ = _small(ctx)
        assert state_sha256(a.state_dict()) == state_sha256(b.state_dict())
        ra = train_arm(a, "X", tin, vin, plan, fwd, dict(TR, save_epochs=[2, 3]), "log_budget", [16, 32], masks,
                       TMP / f"ta_{ctx}", lambda m, e: None, LOG)
        rb = train_arm_resumable(b, "X", tin, vin, plan, fwd, TR, "log_budget", [16, 32], masks, TMP / f"tb_{ctx}",
                                 [2, 3], lambda m, e: None, LOG, dict(arm="X"))
        assert rb["complete"] and rb["epochs_done"] == 3 and rb["updates"] == ra["updates"] == plan.n_updates
        assert rb["consumed_plan_sha256"] == ra["consumed_plan_sha256"] == plan.sha256
        assert state_sha256(a.state_dict()) == state_sha256(b.state_dict()), ctx
        for e in (2, 3):
            assert rb["checkpoints"][e]["weights_sha256"] == ra["checkpoints"][e]["weights_sha256"]
        keys = ("epoch", "batches", "updates_total", "train_loss_norm", "val_logging_missing_rmse_norm",
                "val_K16_norm", "val_K32_norm", "batch_order_sha256", "plan_epoch_sha256_match")
        for ha, hb in zip(ra["history"], rb["history"]):
            assert all(ha[k] == hb[k] for k in keys), ctx


def test_resume_equivalence_and_optimizer_serialization():
    """Stop after epoch 2, rebuild a fresh model, resume from last.pt: final / milestone weights, AdamW
    state and history equal the uninterrupted run. Checkpoints hold a complete AdamW state."""
    tin, vin, tb, fwd, masks = _toy("concat")
    plan = make_plan(40, 16, 4, tb, 7)
    ident = dict(arm="X", run="t", plan_sha256=plan.sha256)
    seen_a, seen_b = [], []
    a, _ = _small("concat")
    ra = train_arm_resumable(a, "X", tin, vin, plan, fwd, TR, "log_budget", [16, 32], masks, TMP / "ra", [2, 4],
                             lambda m, e: seen_a.append(e), LOG, ident)
    b, _ = _small("concat")
    rb1 = train_arm_resumable(b, "X", tin, vin, plan, fwd, TR, "log_budget", [16, 32], masks, TMP / "rb", [2, 4],
                              lambda m, e: seen_b.append(e), LOG, ident, stop_after_epoch=2)
    assert not rb1["complete"] and rb1["epochs_done"] == 2 and rb1["consumed_plan_sha256"] is None
    ck = load_checkpoint(TMP / "rb" / "last.pt", ident, CPU)
    assert ck["version"] == CKPT_VERSION and ck["epoch"] == 2 and ck["plan_cursor"]["next_epoch"] == 3
    assert ck["updates"] == sum(len(x) for x in plan.epochs[:2])
    osd = ck["optimizer_state"]
    n_tensors = len(list(b.parameters()))
    assert len(osd["state"]) == n_tensors
    for st in osd["state"].values():
        assert {"step", "exp_avg", "exp_avg_sq"} <= set(st) and float(st["step"]) == ck["updates"]
    assert osd["param_groups"][0]["lr"] == TR["lr"] and osd["param_groups"][0]["weight_decay"] == 0.0
    assert ck["checkpoints"][2]["optimizer"]["complete"] and ck["checkpoints"][2]["optimizer"]["step_max"] == ck["updates"]
    assert ck["rng"]["torch_cpu"].dtype == torch.uint8                          # RNG stays a CPU ByteTensor
    c, _ = _small("concat")                                                   # fresh process-equivalent model
    with torch.no_grad():
        for p in c.parameters():
            p.add_(1.0)                                                       # resume must overwrite everything
    rb2 = train_arm_resumable(c, "X", tin, vin, plan, fwd, TR, "log_budget", [16, 32], masks, TMP / "rb", [2, 4],
                              lambda m, e: seen_b.append(e), LOG, ident, resume=ck)
    assert rb2["complete"] and rb2["resumed_from"] == 2 and rb2["consumed_plan_sha256"] == plan.sha256
    assert seen_a == [2, 4] and seen_b == [2, 4]
    assert state_sha256(a.state_dict()) == state_sha256(c.state_dict())
    for e in (2, 4):
        assert ra["checkpoints"][e]["weights_sha256"] == rb2["checkpoints"][e]["weights_sha256"]
        assert ra["checkpoints"][e]["optimizer_sha256"] == rb2["checkpoints"][e]["optimizer_sha256"]
    assert history_core(ra["history"]) == history_core(rb2["history"])
    assert rb2["history"][2]["resumed_at_epoch"] == 2 and ra["history"][2]["resumed_at_epoch"] is None
    fa = torch.load(TMP / "ra" / "last.pt", map_location="cpu", weights_only=False)
    fb = torch.load(TMP / "rb" / "last.pt", map_location="cpu", weights_only=False)
    assert optimizer_sha256(fa["optimizer_state"]) == optimizer_sha256(fb["optimizer_state"])
    assert not list((TMP / "rb").glob("*.tmp"))                                # atomic writes left no temp file


def test_checkpoint_identity_and_plan_refusal():
    tin, vin, tb, fwd, masks = _toy("none")
    plan = make_plan(40, 16, 3, tb, 7)
    ident = dict(arm="X", config_sha256="c1", plan_sha256=plan.sha256)
    m, _ = _small("none")
    train_arm_resumable(m, "X", tin, vin, plan, fwd, TR, "log_budget", [16], masks, TMP / "idr", [2],
                        lambda mm, e: None, LOG, ident, stop_after_epoch=1)
    p = TMP / "idr" / "last.pt"
    e = raises(ResumeRefused, load_checkpoint, p, dict(ident, config_sha256="c2"), CPU)
    assert "config_sha256" in str(e)
    raises(ResumeRefused, load_checkpoint, p, dict(ident, extra=1), CPU)
    ck = load_checkpoint(p, ident, CPU)
    other = make_plan(40, 16, 3, tb, 8)                                        # a different plan: refused on resume
    m2, _ = _small("none")
    raises(ResumeRefused, train_arm_resumable, m2, "X", tin, vin, other, fwd, TR, "log_budget", [16], masks,
           TMP / "idr2", [2], lambda mm, e: None, LOG, ident, resume=ck)
    torch.save(dict(model_state={}, epoch=1), TMP / "idr" / "stage1_style.pt")   # Stage 1 checkpoint: not resumable
    raises(ResumeRefused, load_checkpoint, TMP / "idr" / "stage1_style.pt", ident, CPU)


# ---------------------------------------------------------------------------- synthetic parent + CLI
def stage0_run() -> Path:
    if "s0" not in _S:
        out, raw = TMP / "s0", TMP / "s0raw"
        r = subprocess.run([sys.executable, str(REPO / "experiments" / "spatial_stage0.py"), "--mode", "smoke",
                            "--source", "synthetic", "--run-id", "s0syn", "--set", f"run.output={out}",
                            "--set", f"run.raw_output={raw}", "--set", "sampling.smoke.train_groups=16",
                            "--set", "sampling.smoke.val_groups=8"], capture_output=True, text=True, cwd=REPO)
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        _S["s0"] = out / "s0syn"
    return _S["s0"]


STRIDE = {1: 1, 4: 2, 16: 3}                       # synthetic 96 x 96 grid: local strides remapped


def _remap(arms):
    out = []
    for a in arms:
        a = dict(a)
        if a.get("source") == "local":
            s = STRIDE[int(a["stride"])]
            a["id"] = a["id"].replace(f"-S{a['stride']}", f"-S{s}")
            a["stride"] = s
        out.append(a)
    return out


EXT_ARMS = _remap(CFG["arms"])
REN = {a["id"]: b["id"] for a, b in zip(CFG["arms"], EXT_ARMS)}
EXT_COMPS = [[REN[a], REN[r]] for a, r in CFG["comparisons"]]
COMMON = ["bootstrap.block_size=16", "bootstrap.draws=50", "train.device=cpu", "train.batch_size=16",
          "train.eval_batch=64"]
PARENT_SETS = COMMON + ["selection.strides=[1,2,3]", f"arms={json.dumps(EXT_ARMS)}", "selection.random.min_chebyshev=8",
                        "selection.targets.train=24", "selection.targets.val=12", "selection.example_centers=2",
                        "figures.example_arms=[SP-B0,SP-CONCAT-S1]"]


def parent_run() -> Path:
    """Synthetic Stage 1 parent (smoke mode: 2 epochs, milestones 1 / 2) with the 4 extension arms."""
    if "err" in _S:
        raise AssertionError(f"synthetic parent failed earlier: {_S['err']}")
    if "parent" not in _S:
        out, raw = TMP / "p1", TMP / "p1raw"
        args = [sys.executable, CLI1, "--mode", "smoke", "--run-id", "par", "--set", f"stage0.run_dir={stage0_run()}",
                "--set", f"run.output={out}", "--set", f"run.raw_output={raw}"]
        for s in PARENT_SETS:
            args += ["--set", s]
        r = subprocess.run(args, capture_output=True, text=True, cwd=REPO)
        if r.returncode != 0:
            _S["err"] = f"rc={r.returncode}"
            raise AssertionError(f"rc={r.returncode}\n" + r.stdout[-3000:] + r.stderr[-4000:])
        st = json.loads((out / "par" / "run_state.json").read_text())
        assert st["status"] == "complete", st
        _S["parent"] = out / "par"
    return _S["parent"]


def ext_sets(*dicts, **extra) -> list[str]:
    """Extension overrides for the synthetic parent; later dicts / keywords win."""
    merged = {}
    for d in dicts + (extra,):
        merged.update(d)
    s = COMMON + [f"parent.run_dir={parent_run()}", "parent.expected.data_sha256=null",
                  "parent.expected.plan_sha256=null", "parent.commit=null", f"arms={json.dumps(EXT_ARMS)}",
                  f"comparisons={json.dumps(EXT_COMPS)}", "smoke.train_groups=8", "smoke.val_groups=4"]
    return s + [f"{k}={v}" for k, v in merged.items()]


PILOT = dict(**{"train.epochs": 4, "train.save_epochs": "[1,2,3,4]", "train.primary_epoch": 4})
OUT, RAW = TMP / "ext", TMP / "extraw"


def _cli(*extra, rid=None, expect=0, sets=None):
    args = [sys.executable, CLI, "--set", f"run.output={OUT}", "--set", f"run.raw_output={RAW}"]
    for s in (ext_sets(PILOT) if sets is None else sets):
        args += ["--set", s]
    args += list(extra) + (["--run-id", rid] if rid else [])
    r = subprocess.run(args, capture_output=True, text=True, cwd=REPO)
    assert r.returncode == expect, f"rc={r.returncode} (expected {expect})\n" + r.stdout[-3000:] + r.stderr[-4000:]
    return r


def _pilot_run() -> Path:
    if "pe" in _S:
        raise AssertionError(f"synthetic pilot run failed earlier: {_S['pe']}")
    if "pilot" not in _S:
        try:
            _cli("--mode", "pilot", rid="p")
        except AssertionError as e:
            _S["pe"] = str(e)[:200]
            raise
        _S["pilot"] = OUT / "p"
    return _S["pilot"]


def test_reader_refuses_test_blocks():
    ct = load_contract(stage0_run(), REPO)
    reader = BlockReader(ct.path, ct.info, ct.segments, ct.labels, (SPLIT_CODE["train"], SPLIT_CODE["val"]), 64,
                         "drop_position")
    test_blocks = np.flatnonzero(ct.labels.ravel() == SPLIT_CODE["test"])
    assert test_blocks.size > 0
    raises(TestReadError, reader.ensure, test_blocks[:3])
    assert reader.stats["refused_requests"] >= 1
    reader.close()


def test_cli_pilot_prefix_reproduction_and_outputs():
    """Pilot path on the synthetic parent (2 parent epochs): epochs 1-2 reproduce the parent's weights and
    metrics exactly (CPU); LIN / PCHIP equal the parent; all checks and outputs present."""
    d = _pilot_run()
    par = parent_run()
    ck = json.loads((d / "checks.json").read_text())
    assert ck["all_invariants_pass"] is True and ck["status"] == "complete", ck.get("failed")
    for k in ("parent_contract_ok", "parent_data_sha_expected", "parent_complete", "config_matches_parent",
              "arm_strides_in_parent", "normalization_recomputed_equal", "plan_prefix_digest_ok", "plan_prefix_history_ok",
              "init_matches_parent", "no_test_waveform_read", "run_plan_prefix_ok", "all_milestones_complete",
              "same_plan_all_arms", "init_matches_parent_trained", "same_hidden_init_equal", "context_columns_zero_init",
              "param_counts_match", "checkpoints_complete", "sparse_only", "hard_dc_exact", "metrics_finite",
              "baselines_match_parent", "required_outputs_present"):
        assert ck[k] is True, k
    rep = ck["reproduction"]
    assert sorted(rep["prefix_weights_exact"]) == sorted(f"{a['id']}@{e}" for a in EXT_ARMS for e in (1, 2))
    assert rep["prefix_weights_differ"] == [] and rep["prefix_metrics_within_tolerance"] is True
    assert rep["prefix_metrics_max_rel_diff"] == 0.0
    pst = json.loads((par / "run_state.json").read_text())
    plan = json.loads((d / "data" / "training_plan.json").read_text())
    assert plan["parent_prefix_digest"] == pst["plan_sha256"] and len(plan["epoch_sha256"]) == 4
    for a in EXT_ARMS:
        s = json.loads((d / "models" / "arms" / f"{a['id']}.json").read_text())
        p = json.loads((par / "models" / "arms" / f"{a['id']}.json").read_text())
        assert s["init_sha256"] == p["init_sha256"] and s["n_params"] == p["n_params"]
        assert s["milestones_done"] == [1, 2, 3, 4] and s["updates"] == plan["n_updates"]
        for e in ("1", "2"):
            assert s["checkpoints"][e]["weights_sha256"] == p["checkpoints"][e]["weights_sha256"]
        ph = _csv(par / "training" / "arms" / f"{a['id']}_history.csv")
        eh = _csv(d / "training" / "arms" / f"{a['id']}_history.csv")
        for r_p, r_e in zip(ph, eh[:2]):
            assert r_p["batch_order_sha256"] == r_e["batch_order_sha256"]
            assert r_p["train_loss_norm"] == r_e["train_loss_norm"]
            assert r_p["val_logging_missing_rmse_norm"] == r_e["val_logging_missing_rmse_norm"]
    bvp = json.loads((d / "eval" / "baselines_vs_parent.json").read_text())
    assert bvp["LIN"]["exact"] and bvp["PCHIP"]["exact"]
    met = _csv(d / "eval" / "metrics.csv")
    assert {r["split"] for r in met} == {"train", "val"}                          # no test split anywhere
    assert {int(r["epoch"]) for r in met if r["status"] == "ok"} == {1, 2, 3, 4}
    paired = _csv(d / "eval" / "paired_summary.csv")
    assert {(r["arm"], r["reference"]) for r in paired} == {tuple(c) for c in EXT_COMPS}
    assert {int(r["epoch"]) for r in paired} == {1, 2, 3, 4}
    prog = _csv(d / "eval" / "arm_progress.csv")
    for r in prog:
        if r["val_primary_mV"] and r["train_primary_mV"]:
            assert abs(float(r["gap_val_minus_train_mV"]) - (float(r["val_primary_mV"]) - float(r["train_primary_mV"]))) < 1e-9
    cs = _csv(d / "eval" / "curve_summary.csv")
    assert {int(r["window"]) for r in cs} == {10, 25} and all(int(r["window_effective"]) == 4 for r in cs)
    ck_rows = _csv(d / "training" / "checkpoints.csv")
    assert len(ck_rows) == 4 * len(EXT_ARMS) and all(r["optimizer_complete"] == "True" for r in ck_rows)
    raw = Path(json.loads((d / "run_state.json").read_text())["raw_dir"])
    for a in EXT_ARMS:
        assert (raw / "arms" / a["id"] / "checkpoints" / "last.pt").is_file()
    assert "SMOKE" not in (d / "summary.md").read_text()
    for f in ("01_learning_curves", "02_milestone_primary_rmse", "03_rmse_by_K", "04_paired_differences",
              "05_train_val_gap"):
        assert (d / "figures" / f"{f}.png").stat().st_size > 0


def test_cli_interrupt_resume_identical_and_compare_runs():
    a = _pilot_run()
    _cli("--mode", "pilot", "--stop-after-epoch", "2", rid="q")
    q = OUT / "q"
    st = json.loads((q / "run_state.json").read_text())
    first = EXT_ARMS[0]["id"]
    assert st["status"] == "partial" and st["arms_progress"] == {first: {"epochs_done": 2}} and not st["arms_done"]
    assert not (q / "checks.json").exists()
    _cli("--mode", "pilot", "--arms", first, "--stop-after-epoch", "3", "--resume", str(q), sets=ext_sets(PILOT))
    st = json.loads((q / "run_state.json").read_text())
    assert st["arms_progress"] == {first: {"epochs_done": 3}}
    _cli("--mode", "pilot", "--resume", str(q))
    ck = json.loads((q / "checks.json").read_text())
    assert ck["all_invariants_pass"] is True and ck["status"] == "complete"
    s = json.loads((q / "models" / "arms" / f"{first}.json").read_text())
    assert s["resumed_from_epoch"] == 3
    h = _csv(q / "training" / "arms" / f"{first}_history.csv")
    assert [r["resumed_at_epoch"] for r in h] == ["NA", "NA", "2", "3"]
    r = subprocess.run([sys.executable, CLI, "--compare-runs", str(a), str(q)], capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
    rep = json.loads(r.stdout)
    assert rep["identical"] is True and len(rep["arms"]) == len(EXT_ARMS)
    # nothing new to do: a further resume keeps the complete status
    _cli("--mode", "pilot", "--resume", str(q))
    assert json.loads((q / "run_state.json").read_text())["status"] == "complete"


def test_cli_compare_runs_detects_difference():
    a = _pilot_run()
    _cli("--mode", "pilot", "--arms", EXT_ARMS[0]["id"], rid="lr2",
         sets=ext_sets(PILOT, {"train.max_batches_per_epoch": 1}), expect=3)   # fixed-key change: blocker
    st = json.loads((OUT / "lr2" / "run_state.json").read_text())
    assert st["status"] == "failed" and not st["arms_done"]
    ck = json.loads((OUT / "lr2" / "checks.json").read_text())
    assert ck["config_matches_parent"] is False and ck["all_invariants_pass"] is False
    pc = json.loads((OUT / "lr2" / "data" / "parent_contract.json").read_text())
    assert "train.max_batches_per_epoch" in pc["config_differences"]
    r = subprocess.run([sys.executable, CLI, "--compare-runs", str(a), str(OUT / "lr2")], capture_output=True, text=True,
                       cwd=REPO)
    assert r.returncode == 4 and json.loads(r.stdout)["identical"] is False


def test_cli_resume_refused_on_config_change():
    _pilot_run()
    _cli("--mode", "pilot", "--stage", "prepare", rid="rr")
    r = _cli("--mode", "pilot", "--resume", str(OUT / "rr"), sets=ext_sets(PILOT, {"train.eval_batch": 32}), expect=4)
    assert "resume refused" in r.stdout
    r = _cli("--mode", "smoke", "--resume", str(OUT / "rr"), expect=4)
    assert "mode" in r.stdout
    assert json.loads((OUT / "rr" / "run_state.json").read_text())["completed"] == ["prepare"]


def test_cli_config_errors_create_no_run():
    parent_run()
    before = set(OUT.glob("*")) if OUT.exists() else set()
    wm = [dict(EXT_ARMS[0]), dict(id="SP-WMEAN-S1", context="wmean", source="local", stride=1)]
    _cli("--mode", "pilot", rid="bad1", sets=ext_sets(PILOT, arms=json.dumps(wm)), expect=2)
    _cli("--mode", "pilot", "--arms", "SP-NOPE", rid="bad2", expect=2)
    _cli("--mode", "pilot", rid="bad3", sets=ext_sets(PILOT, {"train.primary_epoch": 5}), expect=2)
    after = set(OUT.glob("*")) if OUT.exists() else set()
    assert after == before and not (RAW / "bad1").exists()


def test_cli_blocker_on_wrong_expected_digest():
    _cli("--mode", "pilot", "--stage", "prepare", rid="dig",
         sets=ext_sets(PILOT, {"parent.expected.data_sha256": "0" * 64}), expect=3)
    ck = json.loads((OUT / "dig" / "checks.json").read_text())
    assert ck["parent_data_sha_expected"] is False and "blocker" in ck
    _cli("--mode", "pilot", "--stage", "prepare", rid="pln",
         sets=ext_sets(PILOT, {"parent.expected.plan_sha256": "0" * 64}), expect=3)
    assert json.loads((OUT / "pln" / "checks.json").read_text())["plan_prefix_digest_ok"] is False
    _cli("--mode", "pilot", "--stage", "prepare", rid="sd", sets=ext_sets(PILOT, seed=7), expect=3)
    ck = json.loads((OUT / "sd" / "checks.json").read_text())
    assert ck["config_matches_parent"] is False and ck["init_matches_parent"] is False


def test_cli_force_rebuild_digest_and_no_test_read():
    """Parent raw cache ignored: arrays rebuilt from the parent manifests (train / val blocks only) and the
    parent data digest is re-verified (P1.Prepared)."""
    parent_run()
    _cli("--mode", "pilot", "--stage", "prepare", rid="rb", sets=ext_sets(PILOT, {"parent.force_rebuild": "true"}))
    pc = json.loads((OUT / "rb" / "data" / "parent_contract.json").read_text())
    assert pc["arrays_source"] == "rebuilt_from_parent_manifests"
    assert pc["reader_stats"]["refused_requests"] == 0 and pc["reader_stats"]["only_train_val"] is True
    pst = json.loads((parent_run() / "run_state.json").read_text())
    assert pc["parent_data_sha256"] == pst["data_sha256"] == pc["expected_data_sha256"]
    ck = json.loads((OUT / "rb" / "data" / "prepare_checks.json").read_text())
    assert all(v is True for v in ck.values()), ck
    raw = Path(json.loads((OUT / "rb" / "run_state.json").read_text())["raw_dir"])
    for sp in ("train", "val"):
        assert (raw / "parent_rebuild" / "data" / f"{sp}.npz").is_file()
    assert not (raw / "parent_rebuild" / "data" / "test.npz").exists()


def test_cli_smoke_probe_and_gate():
    parent_run()
    _cli("--mode", "smoke", rid="s", sets=ext_sets())
    d = OUT / "s"
    ck = json.loads((d / "checks.json").read_text())
    assert ck["all_invariants_pass"] is True and ck["status"] == "complete", ck.get("failed")
    assert ck["prefix_probe_plan_match"] is True and ck["reproduction"]["probe_exact"] is True
    sub = json.loads((d / "data" / "smoke_subset.json").read_text())
    assert len(sub["groups"]["train"]) == 8 and len(sub["groups"]["val"]) == 4
    assert "SMOKE" in (d / "summary.md").read_text()
    r = subprocess.run([sys.executable, CLI, "--verify-gate", str(d)], capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 0 and json.loads(r.stdout)["valid"] is True, r.stdout
    for bad in (OUT / "p",):                                                  # a pilot run is not a gate
        if bad.exists():
            r = subprocess.run([sys.executable, CLI, "--verify-gate", str(bad)], capture_output=True, text=True, cwd=REPO)
            assert r.returncode == 4
    _cli("--mode", "smoke", "--stop-after-epoch", "1", rid="sp", sets=ext_sets())
    r = subprocess.run([sys.executable, CLI, "--verify-gate", str(OUT / "sp")], capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 4 and json.loads(r.stdout)["status"] == "partial"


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
