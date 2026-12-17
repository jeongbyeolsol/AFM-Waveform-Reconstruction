"""Spatial Stage 2 (multi-scale concatenation) tests (instruction.md §8). Synthetic arrays, a generated synthetic
Stage 0 run (fixture NHF), a synthetic Stage 1 parent and a synthetic epoch-extension run only -- no real-data
numbers. Real NHF: scripts/run_spatial_stage2.sh --smoke and --pilot --stage prepare.

Run:  python tests/test_spatial_stage2.py     (built-in runner; pytest not required)

Item map (§8): offsets / geometry / split purity -> test_config_*, test_geometry_checks*, test_input_position*,
test_cli_*; contract / plan / mismatch / QC blocker / no test read -> test_qc_*, test_reader_*, test_cli_blockers*;
params / init / zero projection / initial output / slot order / gradients -> test_model_*, test_gradient_*;
mask leak / DC / F-B / all K -> test_mask_leak*; checkpoint / resume -> test_resume_*, test_cli_interrupt*;
paired metrics / references / outputs / gate -> test_cli_pilot_*, test_cli_gate*.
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

from src.progressive.forward import budget_code  # noqa: E402
from src.progressive.utils import load_config  # noqa: E402
from src.spatial.data import SPLIT_CODE, BlockReader, TestReadError  # noqa: E402
from src.spatial.p_residual import p_forward  # noqa: E402
from src.spatial.stage05 import load_contract  # noqa: E402
from src.spatial.stage1_data import stride_offsets, union_index  # noqa: E402
from src.spatial.stage1_ext import history_core, load_checkpoint, train_arm_resumable  # noqa: E402
from src.spatial.stage1_model import build_arm_model, reference_init, spatial_param_count, state_sha256  # noqa: E402
from src.spatial.stage1_train import ArmInputs, evaluate, make_plan, sparse_only_check  # noqa: E402
from src.spatial.stage2 import (EXT16_OFFSETS, N_SLOTS, arm_offsets, build_ms_model, geometry_checks,  # noqa: E402
                                initial_output_equals_p, input_position_checks, qc_new_positions)

CFG = load_config(REPO / "configs" / "spatial_stage2.yaml")
CFGX = load_config(REPO / "configs" / "spatial_stage1_extension.yaml")
TMP = Path(tempfile.mkdtemp(prefix="spatial2_test_"))
CLI = str(REPO / "experiments" / "spatial_stage2.py")
CLI1 = str(REPO / "experiments" / "spatial_stage1.py")
CLIX = str(REPO / "experiments" / "spatial_stage1_extension.py")
CPU = torch.device("cpu")
LOG = logging.getLogger("spatial2_test")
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
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n)
    a = rng.normal(size=(m, 4, 1))
    f = rng.uniform(0.5, 4.0, size=(m, 4, 1))
    ph = rng.uniform(0, 2 * np.pi, size=(m, 4, 1))
    return (a * np.sin(2 * np.pi * f * t[None, None] + ph)).sum(1).astype(np.float32)


def _cfg_m(hidden=16):
    return dict(CFG["model"], hidden=hidden)


def _toy16(m=40, seed=5):
    fwd = _fwd()
    tb = [int(k) for k in fwd.schedule.budgets if int(k) < N_SYN]
    masks = {k: fwd.mask(k) for k in sorted(set(tb) | {16, 32, 64, 128})}
    u, _ = union_index(masks)
    xtr, xva = _smooth(m, N_SYN, seed), _smooth(12, N_SYN, seed + 1)
    rng = np.random.default_rng(seed + 2)
    ctr = (xtr[:, None, u] + 0.1 * rng.normal(size=(m, N_SLOTS, u.size))).astype(np.float32)
    cva = (xva[:, None, u] + 0.1 * rng.normal(size=(12, N_SLOTS, u.size))).astype(np.float32)
    return ArmInputs(xtr, ctr, u, CPU), ArmInputs(xva, cva, u, CPU), tb, fwd, masks, xva


TR = dict(batch_size=16, lr=1e-3, weight_decay=0.0, grad_clip=1.0, loss="full_mse", loss_after_dc=False)


# ---------------------------------------------------------------------------- config / geometry
def test_config_geometry_and_param_counts():
    ids = [a["id"] for a in CFG["arms"]]
    assert ids == ["MS-CONCAT-S4-S16", "MS-CONCAT-S16-EXT"]
    ext = np.asarray(CFG["geometry"]["ext_offsets"])
    assert np.array_equal(ext, EXT16_OFFSETS)
    assert [tuple(v) for v in ext] == [(-16, -8), (-16, 8), (-8, -16), (-8, 16), (8, -16), (8, 16), (16, -8), (16, 8)]
    ms, ex = (arm_offsets(a["slots"], ext) for a in CFG["arms"])
    assert np.array_equal(ms[:8], stride_offsets(16)) and np.array_equal(ex[:8], stride_offsets(16))
    assert np.array_equal(ms[8:], stride_offsets(4)) and np.array_equal(ex[8:], ext)
    for off in (ms, ex):
        assert off.shape == (16, 2) and len({tuple(v) for v in off}) == 16 and np.abs(off).max(1).min() > 0
    assert np.abs(ex).max(1).tolist() == [16] * 16 and np.abs(ms).max() == 16
    g = geometry_checks(CFG["arms"], ext, 16)
    assert g["geometry_ok"] and g["common_first8"] and g["ext"]["lexicographic"]
    m = CFG["model"]
    dims = (int(m["depth"]), int(m["cond_dim"]), int(m["n_freq"]))
    assert spatial_param_count(612, 128, *dims, "concat", m["cond"], n_slots=16) == 1681732
    assert spatial_param_count(612, 128, *dims, "concat", m["cond"]) == 1055044
    assert spatial_param_count(612, 128, *dims, "none", m["cond"]) == 428356
    assert 1681732 - 1055044 == 626688 and 128 * 16 * 612 == 1253376 and 3 * 612 == 1836 and 16 * 612 == 9792
    # fixed settings = the extension config; pilot schedule = the extension pilot
    for k in ("model", "forward", "eval", "bootstrap", "seed"):
        assert CFG[k] == CFGX[k], k
    for k in CFGX["train"]:
        assert CFG["train"][k] == CFGX["train"][k], k
    assert ["MS-CONCAT-S4-S16", "MS-CONCAT-S16-EXT"] == CFG["comparisons"][0][:2]
    assert CFG["extension"]["references"] == ["SP-B0", "SP-CONCAT-S4", "SP-CONCAT-S16"]


def test_geometry_checks_reject_bad_offsets():
    arms = CFG["arms"]
    good = EXT16_OFFSETS.copy()
    assert geometry_checks(arms, good, 16)["geometry_ok"]
    dup = good.copy()
    dup[1] = dup[0]
    assert not geometry_checks(arms, dup, 16)["geometry_ok"]
    off = good.copy()
    off[0] = (-15, -8)                                    # not on the perimeter
    assert not geometry_checks(arms, off, 16)["geometry_ok"]
    ring = good.copy()
    ring[0] = (-16, 0)                                    # coincides with an S16 ring slot
    assert not geometry_checks(arms, ring, 16)["ext"]["disjoint_from_outer_ring"]
    assert not geometry_checks(arms, good[::-1], 16)["ext"]["lexicographic"]
    wrong_first = [dict(id="A", slots=["S4", "S16"]), dict(id="B", slots=["S16", "EXT"])]
    assert not geometry_checks(wrong_first, good, 16)["geometry_ok"]


def test_input_position_checks_split_purity_and_disjointness():
    labels = np.full((40, 40), SPLIT_CODE["train"])
    labels[:, 20:] = SPLIT_CODE["val"]
    labels[:, 38:] = SPLIT_CODE["test"]
    labels[:, 19] = -1                                    # buffer column
    nx = 40
    blk = lambda r, c: r * nx + c  # noqa: E731
    split = np.array(["train", "val"])
    center = np.array([blk(10, 8), blk(10, 28)])
    ok_ctx = {"A": np.array([[blk(10, 5)], [blk(10, 31)]])}
    assert input_position_checks(labels, split, center, ok_ctx)["ok"]
    bad = input_position_checks(labels, split, center, {"A": np.array([[blk(10, 19)], [blk(10, 31)]])})
    assert not bad["ok"] and bad["test_or_buffer_positions"] == 1 and not bad["label_purity"]["train"]
    cross = input_position_checks(labels, split, center, {"A": np.array([[blk(10, 28)], [blk(10, 31)]])})
    assert not cross["ok"] and cross["train_val_intersection"] == 1 and not cross["label_purity"]["train"]
    tst = input_position_checks(labels, split, center, {"A": np.array([[blk(10, 5)], [blk(10, 38)]])})
    assert not tst["ok"] and tst["test_or_buffer_positions"] == 1
    dupe = input_position_checks(labels, split, center, {"A": np.array([[blk(10, 8)], [blk(10, 31)]])})
    assert not dupe["per_center_positions_distinct"]


class _FakeReader:
    """valid_xy stub: blocks in `bad` are invalid (raw QC failure)."""

    def __init__(self, bad):
        self.bad = set(bad)
        self.ensured = []

    def ensure(self, b):
        self.ensured.append(np.asarray(b))

    def valid_xy(self, b):
        b = np.asarray(b)
        return ~np.isin(b, list(self.bad))


def test_qc_new_positions_reports_failures_without_dropping():
    blocks = np.arange(24).reshape(3, 8) + 100
    q = qc_new_positions(_FakeReader([]), blocks, np.array([5, 6, 7]), np.array([1, 2, 3]), np.array([10, 11, 12]))
    assert q["ok"] and q["n_failed"] == 0 and q["n_positions"] == 24
    q = qc_new_positions(_FakeReader([103, 117, 118]), blocks, np.array([5, 6, 7]), np.array([1, 2, 3]),
                         np.array([10, 11, 12]))
    assert not q["ok"] and q["n_failed"] == 3 and q["n_centers_affected"] == 2
    assert q["failures"][0] == dict(center_id=10, center_row=5, center_col=1, slot=3, q_block=103)
    assert {(f["center_id"], f["slot"]) for f in q["failures"]} == {(10, 3), (12, 1), (12, 2)}


# ---------------------------------------------------------------------------- model
def test_model_params_init_slot_order_and_initial_output():
    cfg_m = _cfg_m()
    n = N_SYN
    ref = reference_init(cfg_m, n, 42)
    a, ia = build_ms_model(cfg_m, n, 42, ref)
    b, ib = build_ms_model(cfg_m, n, 42, ref)
    b0, i0 = build_arm_model("none", 16, cfg_m, n, 42, ref)
    c8, i8 = build_arm_model("concat", 16, cfg_m, n, 42, ref)
    assert ia["n_params"] == ib["n_params"] == spatial_param_count(n, 16, 3, cfg_m["cond_dim"], cfg_m["n_freq"],
                                                                   "concat", cfg_m["cond"], n_slots=16)
    assert ia["n_params"] - i8["n_params"] == 8 * n * 16
    assert ia["init_sha256"] == ib["init_sha256"] and ia["ctx_proj_zero"] and not ia["ctx_proj_bias"]
    assert ia["base_init_sha256"] == i0["init_sha256"] == state_sha256(b0.state_dict())   # SP-B0 INITIAL state
    assert ia["input_dim"] == 3 * n + 16 * n and ia["ctx_proj_shape"] == [16, 16 * n]
    assert c8.n_slots == 8 and a.n_slots == 16                                       # Stage 1 default unchanged
    x = torch.as_tensor(_smooth(5, n, 4))
    fwd = _fwd()
    for k in (16, 32, 64, 128):
        m = torch.as_tensor(fwd.mask(k)).expand(5, n)
        x_t = torch.where(m, x, torch.zeros(()))
        c = torch.full((5,), float(budget_code(k, n, fwd.schedule.k_min, cfg_m["cond"])))
        ctx = torch.where(m[:, None, :], torch.randn(5, 16, n), torch.zeros(()))
        assert initial_output_equals_p(a, x_t, m, c, ctx)
        assert torch.equal(a(x_t, m, c, ctx), b0(x_t, m, c))
    ctx = torch.arange(2 * 16 * n, dtype=torch.float32).reshape(2, 16, n)
    flat = a.aggregate(ctx, torch.ones(2, n, dtype=torch.bool))
    for j in range(16):
        assert torch.equal(flat[:, j * n:(j + 1) * n], ctx[:, j])                  # slot j -> columns [jN, (j+1)N)
    raises(ValueError, a, torch.zeros(2, n), torch.ones(2, n, dtype=torch.bool), torch.zeros(2), torch.zeros(2, 8, n))


def test_gradient_reaches_context_projection():
    """Zero head + zero W_C: W_C first moves at update 3 (head moves at 1, then the hidden path carries
    gradient); it must move eventually and stay finite."""
    tin, vin, tb, fwd, masks, _ = _toy16()
    model, _ = _small16()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    from src.progressive.objectives import get_objective
    obj = get_objective("full_mse")
    plan = make_plan(40, 16, 2, tb, 7)
    codes = torch.as_tensor(budget_code(np.array(tb), N_SYN, fwd.schedule.k_min, "log_budget"), dtype=torch.float32)
    masks_t = torch.as_tensor(np.stack([fwd.mask(k) for k in tb]))
    gnorms = []
    for rows_np, j_np in [b for ep in plan.epochs for b in ep]:
        rows, j = torch.as_tensor(rows_np), torch.as_tensor(j_np)
        m = masks_t[j]
        x_t, ctx = tin.batch(rows, m)
        loss = obj(model(x_t, m, codes[j], ctx), tin.x[rows], m, None)
        opt.zero_grad()
        loss.backward()
        gnorms.append(float(model.ctx_proj.weight.grad.abs().sum()))
        opt.step()
    assert gnorms[0] == 0.0 and any(g > 0 for g in gnorms[2:]) and all(np.isfinite(gnorms))
    assert float(model.ctx_proj.weight.detach().abs().max()) > 0


def _small16():
    cfg_m = _cfg_m()
    return build_ms_model(cfg_m, N_SYN, 42, reference_init(cfg_m, N_SYN, 42))


def test_mask_leak_dc_all_k_and_fb():
    """Perturbing unobserved center / neighbour samples (incl. NaN) leaves the prediction unchanged and
    finite for every K; hard DC restores every observed entry (rows = F block then B block)."""
    tin, vin, tb, fwd, masks, xva = _toy16()
    model, _ = _small16()
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=g))
    for k in (16, 32, 64, 128):
        r = sparse_only_check(model, vin, xva.astype(np.float64), masks[k], k, fwd, "log_budget", rows=12)
        assert r["prediction_unchanged"] and r["prediction_finite"], k
    rows, _, xh = evaluate(model, vin, xva.astype(np.float64), 6, ["F", "B"], [16, 32, 64, 128], masks, fwd,
                           "log_budget", 0.0, 1.0)
    assert {r["stratum"] for r in rows} == {"all", "segment=F", "segment=B"}
    assert all(r["observed_exact"] and r["finite"] for r in rows)
    for k in (16, 32, 64, 128):
        assert np.array_equal(xh[k][:, masks[k]], xva.astype(np.float64)[:, masks[k]])


def test_resume_16_slots_equivalence():
    tin, vin, tb, fwd, masks, _ = _toy16()
    plan = make_plan(40, 16, 4, tb, 7)
    ident = dict(arm="M", plan_sha256=plan.sha256)
    a, _ = _small16()
    ra = train_arm_resumable(a, "M", tin, vin, plan, fwd, TR, "log_budget", [16, 32], masks, TMP / "r16a", [2, 4],
                             lambda m, e: None, LOG, ident)
    b, _ = _small16()
    rb = train_arm_resumable(b, "M", tin, vin, plan, fwd, TR, "log_budget", [16, 32], masks, TMP / "r16b", [2, 4],
                             lambda m, e: None, LOG, ident, stop_after_epoch=2)
    assert not rb["complete"]
    ck = load_checkpoint(TMP / "r16b" / "last.pt", ident, CPU)
    assert all(float(s["step"]) == ck["updates"] for s in ck["optimizer_state"]["state"].values())
    c, _ = _small16()
    rc = train_arm_resumable(c, "M", tin, vin, plan, fwd, TR, "log_budget", [16, 32], masks, TMP / "r16b", [2, 4],
                             lambda m, e: None, LOG, ident, resume=ck)
    assert rc["complete"] and state_sha256(a.state_dict()) == state_sha256(c.state_dict())
    assert history_core(ra["history"]) == history_core(rc["history"])
    assert [h["epoch"] for h in rc["history"]] == [1, 2, 3, 4]                 # no duplicate rows
    for e in (2, 4):
        assert ra["checkpoints"][e]["optimizer_sha256"] == rc["checkpoints"][e]["optimizer_sha256"]


# ---------------------------------------------------------------------------- synthetic parents + CLI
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


STRIDE = {1: 1, 4: 2, 16: 3}                     # synthetic 96 x 96 grid: radius 16 -> 3, 4 -> 2


def _remap_x(arms):
    out = []
    for a in arms:
        a = dict(a)
        if a.get("source") == "local":
            s = STRIDE[int(a["stride"])]
            a["id"] = a["id"].replace(f"-S{a['stride']}", f"-S{s}")
            a["stride"] = s
        out.append(a)
    return out


X_ARMS = _remap_x(CFGX["arms"])                  # SP-B0, SP-CONCAT-S1 / -S2 / -S3
REN = {a["id"]: b["id"] for a, b in zip(CFGX["arms"], X_ARMS)}
X_COMPS = [[REN[a], REN[r]] for a, r in CFGX["comparisons"]]
COMMON = ["bootstrap.block_size=16", "bootstrap.draws=50", "train.device=cpu", "train.batch_size=16",
          "train.eval_batch=64"]
PILOT = {"train.epochs": 4, "train.save_epochs": "[1,2,3,4]", "train.primary_epoch": 4}
SYN_EXT = [[-3, -1], [-3, 1], [-1, -3], [-1, 3], [1, -3], [1, 3], [3, -1], [3, 1]]
S2_ARMS = [dict(id="MS-CONCAT-S4-S16", slots=["S3", "S2"]), dict(id="MS-CONCAT-S16-EXT", slots=["S3", "EXT"])]
S2_REN = {"SP-CONCAT-S4": "SP-CONCAT-S2", "SP-CONCAT-S16": "SP-CONCAT-S3"}
S2_COMPS = [[a, S2_REN.get(r, r), q] for a, r, q in CFG["comparisons"]]


def _run(args, expect=0):
    r = subprocess.run([sys.executable] + args, capture_output=True, text=True, cwd=REPO)
    assert r.returncode == expect, f"rc={r.returncode} (expected {expect})\n" + r.stdout[-3000:] + r.stderr[-4000:]
    return r


def _sets(lst):
    out = []
    for s in lst:
        out += ["--set", s]
    return out


def parents() -> tuple[Path, Path]:
    """Synthetic Stage 1 parent (smoke: 2 epochs) and its synthetic extension run (pilot: 4 epochs)."""
    if "err" in _S:
        raise AssertionError(f"synthetic parents failed earlier: {_S['err']}")
    if "x" not in _S:
        try:
            p1 = COMMON + ["selection.strides=[1,2,3]", f"arms={json.dumps(X_ARMS)}", "selection.random.min_chebyshev=8",
                           "selection.targets.train=24", "selection.targets.val=12", "selection.example_centers=2",
                           "figures.example_arms=[SP-B0,SP-CONCAT-S1]"]
            _run([CLI1, "--mode", "smoke", "--run-id", "par", "--set", f"stage0.run_dir={stage0_run()}",
                  "--set", f"run.output={TMP / 'p1'}", "--set", f"run.raw_output={TMP / 'p1raw'}"] + _sets(p1))
            px = COMMON + [f"parent.run_dir={TMP / 'p1' / 'par'}", "parent.expected.data_sha256=null",
                           "parent.expected.plan_sha256=null", f"arms={json.dumps(X_ARMS)}",
                           f"comparisons={json.dumps(X_COMPS)}"] + [f"{k}={v}" for k, v in PILOT.items()]
            _run([CLIX, "--mode", "pilot", "--run-id", "ext", "--set", f"run.output={TMP / 'px'}",
                  "--set", f"run.raw_output={TMP / 'pxraw'}"] + _sets(px))
        except AssertionError as e:
            _S["err"] = str(e)[:200]
            raise
        _S["x"] = (TMP / "p1" / "par", TMP / "px" / "ext")
    return _S["x"]


OUT, RAW = TMP / "s2", TMP / "s2raw"


def s2_sets(*dicts, mode="pilot") -> list[str]:
    p1, px = parents()
    d = {"parent.run_dir": str(p1), "parent.expected.data_sha256": "null", "parent.expected.plan_sha256": "null",
         "extension.run_dir": str(px), "extension.references": "[SP-B0,SP-CONCAT-S2,SP-CONCAT-S3]",
         "extension.historical": "[SP-CONCAT-S1]", "geometry.outer_stride": 3,
         "geometry.ext_offsets": json.dumps(SYN_EXT), "arms": json.dumps(S2_ARMS), "comparisons": json.dumps(S2_COMPS),
         "bootstrap.block_size": 16, "bootstrap.draws": 50, "train.device": "cpu", "train.batch_size": 16,
         "train.eval_batch": 64, "smoke.train_groups": 8, "smoke.val_groups": 4, "run.output": str(OUT),
         "run.raw_output": str(RAW)}
    if mode == "pilot":
        d.update(PILOT)
    for x in dicts:
        d.update(x)
    return [f"{k}={v}" for k, v in d.items()]


def _cli(*extra, rid=None, expect=0, sets=None, mode="pilot"):
    args = [CLI] + list(extra) + _sets(s2_sets(mode=mode) if sets is None else sets)
    return _run(args + (["--run-id", rid] if rid else []), expect)


def _pilot() -> Path:
    """pilot prepare-only -> resumed to completion (the prepared-run path of the launcher)."""
    if "pe" in _S:
        raise AssertionError(f"synthetic pilot failed earlier: {_S['pe']}")
    if "pilot" not in _S:
        try:
            _cli("--mode", "pilot", "--stage", "prepare", rid="p")
            st = json.loads((OUT / "p" / "run_state.json").read_text())
            assert st["status"] == "prepared" and st["completed"] == ["prepare"], st
            _S["prepared_checks"] = json.loads((OUT / "p" / "data" / "prepare_checks.json").read_text())
            _cli("--mode", "pilot", "--resume", str(OUT / "p"))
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
    reader.close()


def test_cli_pilot_prepare_resume_references_and_outputs():
    d = _pilot()
    pc = _S["prepared_checks"]
    assert all(v is True for v in pc.values()), pc
    for k in ("plan_prefix_digest_ok", "plan_equals_extension", "plan_extension_histories_ok", "run_plan_equals_extension",
              "geometry_ok", "input_positions_ok", "new_context_qc_ok", "no_test_waveform_read", "init_ok",
              "initial_output_equals_p", "extension_data_digest_equal", "masks_equal_parent", "milestones_in_extension"):
        assert pc[k] is True, k
    ck = json.loads((d / "checks.json").read_text())
    assert ck["all_invariants_pass"] is True and ck["status"] == "complete", ck.get("failed")
    for k in ("same_init_all_arms", "param_counts_match", "sparse_only", "hard_dc_exact", "new_vs_new_paired_present",
              "parent_references_verified", "history_monotone", "checkpoints_complete"):
        assert ck[k] is True, k
    _, px = parents()
    b0 = json.loads((px / "models" / "arms" / "SP-B0.json").read_text())
    ic = _csv(d / "data" / "init_check.csv")
    assert len({r["init_sha256"] for r in ic}) == 1 and all(r["base_init_sha256"] == b0["init_sha256"] for r in ic)
    xplan = json.loads((px / "data" / "training_plan.json").read_text())
    assert json.loads((d / "data" / "training_plan.json").read_text())["sha256"] == xplan["sha256"]
    rr = _csv(d / "eval" / "reference_reproduction.csv")
    assert len(rr) == 3 * 4 and all(r["ordering_verified"] == "True" and r["aggregate_reproduced"] == "True"
                                    and r["paired_available"] == "True" for r in rr)
    assert {float(r["per_wave_max_rel_diff"]) for r in rr} == {0.0}
    paired = _csv(d / "eval" / "paired_summary.csv")
    assert {(r["arm"], r["reference"]) for r in paired} == {(a, r) for a, r, _ in S2_COMPS}
    assert {int(r["epoch"]) for r in paired} == {1, 2, 3, 4}
    assert all(r["epoch"] == r["reference_epoch"] for r in paired)
    assert (d / "eval" / "paired_unavailable.csv").stat().st_size == 0            # nothing unavailable
    pr = _csv(d / "eval" / "primary_ranking.csv")
    assert {r["arm"] for r in pr} == {"MS-CONCAT-S4-S16", "MS-CONCAT-S16-EXT", "SP-B0", "SP-CONCAT-S2", "SP-CONCAT-S3",
                                      "SP-CONCAT-S1", "LIN", "PCHIP"}
    xm = {(r["arm"], r["K"]): r["missing_rmse"] for r in _csv(px / "eval" / "metrics.csv")
          if r["split"] == "val" and r["stratum"] == "all" and r["epoch"] == "4"}
    met = _csv(d / "eval" / "metrics.csv")
    assert {r["split"] for r in met} == {"train", "val"}
    for r in met:
        if r["source"].startswith("extension") and r["split"] == "val" and r["stratum"] == "all" and r["epoch"] == "4":
            assert r["missing_rmse"] == xm[(r["arm"], r["K"])]                  # imported, not recomputed
    cs = _csv(d / "eval" / "curve_summary.csv")
    assert {int(r["window"]) for r in cs} == {10, 25, 50}
    assert {r["arm"] for r in cs} >= {"MS-CONCAT-S4-S16", "SP-B0"}
    ab = _csv(d / "eval" / "ablation.csv")
    assert {r["ablation"] for r in ab} == {"zero_S16_slots_0_7", "zero_S4_slots_8_15"}
    ms = _csv(d / "models" / "model_summary.csv")
    assert len({r["n_params"] for r in ms}) == 1
    for f in ("01_geometry", "02_milestone_primary_rmse", "03_primary_ranking", "04_rmse_by_K", "05_paired_ci",
              "06_last50_logging"):
        assert (d / "figures" / f"{f}.png").stat().st_size > 0
    assert "SMOKE" not in (d / "summary.md").read_text()
    with open(d / "data" / "offsets.csv") as fp:
        assert sum(1 for _ in fp) == 1 + 32


def test_cli_interrupt_resume_identical():
    a = _pilot()
    _cli("--mode", "pilot", "--stop-after-epoch", "2", rid="q")
    q = OUT / "q"
    st = json.loads((q / "run_state.json").read_text())
    assert st["status"] == "partial" and st["arms_progress"] == {"MS-CONCAT-S4-S16": {"epochs_done": 2}}
    _cli("--mode", "pilot", "--resume", str(q))
    assert json.loads((q / "checks.json").read_text())["all_invariants_pass"] is True
    r = _run([CLI, "--compare-runs", str(a), str(q)])
    assert json.loads(r.stdout)["identical"] is True


def test_cli_smoke_and_gate():
    _cli("--mode", "smoke", rid="s", mode="smoke")
    d = OUT / "s"
    ck = json.loads((d / "checks.json").read_text())
    assert ck["all_invariants_pass"] is True and ck["status"] == "complete", ck.get("failed")
    rr = _csv(d / "eval" / "reference_reproduction.csv")
    assert {r["epoch"] for r in rr} == {"4"} and all(r["ordering_verified"] == "True" for r in rr)
    assert "SMOKE" in (d / "summary.md").read_text()
    sets = _sets(s2_sets(mode="smoke"))
    r = _run([CLI, "--verify-gate", str(d)] + sets)
    assert json.loads(r.stdout)["valid"] is True
    other = s2_sets({"extension.references": "[SP-B0,SP-CONCAT-S2]"}, mode="smoke")
    r = _run([CLI, "--verify-gate", str(d)] + _sets(other), expect=4)          # parent identity differs
    assert json.loads(r.stdout)["parent_identity_matches"] is False
    r = _run([CLI, "--verify-gate", str(_pilot())] + sets, expect=4)           # a pilot is not a gate
    _cli("--mode", "smoke", "--stop-after-epoch", "1", rid="sp", mode="smoke")
    r = _run([CLI, "--verify-gate", str(OUT / "sp")] + sets, expect=4)
    assert json.loads(r.stdout)["status"] == "partial"


def test_cli_resume_refused():
    _cli("--mode", "pilot", "--stage", "prepare", rid="rr")
    r = _cli("--mode", "pilot", "--resume", str(OUT / "rr"), sets=s2_sets({"train.eval_batch": 32}), expect=4)
    assert "resume refused" in r.stdout
    r = _cli("--mode", "pilot", "--resume", str(OUT / "rr"),
             sets=s2_sets({"extension.historical": "[]"}), expect=4)
    assert "config" in r.stdout
    assert json.loads((OUT / "rr" / "run_state.json").read_text())["status"] == "prepared"


def test_cli_blockers():
    _cli("--mode", "pilot", "--stage", "prepare", rid="b1", sets=s2_sets({"parent.expected.data_sha256": "ab" * 32}),
         expect=3)
    assert json.loads((OUT / "b1" / "checks.json").read_text())["parent_data_sha_expected"] is False
    _cli("--mode", "pilot", "--stage", "prepare", rid="b2", sets=s2_sets({"train.lr": 0.002}), expect=3)
    assert json.loads((OUT / "b2" / "checks.json").read_text())["config_matches_extension"] is False
    _cli("--mode", "pilot", "--stage", "prepare", rid="b3", sets=s2_sets({"train.epochs": 5}), expect=3)
    ck = json.loads((OUT / "b3" / "checks.json").read_text())
    assert ck["config_matches_extension"] is False
    bad = [list(v) for v in SYN_EXT]
    bad[0] = [-2, -1]                                                   # not on the outer perimeter
    _cli("--mode", "pilot", "--stage", "prepare", rid="b4", sets=s2_sets({"geometry.ext_offsets": json.dumps(bad)}),
         expect=3)
    assert json.loads((OUT / "b4" / "checks.json").read_text())["geometry_ok"] is False
    p1, _ = parents()
    _cli("--mode", "pilot", "--stage", "prepare", rid="b5", sets=s2_sets({"extension.run_dir": str(p1)}), expect=3)
    assert "blocker" in json.loads((OUT / "b5" / "checks.json").read_text())
    for rid in ("b1", "b2", "b3", "b4", "b5"):
        assert json.loads((OUT / rid / "run_state.json").read_text())["status"] == "failed"
        assert not list((RAW / rid).glob("arms/*"))                     # no training after a blocker


def test_cli_config_errors_create_no_run():
    parents()
    before = set(OUT.glob("*")) if OUT.exists() else set()
    three = [dict(id="MS-CONCAT-S4-S16", slots=["S3", "S2", "S1"]), S2_ARMS[1]]
    _cli("--mode", "pilot", rid="c1", sets=s2_sets({"arms": json.dumps(three)}), expect=2)
    no_nn = [c for c in S2_COMPS if not (c[1].startswith("MS-"))]
    _cli("--mode", "pilot", rid="c2", sets=s2_sets({"comparisons": json.dumps(no_nn)}), expect=2)
    _cli("--mode", "pilot", "--arms", "MS-NOPE", rid="c3", expect=2)
    _cli("--mode", "pilot", rid="c4", sets=s2_sets({"train.primary_epoch": 5}), expect=2)
    after = set(OUT.glob("*")) if OUT.exists() else set()
    assert after == before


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
