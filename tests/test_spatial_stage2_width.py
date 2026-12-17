"""Spatial Stage 2 width extension tests (Research Log 10-1). Synthetic only: the synthetic Stage 0 -> Stage 1
parent -> epoch-extension -> Stage 2 pilot chain of tests/test_spatial_stage2.py (reused), then this experiment at
a different width. No real-data numbers. Real NHF: scripts/run_spatial_stage2_width.sh --smoke / --pilot --stage prepare.

Run:  python tests/test_spatial_stage2_width.py     (built-in runner; pytest not required)
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import traceback
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.progressive.forward import budget_code  # noqa: E402
from src.progressive.utils import get_dotted, load_config  # noqa: E402
from src.spatial.stage1_model import reference_init, spatial_param_count  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T2 = _load("test_spatial_stage2_reused", REPO / "tests" / "test_spatial_stage2.py")
W = _load("spatial_stage2_width_cli", REPO / "experiments" / "spatial_stage2_width.py")
CFG = load_config(REPO / "configs" / "spatial_stage2_width.yaml")
CFG2 = load_config(REPO / "configs" / "spatial_stage2.yaml")
CLI = str(REPO / "experiments" / "spatial_stage2_width.py")
TMP = T2.TMP
OUT, RAW = TMP / "w", TMP / "wraw"
HID = 64                                           # synthetic width (references: 128)
W_ARMS = [dict(id="P-W256", slots=[]), dict(id="S16-W256", slots=["S3"]), dict(id="MS-W256", slots=["S3", "S2"])]
W_REFS = [dict(id="SP-B0", run="extension"), dict(id="SP-CONCAT-S3", run="extension"),
          dict(id="MS-CONCAT-S4-S16", run="stage2")]
W_COMPS = [[a, {"SP-CONCAT-S16": "SP-CONCAT-S3"}.get(r, r), q] for a, r, q in CFG["comparisons"]]
_S: dict = {}
_csv, _run, _sets, raises = T2._csv, T2._run, T2._sets, T2.raises


def w_sets(*dicts, mode="pilot") -> list[str]:
    p1, px = T2.parents()
    s2 = T2._pilot()
    d = {"parent.run_dir": str(p1), "parent.expected.data_sha256": "null", "parent.expected.plan_sha256": "null",
         "extension.run_dir": str(px), "stage2.run_dir": str(s2), "references": json.dumps(W_REFS),
         "arms": json.dumps(W_ARMS), "comparisons": json.dumps(W_COMPS), "model.hidden": HID, "width.hidden": HID,
         "bootstrap.block_size": 16, "bootstrap.draws": 50, "train.device": "cpu", "train.batch_size": 16,
         "train.eval_batch": 64, "smoke.train_groups": 8, "smoke.val_groups": 4, "run.output": str(OUT),
         "run.raw_output": str(RAW)}
    if mode == "pilot":
        d.update(T2.PILOT)
    for x in dicts:
        d.update(x)
    return [f"{k}={v}" for k, v in d.items()]


def _cli(*extra, rid=None, expect=0, sets=None, mode="pilot"):
    args = [CLI] + list(extra) + _sets(w_sets(mode=mode) if sets is None else sets)
    return _run(args + (["--run-id", rid] if rid else []), expect)


def _pilot() -> Path:
    if "pe" in _S:
        raise AssertionError(f"synthetic width pilot failed earlier: {_S['pe']}")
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


# ---------------------------------------------------------------------------- config / model
def test_config_param_counts_and_fixed_settings():
    assert [(a["id"], a["slots"]) for a in CFG["arms"]] == [("P-W256", []), ("S16-W256", ["S16"]),
                                                            ("MS-W256", ["S16", "S4"])]
    m = CFG["model"]
    assert int(m["hidden"]) == 256 == int(CFG["width"]["hidden"]) and int(CFG2["model"]["hidden"]) == 128
    dims = (int(m["depth"]), int(m["cond_dim"]), int(m["n_freq"]))
    got = [spatial_param_count(612, 256, *dims, "none", m["cond"]),
           spatial_param_count(612, 256, *dims, "concat", m["cond"], n_slots=8),
           spatial_param_count(612, 256, *dims, "concat", m["cond"], n_slots=16)]
    assert got == [1051204, 2304580, 3557956] == [a["n_params"] for a in CFG["arms"]]
    assert {k: v for k, v in m.items() if k != "hidden"} == {k: v for k, v in CFG2["model"].items() if k != "hidden"}
    for k in W.FIXED_KEYS + W.PILOT_KEYS:
        assert get_dotted(CFG, k) == get_dotted(CFG2, k), k
    assert "model" not in W.FIXED_KEYS and "model.hidden" not in W.FIXED_KEYS
    assert CFG["parent"]["run_dir"] == CFG2["parent"]["run_dir"]
    assert CFG["extension"]["run_dir"] == CFG2["extension"]["run_dir"]
    assert CFG["train"]["save_epochs"] == [25, 50, 100, 150, 200, 250, 300] and CFG["train"]["epochs"] == 300
    assert [c[:2] for c in CFG["comparisons"][:3]] == [["P-W256", "SP-B0"], ["S16-W256", "SP-CONCAT-S16"],
                                                       ["MS-W256", "MS-CONCAT-S4-S16"]]


def test_models_share_width_init_zero_context_and_initial_output():
    n = T2.N_SYN
    cm = dict(CFG["model"], hidden=HID)
    ref = reference_init(cm, n, 42)
    infos, models = [], []
    for s in (0, 8, 16):
        mdl, info = W.build_model(cm, n, 42, ref, s)
        models.append(mdl)
        infos.append(info)
        assert info["n_params"] == info["n_params_expected"] == spatial_param_count(
            n, HID, int(cm["depth"]), int(cm["cond_dim"]), int(cm["n_freq"]), "none" if s == 0 else "concat",
            cm["cond"], n_slots=max(s, 8))
        assert info["ctx_proj_zero"] is True and info["n_slots"] == s
    assert len({i["base_init_sha256"] for i in infos}) == 1
    assert infos[0]["init_sha256"] == infos[0]["base_init_sha256"]          # center-only: base only
    assert len({i["init_sha256"] for i in infos}) == 3
    # a different width gives a different (shape-incompatible) initial state; same width + seed is reproducible
    i128 = W.build_model(dict(cm, hidden=2 * HID), n, 42, reference_init(dict(cm, hidden=2 * HID), n, 42), 0)[1]
    assert i128["base_init_sha256"] != infos[0]["base_init_sha256"]
    again = W.build_model(cm, n, 42, reference_init(cm, n, 42), 16)[1]
    assert again["init_sha256"] == infos[2]["init_sha256"]
    fwd = T2._fwd()
    x = torch.as_tensor(T2._smooth(6, n, 3))
    mk = torch.as_tensor(fwd.mask(16)).expand(6, n)
    x_t = torch.where(mk, x, torch.zeros(()))
    c = torch.full((6,), float(budget_code(16, fwd.n, fwd.schedule.k_min, cm["cond"])))
    with torch.no_grad():
        y0 = models[0].eval()(x_t, mk, c, None)
        for s, mdl in zip((8, 16), models[1:]):
            ctx = torch.randn(6, s, n)
            assert torch.equal(mdl.eval()(x_t, mk, c, ctx), y0)
    assert W.ctx_input is not None


# ---------------------------------------------------------------------------- CLI (synthetic chain)
def test_cli_pilot_prepare_resume_references_and_outputs():
    d = _pilot()
    pc = _S["prepared_checks"]
    assert all(v is True for v in pc.values()), pc
    for k in ("stage2_complete", "extension_complete", "stage2_same_parents", "model_differs_only_in_hidden",
              "plan_equals_references", "plan_reference_histories_ok", "run_plan_equals_extension", "init_ok",
              "initial_output_equals_p", "references_available", "no_test_waveform_read", "milestones_in_references"):
        assert pc[k] is True, k
    ck = json.loads((d / "checks.json").read_text())
    assert ck["all_invariants_pass"] is True and ck["status"] == "complete", ck.get("failed")
    for k in ("same_base_init_all_arms", "param_counts_match", "sparse_only", "hard_dc_exact",
              "parent_references_verified", "checkpoints_complete", "same_plan_all_arms"):
        assert ck[k] is True, k
    ic = _csv(d / "data" / "init_check.csv")
    assert len({r["base_init_sha256"] for r in ic}) == 1 and ic[0]["init_sha256"] == ic[0]["base_init_sha256"]
    assert [int(r["hidden"]) for r in ic] == [HID] * 3 and [int(r["n_slots"]) for r in ic] == [0, 8, 16]
    rr = _csv(d / "eval" / "reference_reproduction.csv")
    assert len(rr) == 3 * 4 and all(r["ordering_verified"] == "True" and r["aggregate_reproduced"] == "True"
                                    and r["paired_available"] == "True" for r in rr), rr
    assert {r["run"] for r in rr} == {"extension", "stage2"}
    paired = _csv(d / "eval" / "paired_summary.csv")
    assert {(r["arm"], r["reference"]) for r in paired} == {(a, r) for a, r, _ in W_COMPS}
    assert {int(r["epoch"]) for r in paired} == {1, 2, 3, 4}
    assert (d / "eval" / "paired_unavailable.csv").stat().st_size == 0
    pr = _csv(d / "eval" / "primary_ranking.csv")
    assert {r["arm"] for r in pr} == {a["id"] for a in W_ARMS} | {r["id"] for r in W_REFS} | {"LIN", "PCHIP"}
    s2m = {(r["arm"], r["K"]): r["missing_rmse"] for r in _csv(T2._pilot() / "eval" / "metrics.csv")
           if r["split"] == "val" and r["stratum"] == "all" and r["epoch"] == "4"}
    hit = 0
    for r in _csv(d / "eval" / "metrics.csv"):
        if r["arm"] == "MS-CONCAT-S4-S16" and r["split"] == "val" and r["stratum"] == "all" and r["epoch"] == "4":
            assert r["missing_rmse"] == s2m[(r["arm"], r["K"])]                  # imported, not recomputed
            hit += 1
    assert hit == 4
    ms = _csv(d / "models" / "model_summary.csv")
    assert [int(r["n_slots"]) for r in ms] == [0, 8, 16] and len({r["base_init_sha256"] for r in ms}) == 1
    ckr = _csv(d / "training" / "checkpoints.csv")
    assert len(ckr) == 3 * 4 and all(r["optimizer_complete"] == "True" for r in ckr)
    for f in ("01_milestone_primary_rmse", "02_primary_ranking", "03_rmse_by_K", "04_paired_ci", "05_last50_logging"):
        assert (d / "figures" / f"{f}.png").stat().st_size > 0
    assert "SMOKE" not in (d / "summary.md").read_text()


def test_cli_interrupt_resume_identical():
    a = _pilot()
    _cli("--mode", "pilot", "--stop-after-epoch", "2", rid="q")
    q = OUT / "q"
    st = json.loads((q / "run_state.json").read_text())
    assert st["status"] == "partial" and st["arms_progress"] == {"P-W256": {"epochs_done": 2}}, st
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
    sets = _sets(w_sets(mode="smoke"))
    assert json.loads(_run([CLI, "--verify-gate", str(d)] + sets).stdout)["valid"] is True
    other = w_sets({"references": json.dumps(W_REFS[:2])}, mode="smoke")
    r = _run([CLI, "--verify-gate", str(d)] + _sets(other), expect=4)
    assert json.loads(r.stdout)["parent_identity_matches"] is False
    _run([CLI, "--verify-gate", str(_pilot())] + sets, expect=4)           # a pilot is not a gate


def test_cli_resume_refused_and_blockers():
    _cli("--mode", "pilot", "--stage", "prepare", rid="rr")
    r = _cli("--mode", "pilot", "--resume", str(OUT / "rr"), sets=w_sets({"train.eval_batch": 32}), expect=4)
    assert "resume refused" in r.stdout
    assert json.loads((OUT / "rr" / "run_state.json").read_text())["status"] == "prepared"
    _cli("--mode", "pilot", "--stage", "prepare", rid="b1", sets=w_sets({"train.lr": 0.002}), expect=3)
    assert json.loads((OUT / "b1" / "checks.json").read_text())["config_matches_references"] is False
    _cli("--mode", "pilot", "--stage", "prepare", rid="b2", sets=w_sets({"model.depth": 2}), expect=3)
    ck = json.loads((OUT / "b2" / "checks.json").read_text())
    assert ck["model_differs_only_in_hidden"] is False and ck["config_matches_references"] is False
    _cli("--mode", "pilot", "--stage", "prepare", rid="b3", sets=w_sets({"model.hidden": 128, "width.hidden": 128}),
         expect=3)                                                          # same width as the references
    assert json.loads((OUT / "b3" / "checks.json").read_text())["references_available"] is False
    _, px = T2.parents()
    _cli("--mode", "pilot", "--stage", "prepare", rid="b4", sets=w_sets({"stage2.run_dir": str(px)}), expect=3)
    assert "blocker" in json.loads((OUT / "b4" / "checks.json").read_text())
    bad = [dict(W_ARMS[0], n_params=123)] + W_ARMS[1:]
    _cli("--mode", "pilot", "--stage", "prepare", rid="b5", sets=w_sets({"arms": json.dumps(bad)}), expect=3)
    assert json.loads((OUT / "b5" / "checks.json").read_text())["init_ok"] is False
    for rid in ("b1", "b2", "b3", "b4", "b5"):
        assert json.loads((OUT / rid / "run_state.json").read_text())["status"] == "failed"
        assert not list((RAW / rid).glob("arms/*"))


def test_cli_config_errors_create_no_run():
    T2.parents()
    before = set(OUT.glob("*")) if OUT.exists() else set()
    _cli("--mode", "pilot", rid="c1", sets=w_sets({"width.hidden": 32}), expect=2)
    three = [dict(id="MS-W256", slots=["S3", "S2", "S1"])]
    _cli("--mode", "pilot", rid="c2", sets=w_sets({"arms": json.dumps(three)}), expect=2)
    _cli("--mode", "pilot", "--arms", "NOPE", rid="c3", expect=2)
    _cli("--mode", "pilot", rid="c4", sets=w_sets({"references": json.dumps([dict(id="SP-B0", run="stage1")])}),
         expect=2)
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
