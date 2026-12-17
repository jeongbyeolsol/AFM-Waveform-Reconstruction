"""Spatial Stage 2 width extension (Research Log 10-1): hidden 128 -> 256, everything else unchanged.

Arms (hidden 256; same seed-42 width-256 INITIAL base state; context projection bias-free, zero init):
    P-W256    : center-only P                       (slots [])         1,051,204 parameters (N = 612)
    S16-W256  : concat S16 ring                      (slots [S16])      2,304,580
    MS-W256   : concat S16 + S4 rings (Stage 2 order) (slots [S16, S4]) 3,557,956
Data / centers / normalization / masks / 300-epoch plan: the parent Stage 1 contract with the epoch-extension
plan (as in Stage 2; verified again). Training: the extension's resumable loop (full checkpoints incl. AdamW).
Width-128 results are reused, never retrained: SP-B0 / SP-CONCAT-S16 (epoch extension) and MS-CONCAT-S4-S16
(Stage 2), via their stored per-wave validation errors, verified against re-inference from their checkpoints.

Stages / usage / exit codes as experiments/spatial_stage2.py:
  python experiments/spatial_stage2_width.py --mode smoke|pilot [--stage all|prepare|train|report] [--arms ID,ID]
         [--resume RUN_DIR] [--run-id ID] [--stop-after-epoch E] [--set key=value ...]
  python experiments/spatial_stage2_width.py --verify-gate SMOKE_RUN_DIR [--set ...]
  python experiments/spatial_stage2_width.py --compare-runs RUN_A RUN_B
Outputs: results/spatial/stage2_width/<run_id>/ ; checkpoints: runs/spatial/stage2_width/<run_id>/.
No test waveform is read; no test metric is computed. Exit: 0 complete / prepared / partial by request, 1 failed
invariant / arm, 2 config error (no run created), 3 prepare blocker, 4 resume refused / gate invalid / runs differ.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from src.progressive.data import AffineNorm  # noqa: E402
from src.progressive.forward import budget_code  # noqa: E402
from src.progressive.model import count_parameters  # noqa: E402
from src.progressive.utils import (get_dotted, get_logger, load_config, provenance, save_csv, save_json,  # noqa: E402
                                   save_yaml, set_progress)
from src.spatial import __version__  # noqa: E402
from src.spatial import plots_stage2 as PL  # noqa: E402
from src.spatial.p_residual import p_forward  # noqa: E402
from src.spatial.stage1 import paired_rows  # noqa: E402
from src.spatial.stage1_data import split_block_id, stride_blocks  # noqa: E402
from src.spatial.stage1_ext import (compare_metric_rows, curve_summary, load_checkpoint, primary_of,  # noqa: E402
                                    train_arm_resumable, truncated_plan)
from src.spatial.stage1_model import build_arm_model, reference_init, spatial_param_count, state_sha256  # noqa: E402
from src.spatial.stage1_train import (ArmInputs, evaluate, make_plan, rss_mb, sparse_only_check,  # noqa: E402
                                      timed_inference)
from src.spatial.stage2 import build_ms_model, combined_digest, input_position_checks  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S2 = _load("spatial_stage2_cli", REPO / "experiments" / "spatial_stage2.py")
X, P1 = S2.X, S2.P1
STAGES = ("prepare", "train", "report")
MODEL_KEYS = tuple(f"model.{k}" for k in ("name", "depth", "cond", "cond_dim", "n_freq", "dropout",
                                          "interpolation_residual", "input_encoding"))
BASE_KEYS = tuple(k for k in X.FIXED_KEYS if k != "model") + MODEL_KEYS      # fixed except model.hidden
FIXED_KEYS = BASE_KEYS + ("train.include_full_budget", "train.device", "eval.runtime_budget", "train.eval_batch")
PILOT_KEYS = S2.PILOT_KEYS
BASELINES = ("LIN", "PCHIP")
_abs = S2._abs


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(REPO / "configs" / "spatial_stage2_width.yaml"))
    p.add_argument("--mode", choices=("smoke", "pilot"))
    p.add_argument("--stage", choices=("all",) + STAGES, default="all")
    p.add_argument("--arms", default=None)
    p.add_argument("--run-id")
    p.add_argument("--resume")
    p.add_argument("--set", action="append", default=[], dest="overrides")
    p.add_argument("--stop-after-epoch", type=int, default=None)
    p.add_argument("--verify-gate", metavar="SMOKE_RUN_DIR")
    p.add_argument("--compare-runs", nargs=2, metavar=("RUN_A", "RUN_B"))
    a = p.parse_args(argv)
    if not (a.verify_gate or a.compare_runs) and not a.mode:
        p.error("--mode smoke|pilot is required (no default heavy run)")
    return a


def code_sha256() -> str:
    h = hashlib.sha256()
    files = (sorted((REPO / "src" / "spatial").glob("*.py")) + sorted((REPO / "src" / "progressive").glob("*.py"))
             + [Path(__file__).resolve(), REPO / "experiments" / "spatial_stage2.py",
                REPO / "experiments" / "spatial_stage1.py", REPO / "experiments" / "spatial_stage1_extension.py"])
    for f in files:
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def identity_keys(cfg: dict) -> dict:
    return dict(parent=str(_abs(cfg["parent"]["run_dir"]).resolve()), parent_expected=cfg["parent"].get("expected"),
                extension=str(_abs(cfg["extension"]["run_dir"]).resolve()),
                stage2=str(_abs(cfg["stage2"]["run_dir"]).resolve()),
                references=[dict(r) for r in cfg["references"]], hidden=int(cfg["model"]["hidden"]))


# ---------------------------------------------------------------------------
# width-128 reference runs (epoch extension / Stage 2)
# ---------------------------------------------------------------------------
class RefRun:
    """A completed run whose arms are reused (never retrained). kinds(aid) = 8-slot context kinds in slot order."""

    def __init__(self, run_dir, kind: str):
        self.dir = _abs(run_dir)
        self.kind = kind
        self.state = json.loads((self.dir / "run_state.json").read_text())
        self.checks = json.loads((self.dir / "checks.json").read_text())
        self.cfg = yaml.safe_load((self.dir / "resolved_config.yaml").read_text())["config"]
        if "parent" not in self.cfg or (kind == "stage2" and "extension" not in self.cfg):
            raise ValueError(f"{self.dir.name} is not a {kind} run")
        self.plan = json.loads((self.dir / "data" / "training_plan.json").read_text())
        self.raw = Path(self.state["raw_dir"])
        self.arms = {a["id"]: a for a in self.cfg["arms"]}
        self.milestones = sorted(int(e) for e in self.cfg["train"]["save_epochs"])
        self.primary_epoch = int(self.cfg["train"]["primary_epoch"])
        self.complete = bool(self.state.get("status") == "complete" and self.checks.get("all_invariants_pass") is True)

    def kinds(self, aid: str) -> list[str]:
        a = self.arms[aid]
        if "slots" in a:
            return list(a["slots"])
        return [] if a["context"] == "none" else [f"S{int(a['stride'])}"]

    def record(self, aid: str) -> dict | None:
        p = self.dir / "models" / "arms" / f"{aid}.json"
        return json.loads(p.read_text()) if p.exists() else None

    def metrics(self) -> list[dict]:
        rows = [{k: P1._num(v) if k not in ("arm", "split", "stratum", "status", "source") else v for k, v in r.items()}
                for r in P1._csv(self.dir / "eval" / "metrics.csv")]
        for m in rows:
            m["epoch"] = None if m.get("epoch") in (None, "") else int(m["epoch"])
        return rows


def ref_runs(cfg) -> dict:
    return dict(extension=RefRun(cfg["extension"]["run_dir"], "extension"), stage2=RefRun(cfg["stage2"]["run_dir"], "stage2"))


# ---------------------------------------------------------------------------
# model / data
# ---------------------------------------------------------------------------
def build_model(cfg_model: dict, n: int, seed: int, ref_state: dict, n_slots: int, deterministic: bool = True):
    """SpatialP of width cfg_model['hidden']: center-only (n_slots 0) or concat with n_slots context slots; the base
    is the seed's INITIAL width-matched P (ref_state); context projection bias-free, zero init."""
    if n_slots == 0:
        m, info = build_arm_model("none", int(cfg_model["hidden"]), cfg_model, n, seed, ref_state, deterministic)
        info = dict(info, n_slots=0, n_params_expected=spatial_param_count(
            n, int(cfg_model["hidden"]), int(cfg_model["depth"]), int(cfg_model["cond_dim"]), int(cfg_model["n_freq"]),
            "none", cfg_model.get("cond", "log_budget")), center_input_dim=3 * n, context_input_dim=0,
            ctx_proj_params=0, ctx_proj_bias=False)
        if not info["base_init_copied_from_reference"]:
            raise RuntimeError("center-only base was not copied from the reference initial state")
        return m, info
    return build_ms_model(cfg_model, n, seed, ref_state, int(n_slots), deterministic)


def n_slots_of(arm) -> int:
    return 8 * len(arm["slots"])


def ctx_input(D, sp: str, kinds: list[str]):
    """float32 [M, 8 * len(kinds), |U|] normalized contexts (slot-major kinds) or None (center-only)."""
    return None if not kinds else np.concatenate([D.norm_ctx(sp, k) for k in kinds], axis=1)


def data_digest(parent, D) -> str:
    return combined_digest(dict(parent_data=parent.state["data_sha256"], used=D.digest))


def load_data(cfg, mode, run_dir: Path, raw_dir: Path, state: dict, log):
    parent = X.Parent(cfg, raw_dir, log)
    groups = None
    if mode == "smoke":
        sj = json.loads((run_dir / "data" / "smoke_subset.json").read_text())
        groups = {sp: np.asarray(sj["groups"][sp], np.int64) for sp in ("train", "val")}
    D = X.ExtData(parent, groups)
    if data_digest(parent, D) != state["data_sha256"]:
        raise RuntimeError("data (parent arrays / subset) differ from the prepared record (refusing to mix)")
    return parent, D


# ---------------------------------------------------------------------------
# stage: prepare
# ---------------------------------------------------------------------------
def stage_prepare(cfg, mode, run_dir: Path, raw_dir: Path, log) -> dict:
    DD = run_dir / "data"
    try:
        parent = X.Parent(cfg, raw_dir, log)
        refs = ref_runs(cfg)
    except (RuntimeError, ValueError, FileNotFoundError, KeyError) as e:
        return dict(blocker=f"parent / reference contract failed: {type(e).__name__}: {e}",
                    checks=dict(parent_contract_ok=False))
    ext, s2 = refs["extension"], refs["stage2"]
    pc, pr, ct = parent.cfg, parent.pr, parent.ct
    nx, ny = int(ct.info["nx"]), int(ct.info["ny"])
    exp = cfg["parent"].get("expected") or {}
    data_expected = parent.state["data_sha256"] if exp.get("data_sha256") is None else str(exp["data_sha256"])
    prefix_expected = parent.state["plan_sha256"] if exp.get("plan_sha256") is None else str(exp["plan_sha256"])
    keys = FIXED_KEYS + (PILOT_KEYS if mode == "pilot" else ())
    cfg_diff = {}
    for nm, rc in (("extension", ext.cfg), ("stage2", s2.cfg)):
        cfg_diff.update({f"{nm}:{k}": dict(width=get_dotted(cfg, k), ref=get_dotted(rc, k)) for k in keys
                         if get_dotted(cfg, k) != get_dotted(rc, k)})
    cfg_diff.update({f"parent:{k}": dict(width=get_dotted(cfg, k), ref=get_dotted(pc, k)) for k in BASE_KEYS
                     if get_dotted(cfg, k) != get_dotted(pc, k)})
    only_hidden = bool({k: v for k, v in cfg["model"].items() if k != "hidden"}
                       == {k: v for k, v in ext.cfg["model"].items() if k != "hidden"}
                       and int(cfg["model"]["hidden"]) == int(cfg["width"]["hidden"]))
    s2_ident = s2.state.get("identity") or {}
    s2_same = bool(s2_ident.get("parent") == str(parent.dir.resolve()) and s2_ident.get("extension") == str(ext.dir.resolve()))
    ext_parent_same = _abs(ext.cfg["parent"]["run_dir"]).resolve() == parent.dir.resolve()
    re_norm = AffineNorm.fit(pr.arr["train"]["x"])
    norm_eq = bool(re_norm.mean == pr.norm.mean and re_norm.std == pr.norm.std)
    own_fwd = p_forward(P1.forward_cfg(cfg, ct.source), ct.n)
    masks_ok = all(np.array_equal(own_fwd.mask(int(k)), m) for k, m in pr.masks.items())
    sel = pr.sel
    kinds_all = sorted({k for a in cfg["arms"] for k in a["slots"]})
    rings_ok = all(int(k[1:]) in pr.strides and np.array_equal(sel.ctx[k], stride_blocks(sel.row, sel.col, int(k[1:]), nx, ny))
                   for k in kinds_all)
    pos = input_position_checks(ct.labels, sel.split, sel.block, {k: sel.ctx[k] for k in kinds_all})
    tr = cfg["train"]
    n_rows_full = int(pr.arr["train"]["x"].shape[0])
    ext_epochs = int(ext.cfg["train"]["epochs"])
    full_plan = make_plan(n_rows_full, int(tr["batch_size"]), ext_epochs, pr.train_budgets, int(tr["plan_seed"]),
                          tr.get("max_batches_per_epoch"))
    prefix = truncated_plan(full_plan, int(pc["train"]["epochs"]))
    plan_rows = []
    for nm, rr in (("extension", ext), ("stage2", s2)):
        for f in sorted((rr.dir / "training" / "arms").glob("*_history.csv")):
            got = {int(r["epoch"]): r["batch_order_sha256"] for r in P1._csv(f)}
            bad = [e for e in range(1, ext_epochs + 1) if got.get(e) != full_plan.epoch_sha256[e - 1]]
            plan_rows.append(dict(source=nm, arm=f.name[:-len("_history.csv")], epochs=len(got), mismatching=len(bad),
                                  first_mismatch=bad[0] if bad else None))
    save_csv(plan_rows, DD / "plan_check.csv")
    hist_ok = bool(plan_rows) and all(r["mismatching"] == 0 and r["epochs"] == ext_epochs for r in plan_rows)
    plan_ok = bool(full_plan.sha256 == ext.state["plan_sha256"] == s2.state["plan_sha256"]
                   and full_plan.epoch_sha256 == ext.plan["epoch_sha256"] == s2.plan["epoch_sha256"])
    prefix_ok = bool(prefix.sha256 == parent.state["plan_sha256"] == prefix_expected)
    groups = None
    if mode == "smoke":
        groups = X.smoke_groups(parent, cfg["smoke"])
        save_json(dict(groups={sp: groups[sp].tolist() for sp in groups},
                       parent_center_ids={sp: pr.sel.idx(sp)[groups[sp]].tolist() for sp in groups},
                       rule="seeded subset of the parent train / val XY groups (as Stage 2 smoke); smoke statistics are "
                            "NOT the pilot data contract", seed=int(cfg["smoke"]["seed"])), DD / "smoke_subset.json")
    D = X.ExtData(parent, groups)
    # initialization: one seed-42 width-W INITIAL base for every arm; zero context projections; output == P
    ref_state = reference_init(cfg["model"], ct.n, int(cfg["seed"]), bool(tr.get("deterministic", True)))
    ref_hash = state_sha256({f"base.{k}": v for k, v in ref_state.items()}, "base.")
    irows, outs = [], []
    x = torch.as_tensor(D.norm_x("val")[:8])
    fwd = parent.fwd
    for a in cfg["arms"]:
        m, info = build_model(cfg["model"], ct.n, int(cfg["seed"]), ref_state, n_slots_of(a),
                              bool(tr.get("deterministic", True)))
        m.eval()
        exp_n = a.get("n_params")
        eq, o = True, []
        for k in (min(ct.budgets), max(ct.budgets)):
            mk = torch.as_tensor(pr.masks[k]).expand(x.shape[0], ct.n)
            inp = ArmInputs(D.norm_x("val")[:8], None if not a["slots"] else ctx_input(D, "val", a["slots"])[:8],
                            pr.u_idx, torch.device("cpu"))
            x_t, ctx = inp.batch(torch.arange(x.shape[0]), mk)
            c = torch.full((x.shape[0],), float(budget_code(int(k), fwd.n, fwd.schedule.k_min, cfg["model"]["cond"])))
            with torch.no_grad():
                y = m(x_t, mk, c, ctx)
                eq &= bool(torch.equal(y, m.base(x_t, mk, c)))
            o.append(y)
        outs.append(o)
        irows.append(dict(arm=a["id"], slots="+".join(a["slots"]) or "none", n_slots=info["n_slots"],
                          hidden=int(cfg["model"]["hidden"]), init_sha256=info["init_sha256"],
                          base_init_sha256=info["base_init_sha256"], reference_base_sha256=ref_hash,
                          n_params=info["n_params"], n_params_closed_form=info["n_params_expected"],
                          n_params_counted=count_parameters(m), n_params_config=exp_n,
                          input_dim=info["input_dim"], context_input_dim=info["context_input_dim"],
                          ctx_proj_params=info["ctx_proj_params"], ctx_proj_zero=info["ctx_proj_zero"],
                          initial_output_equals_p=eq))
        del m
    save_csv(irows, DD / "init_check.csv")
    same_out = all(torch.equal(o[i], outs[0][i]) for o in outs for i in range(len(o)))
    init_ok = bool(len({r["base_init_sha256"] for r in irows}) == 1 and irows[0]["base_init_sha256"] == ref_hash
                   and all(r["ctx_proj_zero"] and r["n_params"] == r["n_params_closed_form"] == r["n_params_counted"]
                           and (r["n_params_config"] is None or r["n_params"] == int(r["n_params_config"])) for r in irows))
    plan = X.run_plan(D, cfg)
    save_json(dict(plan.meta(), epoch_sha256=plan.epoch_sha256,
                   equals_extension_plan=(plan.sha256 == ext.state["plan_sha256"]) if not D.subset else None),
              DD / "training_plan.json")
    refs_ok = all(r["run"] in refs and r["id"] in refs[r["run"]].arms and refs[r["run"]].record(r["id"]) is not None
                  and int(refs[r["run"]].cfg["model"]["hidden"]) != int(cfg["model"]["hidden"]) for r in cfg["references"])
    data_sha = data_digest(parent, D)
    save_json(dict(parent_run=parent.dir.name, extension_run=ext.dir.name, stage2_run=s2.dir.name,
                   commits_recorded={k: cfg[k].get("commit") for k in ("parent", "extension", "stage2")},
                   parent_data_sha256=parent.state["data_sha256"], expected_data_sha256=data_expected,
                   recomputed_prefix_sha256=prefix.sha256, full_plan_sha256=full_plan.sha256,
                   extension_plan_sha256=ext.state["plan_sha256"], stage2_plan_sha256=s2.state["plan_sha256"],
                   arrays_source=parent.source, config_differences=cfg_diff, width=int(cfg["model"]["hidden"]),
                   reference_width=int(ext.cfg["model"]["hidden"]),
                   normalization=dict(mean=pr.norm.mean, std=pr.norm.std, equal=norm_eq),
                   used=dict(subset=D.subset, train_groups=D.n_groups["train"], val_groups=D.n_groups["val"],
                             used_digest=D.digest), combined_data_sha256=data_sha, identity=identity_keys(cfg),
                   input_positions=pos, references=cfg["references"],
                   note="same parent arrays / centers / normalization / masks / plan as Stage 2; no new waveform read"),
              DD / "parent_contract.json")
    no_test = parent.reader_stats is None or bool(parent.reader_stats["refused_requests"] == 0
                                                  and parent.reader_stats["only_train_val"])
    checks = dict(parent_contract_ok=bool(ct.checks["stage0_contract_ok"]),
                  parent_data_sha_expected=bool(parent.state["data_sha256"] == data_expected),
                  parent_complete=bool(parent.state.get("status") == "complete"),
                  extension_complete=ext.complete, stage2_complete=s2.complete,
                  extension_parent_is_parent=bool(ext_parent_same), stage2_same_parents=s2_same,
                  config_matches_references=not cfg_diff, model_differs_only_in_hidden=only_hidden,
                  normalization_recomputed_equal=norm_eq, masks_equal_parent=bool(masks_ok), center_rings_exact=bool(rings_ok),
                  input_positions_ok=bool(pos["ok"]), plan_prefix_digest_ok=prefix_ok, plan_equals_references=plan_ok,
                  plan_reference_histories_ok=hist_ok, init_ok=init_ok,
                  initial_output_equals_p=bool(all(r["initial_output_equals_p"] for r in irows) and same_out),
                  references_available=bool(refs_ok), no_test_waveform_read=no_test)
    if not D.subset:
        checks["run_plan_equals_extension"] = bool(plan.sha256 == ext.state["plan_sha256"])
        checks["milestones_in_references"] = bool(set(int(e) for e in tr["save_epochs"]) <= set(ext.milestones)
                                                  and set(int(e) for e in tr["save_epochs"]) <= set(s2.milestones))
    log(f"prepare: parent={parent.dir.name} ext={ext.dir.name} stage2={s2.dir.name} hidden={cfg['model']['hidden']} "
        f"params={[(r['arm'], r['n_params']) for r in irows]} init_ok={init_ok} plan={plan.sha256[:12]} "
        f"updates={plan.n_updates} cfg_diff={list(cfg_diff)}")
    bad = [k for k, v in checks.items() if v is not True]
    return dict(checks=checks, data_sha256=data_sha, plan_sha256=plan.sha256,
                blocker=f"prepare checks failed: {bad}" if bad else None)


# ---------------------------------------------------------------------------
# stage: train
# ---------------------------------------------------------------------------
def train_one(arm, parent, D, cfg, plan, run_dir: Path, raw_dir: Path, ref_state, dev, dinfo, logger, stop_after) -> dict:
    aid = arm["id"]
    ct, fwd = parent.ct, parent.fwd
    A = raw_dir / "arms" / aid
    E = run_dir / "eval" / "arms" / aid
    A.mkdir(parents=True, exist_ok=True)
    E.mkdir(parents=True, exist_ok=True)
    tr = cfg["train"]
    cond = cfg["model"]["cond"]
    milestones = sorted(int(e) for e in tr["save_epochs"])
    primary_epoch = int(tr["primary_epoch"])
    model, info = build_model(cfg["model"], ct.n, int(cfg["seed"]), ref_state, n_slots_of(arm),
                              bool(tr.get("deterministic", True)))
    model.to(dev)
    identity = dict(arm=aid, run_id=run_dir.name, config_sha256=P1.cfg_sha(cfg), data_sha256=D.w_digest,
                    plan_sha256=plan.sha256, init_sha256=info["init_sha256"])
    tin = ArmInputs(D.norm_x("train"), ctx_input(D, "train", arm["slots"]), D.u_idx, dev)
    vin = ArmInputs(D.norm_x("val"), ctx_input(D, "val", arm["slots"]), D.u_idx, dev)
    eval_budgets = [int(k) for k in ct.budgets]

    def on_milestone(m, epoch):
        rows = []
        for sp, inp in (("val", vin), ("train", tin)):
            r_, sq, _ = evaluate(m, inp, D.arr[sp]["x"], D.n_groups[sp], ct.segments, eval_budgets, D.masks, fwd, cond,
                                 D.norm.mean, D.norm.std, int(tr["eval_batch"]))
            rows += [dict(arm=aid, epoch=epoch, split=sp, status="ok", **r) for r in r_]
            if sp == "val":
                np.savez(A / f"per_wave_val_e{epoch:03d}.npz", **{f"K{k}": v for k, v in sq.items()})
        if epoch == primary_epoch:
            k0 = int(cfg["eval"]["runtime_budget"])
            save_json(dict(sparse_only={str(k): sparse_only_check(m, vin, D.arr["val"]["x"], D.masks[k], k, fwd, cond)
                                        for k in eval_budgets},
                           runtime=timed_inference(m, vin, D.masks[k0], k0, fwd, cond, int(tr["eval_batch"]))),
                      E / "primary_extras.json")
        save_csv(rows, E / f"metrics_e{epoch:03d}.csv")            # written last = milestone completion marker

    ckpt_dir = A / "checkpoints"
    resume = None
    if (ckpt_dir / "last.pt").exists():
        resume = load_checkpoint(ckpt_dir / "last.pt", identity, dev)
        logger.info(f"{aid}: resuming after epoch {resume['epoch']} (updates {resume['updates']})")
        for e in milestones:
            if e <= int(resume["epoch"]) and not (E / f"metrics_e{e:03d}.csv").exists():
                ck = load_checkpoint(ckpt_dir / f"epoch_{e:03d}.pt", identity, dev)
                model.load_state_dict(ck["model_state"])
                logger.info(f"{aid}: re-running the evaluation of milestone {e} from its checkpoint")
                on_milestone(model, e)
    res = train_arm_resumable(model, aid, tin, vin, plan, fwd, tr, cond, eval_budgets, D.masks, ckpt_dir, milestones,
                              on_milestone, logger, identity, resume=resume, stop_after_epoch=stop_after,
                              save_last=bool(tr.get("save_last_every_epoch", True)))
    if not res["complete"]:
        return dict(complete=False, epochs_done=res["epochs_done"])
    for sub in ("training/arms", "models/arms"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    hist = res["history"]
    save_csv(hist, run_dir / "training" / "arms" / f"{aid}_history.csv")
    extras = json.loads((E / "primary_extras.json").read_text()) if (E / "primary_extras.json").exists() else {}
    mrows = [r for e in milestones if (E / f"metrics_e{e:03d}.csv").exists() for r in P1._csv(E / f"metrics_e{e:03d}.csv")]
    ck_ok = all(e in res["checkpoints"] and Path(res["checkpoints"][e]["path"]).exists()
                and res["checkpoints"][e]["optimizer"]["complete"]
                and int(res["checkpoints"][e]["optimizer"]["step_max"]) == int(res["checkpoints"][e]["updates"])
                for e in milestones)
    summary = dict(
        arm=aid, slots=arm["slots"], n_slots=info["n_slots"], hidden=int(cfg["model"]["hidden"]), input_dim=info["input_dim"],
        context_input_dim=info["context_input_dim"], n_params=info["n_params"], n_params_expected=info["n_params_expected"],
        n_params_config=arm.get("n_params"), ctx_proj_params=info["ctx_proj_params"], init_sha256=info["init_sha256"],
        base_init_sha256=info["base_init_sha256"], ctx_proj_zero_init=info["ctx_proj_zero"], epochs=len(hist),
        updates=res["updates"], plan_updates=plan.n_updates, plan_consumed_ok=res["plan_consumed_ok"],
        consumed_plan_sha256=res["consumed_plan_sha256"], resumed_from_epoch=res["resumed_from"],
        history_monotone=bool([int(h["epoch"]) for h in hist] == list(range(1, len(plan.epochs) + 1))),
        milestones_done=sorted(int(e) for e in res["checkpoints"]), milestones_expected=milestones,
        milestone_evals_done=sorted(e for e in milestones if (E / f"metrics_e{e:03d}.csv").exists()),
        checkpoints={int(k): v for k, v in res["checkpoints"].items()}, checkpoints_complete=bool(ck_ok),
        last_checkpoint=str(ckpt_dir / "last.pt"), device=str(dev), device_info=dinfo, train_seconds=res["train_seconds"],
        peak_gpu_memory_bytes=res["peak_gpu_memory_bytes"], peak_rss_mb=res["peak_rss_mb"],
        sparse_only=extras.get("sparse_only"), runtime=extras.get("runtime"),
        observed_exact=bool(mrows and all(r["observed_exact"] == "True" for r in mrows)),
        metrics_finite=bool(mrows and all(r["finite"] == "True" and np.isfinite(float(r["missing_rmse"])) for r in mrows)))
    save_json(summary, run_dir / "models" / "arms" / f"{aid}.json")
    return dict(complete=True, summary=summary)


def stage_train(cfg, mode, run_dir, raw_dir, state, arms_req, stop_after, log, logger) -> dict:
    parent, D = load_data(cfg, mode, run_dir, raw_dir, state, log)
    D.w_digest = state["data_sha256"]
    plan = X.run_plan(D, cfg)
    if plan.sha256 != state["plan_sha256"]:
        raise RuntimeError("training plan differs from the prepared record (refusing to mix)")
    dev, dinfo = P1.device_of(cfg)
    log(f"train: device {dinfo}")
    ref_state = reference_init(cfg["model"], parent.ct.n, int(cfg["seed"]), bool(cfg["train"].get("deterministic", True)))
    stopped, trained = False, []
    for a in cfg["arms"]:
        aid = a["id"]
        if (arms_req is not None and aid not in arms_req) or aid in state["arms_done"]:
            continue
        log(f"train: {aid} (hidden {cfg['model']['hidden']}, slots {a['slots']})")
        try:
            out = train_one(a, parent, D, cfg, plan, run_dir, raw_dir, ref_state, dev, dinfo, logger, stop_after)
            if out["complete"]:
                state["arms_done"][aid] = dict(train_seconds=out["summary"]["train_seconds"])
                trained.append(aid)
                state["arms_progress"].pop(aid, None)
                state["arms_failed"].pop(aid, None)
            else:
                state["arms_progress"][aid] = dict(epochs_done=out["epochs_done"])
                stopped = True
        except Exception as e:  # noqa: BLE001  (recorded; the run ends with status failed)
            state["arms_failed"][aid] = f"{type(e).__name__}: {e}"
            logger.error(f"train: {aid} FAILED\n{traceback.format_exc()}")
        save_json(state, run_dir / "run_state.json")
        if stopped:
            log(f"train: stopped by --stop-after-epoch during {aid}; resume with --resume {run_dir}")
            break
    return dict(stopped=stopped, trained=trained)


# ---------------------------------------------------------------------------
# stage: report
# ---------------------------------------------------------------------------
def reference_per_wave(parent, D, rr: RefRun, rid: str, epoch: int, dev, tol: float) -> dict:
    """Stored per-wave val errors of a reused width-128 arm (row subset) + re-inference from its checkpoint."""
    rows = S2.val_rows(parent, D)
    out = dict(arm=rid, run=rr.kind, epoch=int(epoch), stored=False, checkpoint=False, per_wave_max_rel_diff=None,
               ordering_verified=None, sq=None, metrics=None)
    budgets = [int(k) for k in parent.ct.budgets]
    p = rr.raw / "arms" / rid / f"per_wave_val_e{epoch:03d}.npz"
    stored = None
    if p.exists():
        z = np.load(p)
        stored = {k: z[f"K{k}"][rows] for k in budgets}
        out["stored"] = True
    ck = rr.raw / "arms" / rid / "checkpoints" / f"epoch_{epoch:03d}.pt"
    reinf = None
    if ck.exists():
        kinds = rr.kinds(rid)
        det = bool(rr.cfg["train"].get("deterministic", True))
        ref_state = reference_init(rr.cfg["model"], parent.ct.n, int(rr.cfg["seed"]), det)
        m, _ = build_model(rr.cfg["model"], parent.ct.n, int(rr.cfg["seed"]), ref_state, 8 * len(kinds), det)
        m.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model_state"])
        m.to(dev)
        vin = ArmInputs(D.norm_x("val"), ctx_input(D, "val", kinds), D.u_idx, dev)
        r_, sq, _ = evaluate(m, vin, D.arr["val"]["x"], D.n_groups["val"], parent.ct.segments, budgets, D.masks,
                             parent.fwd, rr.cfg["model"]["cond"], D.norm.mean, D.norm.std, int(rr.cfg["train"]["eval_batch"]))
        reinf = {int(k): v for k, v in sq.items()}
        out["checkpoint"] = True
        out["metrics"] = [dict(arm=rid, epoch=int(epoch), split="val", status="reference_reinference", **r) for r in r_]
        del m, vin
    if stored is not None and reinf is not None:
        rel = max(float(np.max(np.abs(stored[k] - reinf[k]) / np.maximum(np.abs(stored[k]), 1e-30))) for k in budgets)
        out.update(per_wave_max_rel_diff=rel, ordering_verified=bool(rel <= tol))
    out["sq"] = stored if stored is not None else reinf
    return out


def stage_report(cfg, mode, run_dir: Path, raw_dir: Path, state, tag, log) -> dict:
    parent, D = load_data(cfg, mode, run_dir, raw_dir, state, log)
    runs = ref_runs(cfg)
    ct = parent.ct
    ids = [a["id"] for a in cfg["arms"]]
    refs = [r["id"] for r in cfg["references"]]
    ref_run = {r["id"]: runs[r["run"]] for r in cfg["references"]}
    tr = cfg["train"]
    milestones = sorted(int(e) for e in tr["save_epochs"])
    primary_epoch = int(tr["primary_epoch"])
    budgets, primary = [int(k) for k in ct.budgets], [int(k) for k in ct.primary]
    R, E = run_dir, run_dir / "eval"
    dev, _ = P1.device_of(cfg)
    rc = cfg["reference_check"]
    ref_epoch = {rid: {e: (e if mode == "pilot" else ref_run[rid].primary_epoch) for e in milestones} for rid in refs}
    status = {a: ("complete" if a in state["arms_done"] else ("failed" if a in state["arms_failed"] else "not_run"))
              for a in ids}
    metrics, summaries, hist = [], {}, []
    for aid in ids:
        if status[aid] != "complete":
            continue
        summaries[aid] = json.loads((R / "models" / "arms" / f"{aid}.json").read_text())
        for e in milestones:
            metrics += [{k: P1._num(v) if k not in ("arm", "split", "stratum", "status") else v for k, v in r.items()}
                        for r in P1._csv(E / "arms" / aid / f"metrics_e{e:03d}.csv")]
        hist += [dict(r, source="new") for r in P1._csv(R / "training" / "arms" / f"{aid}_history.csv")]
    for m in metrics:
        m["epoch"] = int(m["epoch"])
        m["observed_exact"] = m.get("observed_exact") in (True, "True")
        m["source"] = "new (width %d)" % int(cfg["model"]["hidden"])
    base_rows, sq_base = [], {}
    for sp in ("val", "train"):
        rows, sq = P1.baseline_eval(D, ct, sp)
        base_rows += rows
        sq_base.update(sq)
    for r in base_rows:
        r["epoch"] = None
        r["source"] = "baseline (recomputed, same centers / masks)"
    ref_rows, ref_metrics, per_wave_ref = [], [], {}
    run_metrics = {k: v.metrics() for k, v in runs.items()}
    for rid in refs:
        rr = ref_run[rid]
        for re_ in sorted(set(ref_epoch[rid].values())):
            rp = reference_per_wave(parent, D, rr, rid, re_, dev, float(rc["per_wave_rel_tol"]))
            row = {k: v for k, v in rp.items() if k not in ("sq", "metrics")}
            if rp["sq"] is not None:
                per_wave_ref[(rid, re_)] = rp["sq"]
            if not D.subset:
                auth = [m for m in run_metrics[rr.kind] if m["arm"] == rid and m["epoch"] == re_ and m["status"] == "ok"]
                rel = 0.0
                for k in budgets:
                    a = next((m for m in auth if m["split"] == "val" and m["stratum"] == "all" and int(m["K"]) == k), None)
                    if a is None or rp["sq"] is None:
                        rel = None
                        break
                    rel = max(rel, abs(S2.pooled_from_sq(rp["sq"][k], int((~D.masks[k]).sum())) - a["missing_rmse"])
                              / a["missing_rmse"])
                row.update(aggregate_max_rel_diff=rel,
                           aggregate_reproduced=None if rel is None else bool(rel <= float(rc["metric_rel_tol"])))
                if rp["metrics"] is not None:
                    cm = compare_metric_rows(rp["metrics"], [m for m in auth if m["split"] == "val"])
                    row.update(reinference_metrics_max_rel_diff=cm["max_rel_diff"])
                ref_metrics += [dict(m, source=f"{rr.kind} width {rr.cfg['model']['hidden']} (reused, authoritative)")
                                for m in auth]
            else:
                row.update(aggregate_max_rel_diff=None, aggregate_reproduced=None)
                ref_metrics += [dict(m, epoch=re_, source=f"re-inference of {rr.kind} epoch {re_} on the smoke subset")
                                for m in (rp["metrics"] or [])]
            row["paired_available"] = (rp["sq"] is not None and row.get("ordering_verified") is not False
                                       and row.get("aggregate_reproduced") is not False)
            ref_rows.append(row)
    for m in ref_metrics:
        m["observed_exact"] = m.get("observed_exact") in (True, "True")
    all_metrics = metrics + ref_metrics + base_rows
    save_csv(all_metrics, E / "metrics.csv")
    save_csv(ref_rows, E / "reference_reproduction.csv")
    n_params = {a: summaries[a]["n_params"] for a in summaries}
    for rid in refs:
        rec = ref_run[rid].record(rid)
        n_params[rid] = None if rec is None else rec["n_params"]
    source = {**{a: "new" for a in ids}, **{r: f"reference (width {ref_run[r].cfg['model']['hidden']})" for r in refs},
              "LIN": "baseline", "PCHIP": "baseline"}
    names = ids + refs + list(BASELINES)
    ranking = []
    for e in milestones:
        eo = {**{a: e for a in ids}, **{r: ref_epoch[r][e] for r in refs}, "LIN": None, "PCHIP": None}
        ranking += [dict(r, milestone=e) for r in S2.rank_table(all_metrics, names, eo, primary, budgets, source, n_params)]
    save_csv(ranking, E / "milestone_ranking.csv")
    prim_rank = [r for r in ranking if r["milestone"] == primary_epoch]
    save_csv(prim_rank, E / "primary_ranking.csv")
    blk = split_block_id(D.val_row, D.val_col, int(cfg["bootstrap"]["block_size"]), int(ct.info["nx"]))
    paired, unavailable = [], []
    comps = [tuple(c) for c in cfg["comparisons"]]
    for e in milestones:
        pw = dict(sq_base)
        for aid in summaries:
            z = np.load(raw_dir / "arms" / aid / f"per_wave_val_e{e:03d}.npz")
            for k in budgets:
                pw[(aid, k)] = z[f"K{k}"]
        for r in ref_rows:
            if r["paired_available"] and all(ref_epoch[r["arm"]][e] == r["epoch"] for _ in [0]):
                for k in budgets:
                    pw[(r["arm"], k)] = per_wave_ref[(r["arm"], r["epoch"])][k]
        rows = paired_rows(pw, comps, D.n_groups["val"], len(ct.segments), blk, budgets, primary, ct.n, D.masks,
                           int(cfg["bootstrap"]["seed"]), int(cfg["bootstrap"]["draws"]))
        done = {(r["arm"], r["reference"]) for r in rows}
        unavailable += [dict(epoch=e, arm=a, reference=r, question=q, reason="paired artifact unavailable or unverified")
                        for a, r, q in comps if (a, r) not in done]
        paired += [dict(epoch=e, reference_epoch=(ref_epoch[p["reference"]][e] if p["reference"] in refs else e), **p)
                   for p in rows]
    save_csv(paired, E / "paired_summary.csv")
    save_csv(unavailable, E / "paired_unavailable.csv")
    progress = []
    for aid in summaries:
        prev = None
        for e in milestones:
            v, t = primary_of(metrics, aid, "val", e, primary), primary_of(metrics, aid, "train", e, primary)
            progress.append(dict(arm=aid, epoch=e, val_primary_mV=None if v is None else v * 1e3,
                                 train_primary_mV=None if t is None else t * 1e3,
                                 gap_val_minus_train_mV=None if v is None or t is None else (v - t) * 1e3,
                                 val_change_from_prev_milestone_mV=None if prev is None or v is None else (v - prev) * 1e3))
            prev = v
    save_csv(progress, E / "arm_progress.csv")
    sigma = float(D.norm.std)
    curves, curve_hist = [], []
    keys = ("val_primary_logging_norm", "val_logging_missing_rmse_norm", "train_loss_norm")
    wins = tuple(int(w) for w in cfg["curves"]["windows"])
    for aid in summaries:
        h = S2.logging_curves([r for r in hist if r["arm"] == aid], primary, sigma)
        curve_hist += h
        curves += [dict(arm=aid, source="new", **c) for c in curve_summary(h, wins, keys)]
    for rid in refs:
        f = ref_run[rid].dir / "training" / "arms" / f"{rid}_history.csv"
        if f.exists():
            h = S2.logging_curves([dict(r, arm=rid) for r in P1._csv(f)], primary, sigma)
            curve_hist += h
            curves += [dict(arm=rid, source="reference (full data)", **c) for c in curve_summary(h, wins, keys)]
    for c in curves:
        if c["metric"] == "val_primary_logging_norm":
            for k in ("last", "mean", "std", "min", "max"):
                c[f"{k}_mV_approx"] = None if c.get(k) is None else c[k] * sigma * 1e3
    save_csv(curves, E / "curve_summary.csv")
    runtime, ckrows, msum = [], [], []
    for aid, s in summaries.items():
        rt = s.get("runtime") or {}
        runtime.append(dict(arm=aid, hidden=s["hidden"], n_params=s["n_params"], updates=s["updates"], epochs=s["epochs"],
                            train_seconds=s["train_seconds"], seconds_per_epoch=s["train_seconds"] / max(1, s["epochs"]),
                            infer_waves_per_second=rt.get("waves_per_second"), nfe=1, device=s["device"],
                            device_name=(s.get("device_info") or {}).get("name"),
                            peak_gpu_memory_bytes=s["peak_gpu_memory_bytes"], peak_rss_mb=s["peak_rss_mb"],
                            resumed_from_epoch=s["resumed_from_epoch"], note="timing is noisy"))
        for e, c in sorted(s["checkpoints"].items(), key=lambda kv: int(kv[0])):
            ckrows.append(dict(arm=aid, epoch=int(e), path=c["path"], sha256=c["sha256"], weights_sha256=c["weights_sha256"],
                               optimizer_sha256=c["optimizer_sha256"], updates=c["updates"],
                               optimizer_complete=c["optimizer"]["complete"], adam_step=c["optimizer"]["step_max"]))
        msum.append(dict(arm=aid, slots="+".join(s["slots"]) or "none", hidden=s["hidden"], n_slots=s["n_slots"],
                         input_dim=s["input_dim"], context_input_dim=s["context_input_dim"], ctx_proj_params=s["ctx_proj_params"],
                         n_params=s["n_params"], n_params_config=s["n_params_config"], init_sha256=s["init_sha256"],
                         base_init_sha256=s["base_init_sha256"], epochs=s["epochs"], updates=s["updates"]))
    save_csv(runtime, E / "runtime.csv")
    save_csv(ckrows, R / "training" / "checkpoints.csv")
    save_csv(msum, R / "models" / "model_summary.csv")
    save_csv(hist, R / "training" / "history.csv")
    F = R / "figures"
    PL.milestone_primary(ranking, ids, refs, F / "01_milestone_primary_rmse.png", tag)
    PL.final_ranking(prim_rank, F / "02_primary_ranking.png", tag)
    PL.rmse_by_k(prim_rank, ids + refs, budgets, F / "03_rmse_by_K.png", tag)
    PL.paired_ci([p for p in paired if p["epoch"] == primary_epoch], budgets, F / "04_paired_ci.png", tag)
    PL.last_curves(curve_hist, ids, refs, 50, F / "05_last50_logging.png", tag)
    return dict(status=status, ranking=ranking, prim_rank=prim_rank, paired=paired, unavailable=unavailable,
                progress=progress, curves=curves, summaries=summaries, ref_rows=ref_rows, runtime=runtime,
                n_val_blocks=int(np.unique(blk).size), ids=ids, refs=refs, milestones=milestones)


_f = P1._f


def write_summary(path: Path, mode, run_id, cfg, res, checks):
    pe = int(cfg["train"]["primary_epoch"])
    L = [f"# Spatial Stage 2 width extension (hidden {cfg['model']['hidden']}) — run `{run_id}` ({mode})", ""]
    if mode == "smoke":
        L += ["> **SMOKE RUN**: subset, few epochs; references re-evaluated on the same subset at their primary epoch. "
              "Pipeline validation only — NOT a research result.", ""]
    L += ["Automatically generated factual tables (draft material for Research Log 10-1).", "",
          f"## Primary ranking at epoch {pe} (val pooled missing RMSE, mean of K16/K32, mV)", "",
          "| rank | arm | source | epoch | params | primary | " + " | ".join(f"K{k}" for k in cfg["eval"]["budgets"]) + " |",
          "|---|---|---|---|---|---|" + "---|" * len(cfg["eval"]["budgets"])]
    for r in sorted(res["prim_rank"], key=lambda r: r.get("rank") or 99):
        L.append(f"| {r.get('rank', '—')} | {r['arm']} | {r['source']} | {r['epoch'] if r['epoch'] is not None else '—'} | "
                 f"{r['n_params'] if r['n_params'] is not None else '—'} | {_f(r['primary_rmse_mV'])} | "
                 + " | ".join(_f(r.get(f"K{k}_rmse_mV")) for k in cfg["eval"]["budgets"]) + " |")
    L += ["", "## Primary metric per milestone (mV)", "", "| arm | " + " | ".join(f"e{e}" for e in res["milestones"]) + " |",
          "|---|" + "---|" * len(res["milestones"])]
    for a in res["ids"] + res["refs"] + ["LIN", "PCHIP"]:
        L.append(f"| {a} | " + " | ".join(_f(next((x["primary_rmse_mV"] for x in res["ranking"]
                                                  if x["arm"] == a and x["milestone"] == e), None)) for e in res["milestones"]) + " |")
    L += ["", f"## Paired comparisons at epoch {pe} (arm − reference, primary; 95% spatial-block bootstrap, exploratory)", "",
          "| arm | reference | question | Δ (mV) | rel. gain | 95% CI (mV) | groups improved |", "|---|---|---|---|---|---|---|"]
    for p in res["paired"]:
        if p["K"] == "primary" and p["epoch"] == pe:
            L.append(f"| {p['arm']} | {p['reference']} | {p['question']} | {_f(p['delta_rmse_mV'])} | "
                     f"{_f(p['rel_gain'], '{:+.2%}')} | [{_f(p['ci95_lo_mV'])}, {_f(p['ci95_hi_mV'])}] | "
                     f"{_f(p['frac_groups_improved'], '{:.1%}')} |")
    un = [u for u in res["unavailable"] if u["epoch"] == pe]
    if un:
        L += ["", "Unavailable paired comparisons (no CI fabricated): " + ", ".join(f"{u['arm']} vs {u['reference']}" for u in un)]
    L += ["", "## Reference reuse checks", "", "| arm | run | epoch | stored | checkpoint | max rel Δ per-wave | aggregate reproduced |",
          "|---|---|---|---|---|---|---|"]
    for r in res["ref_rows"]:
        L.append(f"| {r['arm']} | {r['run']} | {r['epoch']} | {r['stored']} | {r['checkpoint']} | "
                 f"{_f(r['per_wave_max_rel_diff'], '{:.3g}')} | {r.get('aggregate_reproduced')} |")
    L += ["", "## Train / validation primary (mV)", "", "| arm | epoch | val | train | val − train |", "|---|---|---|---|---|"]
    for r in res["progress"]:
        L.append(f"| {r['arm']} | {r['epoch']} | {_f(r['val_primary_mV'])} | {_f(r['train_primary_mV'])} | "
                 f"{_f(r['gap_val_minus_train_mV'])} |")
    L += ["", "## Runtime", "", "| arm | params | train s | peak GPU MB |", "|---|---|---|---|"]
    for r in res["runtime"]:
        L.append(f"| {r['arm']} | {r['n_params']} | {_f(r['train_seconds'], '{:.1f}')} | "
                 f"{_f(None if r['peak_gpu_memory_bytes'] is None else r['peak_gpu_memory_bytes'] / 2**20, '{:.0f}')} |")
    L += ["", "## Checks", ""] + [f"- {k}: {v}" for k, v in checks.items() if not isinstance(v, (dict, list))]
    L += ["", "## Limits", "",
          "- Only the hidden width differs from the width-128 references (same data, plan, seed rule, optimizer, loss); "
          "initial states are equal within a width, not across widths.",
          "- Single NHF, single seed, in-file validation, 10 validation blocks: exploratory CIs; no test evaluation; "
          "300 epochs is a fixed budget, not proof of convergence."]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def verify_gate(gate: Path, args) -> int:
    st = json.loads((gate / "run_state.json").read_text())
    ck = json.loads((gate / "checks.json").read_text()) if (gate / "checks.json").exists() else {}
    cur, _, _ = P1.resolve_config(args)
    rep = dict(gate=str(gate), mode=st.get("mode"), status=st.get("status"), all_invariants_pass=ck.get("all_invariants_pass"),
               code_matches=st.get("code_sha256") == code_sha256(),
               base_config_matches=st.get("base_config_sha256") == P1.cfg_sha(load_config(args.config)),
               parent_identity_matches=st.get("identity") == identity_keys(cur))
    rep["valid"] = bool(rep["mode"] == "smoke" and rep["status"] == "complete" and rep["all_invariants_pass"] is True
                        and rep["code_matches"] and rep["base_config_matches"] and rep["parent_identity_matches"])
    print(json.dumps(rep, indent=1))
    return 0 if rep["valid"] else 4


def validate_config(cfg, args) -> None:
    ids = [a["id"] for a in cfg["arms"]]
    if len(set(ids)) != len(ids) or not ids:
        raise ValueError(f"arm ids must be unique and non-empty: {ids}")
    for a in cfg["arms"]:
        if len(a["slots"]) > 2 or any(not (k.startswith("S") and k[1:].isdigit()) for k in a["slots"]):
            raise ValueError(f"{a['id']}: slots must be 0-2 parent stride kinds, got {a['slots']}")
    if int(cfg["model"]["hidden"]) != int(cfg["width"]["hidden"]):
        raise ValueError("model.hidden must equal width.hidden")
    known = set(ids) | {r["id"] for r in cfg["references"]} | set(BASELINES)
    for r in cfg["references"]:
        if r.get("run") not in ("extension", "stage2"):
            raise ValueError(f"reference {r}: run must be extension | stage2")
    for c in cfg["comparisons"]:
        if len(c) != 3 or c[0] not in ids or c[1] not in known:
            raise ValueError(f"comparison {c}: needs [new arm, arm / reference, question]")
    if unknown := sorted(set(a.strip() for a in (args.arms or "").split(",") if a.strip()) - set(ids)):
        raise ValueError(f"--arms: unknown arm ids {unknown}")
    if int(cfg["train"]["primary_epoch"]) not in [int(e) for e in cfg["train"]["save_epochs"]]:
        raise ValueError("train.primary_epoch must be one of train.save_epochs")


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.verify_gate:
        return verify_gate(Path(args.verify_gate), args)
    if args.compare_runs:
        return S2.compare_runs(Path(args.compare_runs[0]), Path(args.compare_runs[1]))
    t_start = time.perf_counter()
    cfg, applied, base_sha = P1.resolve_config(args)
    mode = args.mode
    try:
        validate_config(cfg, args)
    except (ValueError, KeyError, TypeError) as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    csha, code = P1.cfg_sha(cfg), code_sha256()
    if args.resume:
        run_dir = Path(args.resume)
        run_dir = run_dir if run_dir.is_absolute() else (Path.cwd() / run_dir)
        state = json.loads((run_dir / "run_state.json").read_text())
        raw_dir = Path(state["raw_dir"])
        why = [w for w, bad in (("config", state["config_sha256"] != csha), ("code", state["code_sha256"] != code),
                                ("mode", state["mode"] != mode), ("parent identity", state.get("identity") != identity_keys(cfg)))
               if bad]
        if why:
            print(f"resume refused: {', '.join(why)} differ from run {run_dir.name} (start a new run instead)")
            return 4
        run_id = state["run_id"]
    else:
        run_id = args.run_id or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"_stage2w_{mode}"
        run_dir = _abs(cfg["run"]["output"]) / run_id
        raw_dir = _abs(cfg["run"]["raw_output"]) / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        raw_dir.mkdir(parents=True, exist_ok=False)
        for sub in ("data", "models", "training", "eval", "figures"):
            (run_dir / sub).mkdir()
        state = dict(run_id=run_id, mode=mode, status="running", config_sha256=csha, base_config_sha256=base_sha,
                     code_sha256=code, identity=identity_keys(cfg), raw_dir=str(raw_dir), completed=[], arms_done={},
                     arms_failed={}, arms_progress={}, data_sha256=None, plan_sha256=None)
        save_yaml(dict(config=cfg, applied_overrides=applied, mode=mode, version=__version__), run_dir / "resolved_config.yaml")
        save_json(dict(provenance(REPO), code_sha256=code, config_sha256=csha, identity=identity_keys(cfg)),
                  run_dir / "provenance.json")
        save_json(state, run_dir / "run_state.json")
        (run_dir / "commands.sh").write_text("#!/usr/bin/env bash\n# commands of this run (repository root)\n")
    with open(run_dir / "commands.sh", "a") as fp:
        fp.write(" ".join(["python"] + [json.dumps(a) if " " in a else a for a in sys.argv]) + "\n")
    set_progress("log", 30)
    logger = get_logger(run_dir, "spatial2w")
    log = logger.info
    tag = f"{mode} | run {run_id}" + (" | SMOKE: not a research result" if mode == "smoke" else "")
    arms_req = None if not args.arms else [a.strip() for a in args.arms.split(",") if a.strip()]
    wanted = list(STAGES) if args.stage == "all" else [args.stage]
    if "prepare" not in wanted and "prepare" not in state["completed"]:
        log("refused: prepare has not completed in this run")
        return 1
    stopped, res = False, None
    for st in wanted:
        if st == "prepare" and "prepare" in state["completed"]:
            continue
        if st == "report" and (stopped or not all(a["id"] in state["arms_done"] for a in cfg["arms"])):
            log("stage report: skipped (not every arm is complete)")
            continue
        t0 = time.perf_counter()
        log(f"stage {st}: start")
        if st == "prepare":
            out = stage_prepare(cfg, mode, run_dir, raw_dir, log)
            save_json(out["checks"], run_dir / "data" / "prepare_checks.json")
            if out.get("blocker"):
                state["status"] = "failed"
                save_json(state, run_dir / "run_state.json")
                save_json(dict(out["checks"], all_invariants_pass=False, blocker=out["blocker"], status="failed"),
                          run_dir / "checks.json")
                log(f"blocker: {out['blocker']}")
                return 3
            state.update(data_sha256=out["data_sha256"], plan_sha256=out["plan_sha256"])
        elif st == "train":
            tout = stage_train(cfg, mode, run_dir, raw_dir, state, arms_req, args.stop_after_epoch, log, logger)
            stopped = tout["stopped"]
            if "report" in state["completed"] and (stopped or tout.get("trained")):
                state["completed"].remove("report")
        elif st == "report":
            res = stage_report(cfg, mode, run_dir, raw_dir, state, tag, log)
        if st != "train" and st not in state["completed"]:
            state["completed"].append(st)
        save_json(state, run_dir / "run_state.json")
        log(f"stage {st}: done ({time.perf_counter() - t0:.1f}s, peak RSS {rss_mb():.0f} MB)")
    ids = [a["id"] for a in cfg["arms"]]
    complete = all(a in state["arms_done"] for a in ids)
    failed = sorted(state["arms_failed"])
    if res is None:
        if complete and not failed and "report" in state["completed"] and state.get("status") == "complete":
            log("nothing new; the existing report / complete status remain valid")
            return 0
        state["status"] = ("failed" if failed else "prepared" if (state["completed"] == ["prepare"] and not state["arms_done"]
                                                                  and not state["arms_progress"]) else "partial")
        save_json(state, run_dir / "run_state.json")
        save_json(dict(run_id=run_id, mode=mode, status=state["status"], completed=state["completed"],
                       arms_done=sorted(state["arms_done"]), arms_progress=state["arms_progress"],
                       arms_failed=state["arms_failed"], seconds_this_invocation=time.perf_counter() - t_start),
                  run_dir / "run_summary.json")
        log(f"{state['status']} run; continue with --resume {run_dir}")
        return 1 if failed else 0
    checks = dict(json.loads((run_dir / "data" / "prepare_checks.json").read_text()))
    sm = res["summaries"]
    checks.update(
        all_arms_complete=complete and not failed,
        all_milestones_complete=all(s["milestones_done"] == s["milestones_expected"]
                                    and s["milestone_evals_done"] == s["milestones_expected"] for s in sm.values()),
        history_monotone=all(s["history_monotone"] for s in sm.values()),
        same_plan_all_arms=all(s["plan_consumed_ok"] and s["consumed_plan_sha256"] == state["plan_sha256"]
                               and s["updates"] == s["plan_updates"] for s in sm.values()),
        same_base_init_all_arms=len({s["base_init_sha256"] for s in sm.values()}) == 1,
        context_columns_zero_init=all(s["ctx_proj_zero_init"] for s in sm.values()),
        param_counts_match=all(s["n_params"] == s["n_params_expected"] and (s["n_params_config"] is None
                                                                            or s["n_params"] == int(s["n_params_config"]))
                               for s in sm.values()),
        checkpoints_complete=all(s["checkpoints_complete"] and Path(s["last_checkpoint"]).exists() for s in sm.values()),
        sparse_only=all(s["sparse_only"] and all(v.get("prediction_unchanged") is True and v.get("prediction_finite") is True
                                                 for v in s["sparse_only"].values()) for s in sm.values()),
        hard_dc_exact=all(s["observed_exact"] for s in sm.values()),
        metrics_finite=all(s["metrics_finite"] for s in sm.values()),
        parent_references_verified=all(r["ordering_verified"] is not False and r.get("aggregate_reproduced") is not False
                                       for r in res["ref_rows"]),
        no_test_evaluation=True)
    checks["references"] = dict(paired_unavailable=sorted({f"{u['arm']} vs {u['reference']}@{u['epoch']}"
                                                           for u in res["unavailable"]}))
    expected = ["resolved_config.yaml", "provenance.json", "run_state.json", "data/parent_contract.json",
                "data/plan_check.csv", "data/init_check.csv", "data/training_plan.json", "data/prepare_checks.json",
                "models/model_summary.csv", "training/history.csv", "training/checkpoints.csv", "eval/metrics.csv",
                "eval/milestone_ranking.csv", "eval/primary_ranking.csv", "eval/paired_summary.csv", "eval/arm_progress.csv",
                "eval/curve_summary.csv", "eval/runtime.csv", "eval/reference_reproduction.csv"] + [
        f"figures/{f}" for f in ("01_milestone_primary_rmse.png", "02_primary_ranking.png", "03_rmse_by_K.png",
                                 "04_paired_ci.png", "05_last50_logging.png")]
    expected += ["data/smoke_subset.json"] if mode == "smoke" else []
    write_summary(run_dir / "summary.md", mode, run_id, cfg, res, checks)
    missing = [e for e in expected + ["summary.md"] if not (run_dir / e).is_file()]
    checks["required_outputs_present"] = not missing
    checks["missing_outputs"] = missing
    bad = [k for k, v in checks.items() if isinstance(v, bool) and v is not True]
    checks["failed"] = bad
    checks["all_invariants_pass"] = not bad
    state["status"] = "complete" if (not bad and complete) else ("failed" if failed or (complete and bad) else "partial")
    checks["status"] = state["status"]
    save_json(checks, run_dir / "checks.json")
    save_json(state, run_dir / "run_state.json")
    save_json(dict(run_id=run_id, mode=mode, status=state["status"], arms_done=sorted(state["arms_done"]),
                   all_invariants_pass=checks["all_invariants_pass"], total_seconds_this_invocation=time.perf_counter() - t_start,
                   peak_rss_mb=rss_mb(), no_test_evaluation=True, raw_dir=str(raw_dir)), run_dir / "run_summary.json")
    log(f"status={state['status']} all_invariants_pass={checks['all_invariants_pass']} -> {run_dir}"
        + (f" FAILED: {bad}" if bad else ""))
    return 0 if checks["all_invariants_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
