"""Spatial Stage 2: multi-scale concatenation (instruction.md; Research Log 10 target).

MS-CONCAT-S4-S16 (S16 ring + S4 ring) and MS-CONCAT-S16-EXT (S16 ring + 8 further Chebyshev-16 perimeter
points): 16-slot concat SpatialP, trained from the parent seed-42 INITIAL center P for 300 epochs on the
parent Stage 1 data contract with the epoch-extension plan (resumable full checkpoints, as in the
extension). References SP-B0 / SP-CONCAT-S4 / SP-CONCAT-S16 / LIN / PCHIP are reused from the extension
run (never retrained): stored per-wave validation errors, verified against re-inference from the parent
checkpoints and against the parent metrics.

Stages (resumable):
  prepare  parent + extension contracts (data digest, normalization, masks, 300-epoch plan incl. the
           100-epoch prefix, histories), geometry, new EXT context positions (split purity, QC) and
           values (calibrated reader, train / val only), init hashes, initial output == P
           (pilot: all 1024 / 256 centers; smoke: seeded subset)
  train    both arms (or --arms), resuming from the last full checkpoint
  report   metrics, references, rankings, paired bootstrap, curves, runtime, ablation, figures, summary
Usage:
  python experiments/spatial_stage2.py --mode smoke|pilot [--stage all|prepare|train|report] [--arms ID,ID]
         [--resume RUN_DIR] [--run-id ID] [--stop-after-epoch E] [--set key=value ...]
  python experiments/spatial_stage2.py --verify-gate SMOKE_RUN_DIR
  python experiments/spatial_stage2.py --compare-runs RUN_A RUN_B
Outputs: results/spatial/stage2/<run_id>/ ; checkpoints / arrays: runs/spatial/stage2/<run_id>/.
No test waveform is read; no test metric is computed. Exit: 0 complete / prepared / partial by request,
1 failed invariant / arm, 2 config error (no run created), 3 prepare blocker, 4 resume refused / gate
invalid / runs differ.
"""
from __future__ import annotations

import argparse
import gzip
import csv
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
from src.progressive.utils import (get_dotted, get_logger, load_config, provenance, save_csv, save_json,  # noqa: E402
                                   save_yaml, set_progress)
from src.spatial import __version__  # noqa: E402
from src.spatial import plots_stage2 as PL  # noqa: E402
from src.spatial.data import SPLIT_CODE, BlockReader, read_xy_nm, sha256_array  # noqa: E402
from src.spatial.p_residual import p_forward  # noqa: E402
from src.spatial.stage1 import paired_rows  # noqa: E402
from src.spatial.stage1_data import split_block_id, stride_blocks  # noqa: E402
from src.spatial.stage1_ext import (compare_metric_rows, curve_summary, history_core, load_checkpoint,  # noqa: E402
                                    primary_of, train_arm_resumable, truncated_plan)
from src.spatial.stage1_model import build_arm_model, reference_init  # noqa: E402
from src.spatial.stage1_train import (ArmInputs, evaluate, make_plan, rss_mb, sparse_only_check,  # noqa: E402
                                      timed_inference)
from src.spatial.stage2 import (N_SLOTS, arm_offsets, build_ms_model, combined_digest, footprint,  # noqa: E402
                                gather_kind, geometry_checks, initial_output_equals_p, input_position_checks,
                                kind_blocks, measured_distances, offset_rows, qc_new_positions)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


X = _load("spatial_stage1_extension_cli", REPO / "experiments" / "spatial_stage1_extension.py")
P1 = X.P1
STAGES = ("prepare", "train", "report")
FIXED_KEYS = X.FIXED_KEYS + ("train.include_full_budget", "train.device", "eval.runtime_budget", "train.eval_batch")
PILOT_KEYS = ("train.epochs", "train.save_epochs", "train.primary_epoch", "bootstrap.draws")
BASELINES = ("LIN", "PCHIP")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(REPO / "configs" / "spatial_stage2.yaml"))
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
             + [Path(__file__).resolve(), REPO / "experiments" / "spatial_stage1.py",
                REPO / "experiments" / "spatial_stage1_extension.py"])
    for f in files:
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO / p


def identity_keys(cfg: dict) -> dict:
    """Parent identity recorded in a run and compared by the gate."""
    return dict(parent=str(_abs(cfg["parent"]["run_dir"]).resolve()),
                parent_expected=cfg["parent"].get("expected"),
                extension=str(_abs(cfg["extension"]["run_dir"]).resolve()),
                references=list(cfg["extension"]["references"]))


# ---------------------------------------------------------------------------
# extension (reference) run
# ---------------------------------------------------------------------------
class Ext:
    def __init__(self, cfg: dict):
        self.dir = _abs(cfg["extension"]["run_dir"])
        self.state = json.loads((self.dir / "run_state.json").read_text())
        self.checks = json.loads((self.dir / "checks.json").read_text())
        self.cfg = yaml.safe_load((self.dir / "resolved_config.yaml").read_text())["config"]
        if "parent" not in self.cfg or "epoch_sha256" not in json.loads((self.dir / "data" / "training_plan.json").read_text()):
            raise ValueError(f"{self.dir.name} is not an epoch-extension run (no parent reference / per-epoch plan)")
        self.raw = Path(self.state["raw_dir"])
        self.plan = json.loads((self.dir / "data" / "training_plan.json").read_text())
        self.arms = {a["id"]: a for a in self.cfg["arms"]}
        self.milestones = sorted(int(e) for e in self.cfg["train"]["save_epochs"])
        self.primary_epoch = int(self.cfg["train"]["primary_epoch"])

    def kind(self, aid: str):
        a = self.arms[aid]
        return None if a["context"] == "none" else f"S{int(a['stride'])}"

    def record(self, aid: str) -> dict | None:
        p = self.dir / "models" / "arms" / f"{aid}.json"
        return json.loads(p.read_text()) if p.exists() else None


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def slot_kinds(cfg) -> list[str]:
    return sorted({k for a in cfg["arms"] for k in a["slots"]})


def used_centers(parent, D, sp: str) -> np.ndarray:
    """Indices into the parent selection of the centers used by this run (split order)."""
    return parent.pr.sel.idx(sp)[D.groups[sp]]


def val_rows(parent, D) -> np.ndarray:
    """Row indices of this run's val rows inside the parent's full val arrays (segment-major)."""
    G = parent.pr.n_groups["val"]
    return np.concatenate([D.groups["val"] + s * G for s in range(len(parent.ct.segments))])


def ext_blocks(parent, cfg, idx: np.ndarray) -> np.ndarray:
    sel, nx, ny = parent.pr.sel, int(parent.ct.info["nx"]), int(parent.ct.info["ny"])
    return kind_blocks(sel.row[idx], sel.col[idx], "EXT", np.asarray(cfg["geometry"]["ext_offsets"]), nx, ny)


def load_data(cfg, mode, run_dir: Path, raw_dir: Path, state: dict, log):
    """Parent arrays (+ smoke subset) with the new EXT context attached as kind 'EXT' (digest-verified)."""
    parent = X.Parent(cfg, raw_dir, log)
    groups = None
    if mode == "smoke":
        sj = json.loads((run_dir / "data" / "smoke_subset.json").read_text())
        groups = {sp: np.asarray(sj["groups"][sp], np.int64) for sp in ("train", "val")}
    D = X.ExtData(parent, groups)
    shas = {}
    for sp in ("train", "val"):
        z = np.load(raw_dir / "data" / f"ext_{sp}.npz")
        D.arr[sp]["ctx"]["EXT"] = z["ctx"]
        shas[sp] = sha256_array(z["ctx"])
    digest = data_digest(parent, D, shas, cfg)
    if digest != state["data_sha256"]:
        raise RuntimeError("data (parent arrays / subset / new context) differ from the prepared record (refusing to mix)")
    return parent, D


def data_digest(parent, D, ext_shas: dict, cfg) -> str:
    offs = {a["id"]: arm_offsets(a["slots"], np.asarray(cfg["geometry"]["ext_offsets"])).tolist() for a in cfg["arms"]}
    return combined_digest(dict(parent_data=parent.state["data_sha256"], used=D.digest, ext_train=ext_shas["train"],
                                ext_val=ext_shas["val"], offsets=hashlib.sha256(json.dumps(offs).encode()).hexdigest()))


def norm16(D, sp: str, slots: list[str]) -> np.ndarray:
    """float32 [M, 16, |U|] normalized (parent train-only mean / std) contexts, slot-major kinds."""
    return np.concatenate([D.norm_ctx(sp, k) for k in slots], axis=1)


def run_plan(D, cfg):
    return X.run_plan(D, cfg)


# ---------------------------------------------------------------------------
# stage: prepare
# ---------------------------------------------------------------------------
def stage_prepare(cfg, mode, run_dir: Path, raw_dir: Path, log) -> dict:
    DD = run_dir / "data"
    try:
        parent = X.Parent(cfg, raw_dir, log)
        ext = Ext(cfg)
    except (RuntimeError, ValueError, FileNotFoundError, KeyError) as e:
        return dict(blocker=f"parent / extension contract failed: {type(e).__name__}: {e}",
                    checks=dict(parent_contract_ok=False))
    pc, pr, ct = parent.cfg, parent.pr, parent.ct
    nx, ny = int(ct.info["nx"]), int(ct.info["ny"])
    exp = cfg["parent"].get("expected") or {}
    data_expected = parent.state["data_sha256"] if exp.get("data_sha256") is None else str(exp["data_sha256"])
    prefix_expected = parent.state["plan_sha256"] if exp.get("plan_sha256") is None else str(exp["plan_sha256"])
    keys = FIXED_KEYS + (PILOT_KEYS if mode == "pilot" else ())
    cfg_diff = {k: dict(stage2=get_dotted(cfg, k), extension=get_dotted(ext.cfg, k)) for k in keys
                if get_dotted(cfg, k) != get_dotted(ext.cfg, k)}
    cfg_diff.update({f"parent:{k}": dict(stage2=get_dotted(cfg, k), parent=get_dotted(pc, k)) for k in X.FIXED_KEYS
                     if get_dotted(cfg, k) != get_dotted(pc, k)})
    ext_parent_same = _abs(ext.cfg["parent"]["run_dir"]).resolve() == parent.dir.resolve()
    re_norm = AffineNorm.fit(pr.arr["train"]["x"])
    norm_eq = bool(re_norm.mean == pr.norm.mean and re_norm.std == pr.norm.std)
    # masks: forward of this config == parent masks; union U unchanged
    fwd = parent.fwd
    own_fwd = p_forward(P1.forward_cfg(cfg, ct.source), ct.n)
    masks_ok = all(np.array_equal(own_fwd.mask(int(k)), m) for k, m in pr.masks.items())
    # center / segment alignment: the parent stride contexts are the exact rings of its centers
    sel = pr.sel
    strides_needed = sorted({int(k[1:]) for k in slot_kinds(cfg) if k != "EXT"})
    rings_ok = all(s in pr.strides and np.array_equal(sel.ctx[f"S{s}"], stride_blocks(sel.row, sel.col, s, nx, ny))
                   for s in strides_needed)
    segs_ok = list(ct.segments) == list(parent.ct.segments) and len(ct.segments) == 2
    # plan: full-data 300-epoch plan == the extension plan (per epoch), 100-epoch prefix == parent plan
    tr = cfg["train"]
    n_rows_full = int(pr.arr["train"]["x"].shape[0])
    ext_epochs = int(ext.cfg["train"]["epochs"])
    full_plan = make_plan(n_rows_full, int(tr["batch_size"]), ext_epochs, pr.train_budgets, int(tr["plan_seed"]),
                          tr.get("max_batches_per_epoch"))
    pe = int(pc["train"]["epochs"])
    prefix = truncated_plan(full_plan, pe)
    plan_rows = []
    for f in sorted((ext.dir / "training" / "arms").glob("*_history.csv")):
        rows = P1._csv(f)
        got = {int(r["epoch"]): r["batch_order_sha256"] for r in rows}
        bad = [e for e in range(1, ext_epochs + 1) if got.get(e) != full_plan.epoch_sha256[e - 1]]
        plan_rows.append(dict(source="extension_history", arm=f.name[:-len("_history.csv")], epochs=len(got),
                              mismatching=len(bad), first_mismatch=bad[0] if bad else None))
    ext_hist_ok = bool(plan_rows) and all(r["mismatching"] == 0 and r["epochs"] == ext_epochs for r in plan_rows)
    ext_plan_ok = bool(full_plan.sha256 == ext.state["plan_sha256"] == ext.plan["sha256"]
                       and full_plan.epoch_sha256 == ext.plan["epoch_sha256"])
    prefix_ok = bool(prefix.sha256 == parent.state["plan_sha256"] == prefix_expected)
    plan_rows.append(dict(source="full_plan_vs_extension", arm="", epochs=ext_epochs,
                          mismatching=sum(a != b for a, b in zip(full_plan.epoch_sha256, ext.plan["epoch_sha256"])),
                          first_mismatch=None))
    save_csv(plan_rows, DD / "plan_check.csv")
    # geometry (fixed offsets) and all-center input positions (pilot and smoke: every parent center)
    ext_off = np.asarray(cfg["geometry"]["ext_offsets"], np.int64)
    geo = geometry_checks(cfg["arms"], ext_off, int(cfg["geometry"]["outer_stride"]))
    save_csv(offset_rows(cfg["arms"], ext_off), DD / "offsets.csv")
    all_idx = np.arange(len(sel.block))
    try:
        ext_all = kind_blocks(sel.row, sel.col, "EXT", ext_off, nx, ny)
    except ValueError as e:
        return dict(blocker=f"EXT offsets leave the grid: {e}", checks=dict(geometry_ok=False))
    kinds_all = {k: (ext_all if k == "EXT" else sel.ctx[k]) for k in slot_kinds(cfg)}
    pos = {a["id"]: input_position_checks(ct.labels, sel.split, sel.block,
                                          {f"{j}:{k}": kinds_all[k] for j, k in enumerate(a["slots"])})
           for a in cfg["arms"]}
    pos_all = input_position_checks(ct.labels, sel.split, sel.block, kinds_all)
    arm_blocks = {a["id"]: np.concatenate([kinds_all[k] for k in a["slots"]], axis=1) for a in cfg["arms"]}
    with gzip.open(DD / "context_manifest.csv.gz", "wt", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["center_id", "split", "center_row", "center_col", "arm", "slot", "kind", "dy", "dx", "q_row",
                    "q_col", "q_block"])
        for a in cfg["arms"]:
            off = arm_offsets(a["slots"], ext_off)
            qb = arm_blocks[a["id"]]
            kinds = [k for k in a["slots"] for _ in range(8)]
            for i in all_idx:
                for j in range(qb.shape[1]):
                    w.writerow([int(i), sel.split[i], int(sel.row[i]), int(sel.col[i]), a["id"], j, kinds[j],
                                int(off[j, 0]), int(off[j, 1]), int(qb[i, j] // nx), int(qb[i, j] % nx), int(qb[i, j])])
    try:
        xy = read_xy_nm(ct.path, ct.info, ct.segments)
        dist = {k: measured_distances(xy, sel.block, kinds_all[k]) for k in sorted(kinds_all)}
    except Exception as e:  # noqa: BLE001  (distances are descriptive; recorded)
        dist = dict(error=f"{type(e).__name__}: {e}")
    pitch = min(ct.geometry["segments"][s]["pitch_min_nm"] for s in ct.segments)
    save_json(dict(geometry=geo, measured_distance_nm=dist, nominal_pitch_nm=pitch,
                   nominal_note="nominal distance = grid offset x pitch (axis) ; measured = in_position_x / y "
                                "difference per segment; offsets are (row, col) storage-grid steps",
                   input_positions=dict(per_arm=pos, all_kinds=pos_all)), DD / "geometry.json")
    save_json(footprint(sel.split, sel.block, arm_blocks), DD / "footprint.json")
    # used centers (smoke subset) and the new EXT values for them
    groups = None
    if mode == "smoke":
        groups = X.smoke_groups(parent, cfg["smoke"])
        save_json(dict(groups={sp: groups[sp].tolist() for sp in groups},
                       parent_center_ids={sp: pr.sel.idx(sp)[groups[sp]].tolist() for sp in groups},
                       rule="seeded subset (numpy default_rng(seed).choice without replacement, sorted) of the parent "
                            "train / val XY groups; F and B rows together; parent normalization / masks unchanged; "
                            "smoke statistics are NOT the pilot data contract", seed=int(cfg["smoke"]["seed"])),
                  DD / "smoke_subset.json")
    D = X.ExtData(parent, groups)
    reader = BlockReader(ct.path, ct.info, ct.segments, ct.labels, (SPLIT_CODE["train"], SPLIT_CODE["val"]),
                         int(pc["data"]["read_slab_blocks"]), pc["data"]["out_of_range"])
    qc, shas = {}, {}
    (raw_dir / "data").mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    try:
        for sp in ("train", "val"):
            idx = used_centers(parent, D, sp)
            blocks = ext_all[idx]
            qc[sp] = qc_new_positions(reader, blocks, sel.row[idx], sel.col[idx], idx)
            if not qc[sp]["ok"]:
                continue
            arr = gather_kind(reader, blocks, ct.segments, pr.u_idx)
            np.savez(raw_dir / "data" / f"ext_{sp}.npz", ctx=arr, blocks=blocks)
            shas[sp] = sha256_array(arr)
            D.arr[sp]["ctx"]["EXT"] = arr
    finally:
        read_blocks = np.flatnonzero(reader.lut >= 0)
        rstats = dict(reader.stats, blocks_cached=int(read_blocks.size), seconds=time.perf_counter() - t0,
                      only_train_val=bool(np.all(np.isin(ct.labels.ravel()[read_blocks],
                                                         [SPLIT_CODE["train"], SPLIT_CODE["val"]]))))
        reader.close()
    qc_ok = all(q["ok"] for q in qc.values())
    save_json(dict(qc=qc, reader=rstats, units="V (calibrated by the reader; parent normalization applied in the model "
                                               "input only)", segments=list(ct.segments)), DD / "qc.json")
    no_test = bool(rstats["refused_requests"] == 0 and rstats["only_train_val"]
                   and (parent.reader_stats is None or (parent.reader_stats["refused_requests"] == 0
                                                        and parent.reader_stats["only_train_val"])))
    # initialization (seed-42 INITIAL center P; never trained weights) and initial output == P
    ref_state = reference_init(cfg["model"], ct.n, int(cfg["seed"]), bool(tr.get("deterministic", True)))
    b0_rec, p_b0 = ext.record("SP-B0"), parent.arm_record("SP-B0")
    irows, inits = [], set()
    init_out_ok = True
    for a in cfg["arms"]:
        m, info = build_ms_model(cfg["model"], ct.n, int(cfg["seed"]), ref_state, N_SLOTS,
                                 bool(tr.get("deterministic", True)))
        inits.add(info["init_sha256"])
        eq = True
        if qc_ok:
            x = torch.as_tensor(D.norm_x("val")[:8])
            u = torch.as_tensor(pr.u_idx)
            cu = torch.as_tensor(norm16(D, "val", a["slots"])[:8])
            for k in (min(ct.budgets), max(ct.budgets)):
                mk = torch.as_tensor(pr.masks[k]).expand(x.shape[0], ct.n)
                inp = ArmInputs.__new__(ArmInputs)
                inp.x, inp.ctx, inp.u, inp.n, inp.device = x, cu, u, ct.n, torch.device("cpu")
                x_t, ctx = inp.batch(torch.arange(x.shape[0]), mk)
                c = torch.full((x.shape[0],), float(budget_code(int(k), fwd.n, fwd.schedule.k_min, cfg["model"]["cond"])))
                eq &= initial_output_equals_p(m, x_t, mk, c, ctx) and tuple(ctx.shape) == (x.shape[0], N_SLOTS, ct.n)
        init_out_ok &= eq
        irows.append(dict(arm=a["id"], slots="+".join(a["slots"]), init_sha256=info["init_sha256"],
                          base_init_sha256=info["base_init_sha256"],
                          extension_sp_b0_init_sha256=None if b0_rec is None else b0_rec["init_sha256"],
                          parent_sp_b0_init_sha256=None if p_b0 is None else p_b0["init_sha256"],
                          n_params=info["n_params"], n_params_expected=info["n_params_expected"],
                          input_dim=info["input_dim"], center_input_dim=info["center_input_dim"],
                          context_input_dim=info["context_input_dim"],
                          ctx_proj_shape="x".join(map(str, info["ctx_proj_shape"])), ctx_proj_bias=info["ctx_proj_bias"],
                          ctx_proj_params=info["ctx_proj_params"], ctx_proj_zero=info["ctx_proj_zero"],
                          initial_output_equals_p=eq if qc_ok else None))
        del m
    save_csv(irows, DD / "init_check.csv")
    init_ok = bool(len(inits) == 1 and all(r["ctx_proj_zero"] and r["n_params"] == r["n_params_expected"]
                                           and r["base_init_sha256"] == r["extension_sp_b0_init_sha256"]
                                           == r["parent_sp_b0_init_sha256"] for r in irows))
    plan = run_plan(D, cfg)
    save_json(dict(plan.meta(), epoch_sha256=plan.epoch_sha256,
                   equals_extension_plan=(plan.sha256 == ext.state["plan_sha256"]) if not D.subset else None,
                   note="pilot: the extension 300-epoch plan (epochs 1-100 = parent plan); smoke: plan over the subset rows"),
              DD / "training_plan.json")
    refs_ok = all(r in ext.arms and ext.record(r) is not None for r in cfg["extension"]["references"])
    data_sha = data_digest(parent, D, shas, cfg) if qc_ok else None
    contract = dict(parent_run=parent.dir.name, parent_commit_recorded=cfg["parent"].get("commit"),
                    extension_run=ext.dir.name, extension_commit_recorded=cfg["extension"].get("commit"),
                    parent_data_sha256=parent.state["data_sha256"], expected_data_sha256=data_expected,
                    parent_plan_sha256=parent.state["plan_sha256"], expected_prefix_sha256=prefix_expected,
                    recomputed_prefix_sha256=prefix.sha256, extension_plan_sha256=ext.state["plan_sha256"],
                    recomputed_full_plan_sha256=full_plan.sha256, extension_data_sha256=ext.state["data_sha256"],
                    extension_full_data_digest_recomputed=X.ExtData(parent, None).digest,
                    arrays_source=parent.source, arrays_dir=str(parent.raw), config_differences=cfg_diff,
                    normalization=dict(mean=pr.norm.mean, std=pr.norm.std, recomputed_mean=re_norm.mean,
                                       recomputed_std=re_norm.std, equal=norm_eq),
                    counts=dict(train_groups=pr.n_groups["train"], val_groups=pr.n_groups["val"],
                                train_waves=n_rows_full, val_waves=int(pr.arr["val"]["x"].shape[0])),
                    used=dict(subset=D.subset, train_groups=D.n_groups["train"], val_groups=D.n_groups["val"],
                              used_digest=D.digest),
                    new_context=dict(kind="EXT", offsets=ext_off.tolist(), sha256=shas, units="V",
                                     shape={sp: list(D.arr[sp]["ctx"]["EXT"].shape) for sp in shas}),
                    combined_data_sha256=data_sha, identity=identity_keys(cfg),
                    references=cfg["extension"]["references"],
                    note="parent hashes (data / plan) are verified separately from the new context digest and the "
                         "combined input digest (combined = parent data + used subset + EXT arrays + offsets)")
    save_json(contract, DD / "parent_contract.json")
    checks = dict(parent_contract_ok=bool(ct.checks["stage0_contract_ok"]),
                  parent_data_sha_expected=bool(parent.state["data_sha256"] == data_expected),
                  parent_complete=bool(parent.state.get("status") == "complete"),
                  extension_complete=bool(ext.state.get("status") == "complete" and ext.checks.get("all_invariants_pass") is True),
                  extension_parent_is_parent=bool(ext_parent_same),
                  extension_data_digest_equal=bool(contract["extension_full_data_digest_recomputed"] == ext.state["data_sha256"]),
                  config_matches_extension=not cfg_diff, normalization_recomputed_equal=norm_eq, masks_equal_parent=bool(masks_ok),
                  center_rings_exact=bool(rings_ok), segments_fb=bool(segs_ok), plan_prefix_digest_ok=prefix_ok,
                  plan_equals_extension=ext_plan_ok, plan_extension_histories_ok=ext_hist_ok,
                  geometry_ok=geo["geometry_ok"], input_positions_ok=bool(pos_all["ok"] and all(p["ok"] for p in pos.values())),
                  new_context_qc_ok=bool(qc_ok), no_test_waveform_read=no_test, init_ok=init_ok,
                  initial_output_equals_p=bool(init_out_ok and qc_ok), references_available=bool(refs_ok))
    if not D.subset:
        checks["run_plan_equals_extension"] = bool(plan.sha256 == ext.state["plan_sha256"])
        checks["milestones_in_extension"] = bool(set(int(e) for e in tr["save_epochs"]) <= set(ext.milestones))
    log(f"prepare: parent={parent.dir.name} ext={ext.dir.name} arrays={parent.source} data={parent.state['data_sha256'][:12]} "
        f"prefix={prefix.sha256[:12]} full_plan={full_plan.sha256[:12]} geometry={geo['geometry_ok']} "
        f"positions={checks['input_positions_ok']} qc={ {sp: q['n_failed'] for sp, q in qc.items()} } "
        f"init={init_ok} used={D.n_groups} plan={plan.sha256[:12]} updates={plan.n_updates} cfg_diff={list(cfg_diff)}")
    bad = [k for k, v in checks.items() if v is not True]
    blocker = None
    if bad:
        blocker = f"prepare checks failed: {bad}"
        if not qc_ok:
            blocker += f"; new-context QC failures: { {sp: (q['n_failed'], q['failures'][:5]) for sp, q in qc.items()} }"
    return dict(checks=checks, data_sha256=data_sha, plan_sha256=plan.sha256, blocker=blocker)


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
    model, info = build_ms_model(cfg["model"], ct.n, int(cfg["seed"]), ref_state, N_SLOTS,
                                 bool(tr.get("deterministic", True)))
    model.to(dev)
    identity = dict(arm=aid, run_id=run_dir.name, config_sha256=P1.cfg_sha(cfg), data_sha256=D.s2_digest,
                    plan_sha256=plan.sha256, init_sha256=info["init_sha256"])
    tin = ArmInputs(D.norm_x("train"), norm16(D, "train", arm["slots"]), D.u_idx, dev)
    vin = ArmInputs(D.norm_x("val"), norm16(D, "val", arm["slots"]), D.u_idx, dev)
    eval_budgets = [int(k) for k in ct.budgets]
    abl = cfg.get("ablation") or {}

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
            extras = dict(sparse_only={str(k): sparse_only_check(m, vin, D.arr["val"]["x"], D.masks[k], k, fwd, cond)
                                       for k in eval_budgets},
                          runtime=timed_inference(m, vin, D.masks[k0], k0, fwd, cond, int(tr["eval_batch"])))
            if abl.get("enabled") and abl.get("arm") == aid:
                arows = []
                for name, (lo, hi) in abl["zero_slot_groups"].items():
                    ctx = vin.ctx.clone()
                    ctx[:, int(lo):int(hi)] = 0.0
                    sub = ArmInputs.__new__(ArmInputs)
                    sub.x, sub.ctx, sub.u, sub.n, sub.device = vin.x, ctx, vin.u, vin.n, vin.device
                    r_, _, _ = evaluate(m, sub, D.arr["val"]["x"], D.n_groups["val"], ct.segments, eval_budgets, D.masks,
                                        fwd, cond, D.norm.mean, D.norm.std, int(tr["eval_batch"]))
                    arows += [dict(arm=aid, epoch=epoch, ablation=name, slots_zeroed=f"{lo}-{hi - 1}", **r)
                              for r in r_ if r["stratum"] == "all"]
                save_csv(arows, E / "ablation.csv")
            save_json(extras, E / "primary_extras.json")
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
    eps = [int(h["epoch"]) for h in hist]
    save_csv(hist, run_dir / "training" / "arms" / f"{aid}_history.csv")
    extras = json.loads((E / "primary_extras.json").read_text()) if (E / "primary_extras.json").exists() else {}
    mrows = [r for e in milestones if (E / f"metrics_e{e:03d}.csv").exists() for r in P1._csv(E / f"metrics_e{e:03d}.csv")]
    ck_ok = all(e in res["checkpoints"] and Path(res["checkpoints"][e]["path"]).exists()
                and res["checkpoints"][e]["optimizer"]["complete"]
                and int(res["checkpoints"][e]["optimizer"]["step_max"]) == int(res["checkpoints"][e]["updates"])
                for e in milestones)
    summary = dict(
        arm=aid, slots=arm["slots"], context="concat", n_slots=N_SLOTS, hidden=info["hidden"], input_dim=info["input_dim"],
        center_input_dim=info["center_input_dim"], context_input_dim=info["context_input_dim"], n_params=info["n_params"],
        n_params_expected=info["n_params_expected"], ctx_proj_params=info["ctx_proj_params"],
        init_sha256=info["init_sha256"], base_init_sha256=info["base_init_sha256"], ctx_proj_zero_init=info["ctx_proj_zero"],
        epochs=len(hist), updates=res["updates"], plan_updates=plan.n_updates, plan_consumed_ok=res["plan_consumed_ok"],
        consumed_plan_sha256=res["consumed_plan_sha256"], resumed_from_epoch=res["resumed_from"],
        history_monotone=bool(eps == list(range(1, len(plan.epochs) + 1))),
        milestones_done=sorted(int(e) for e in res["checkpoints"]), milestones_expected=milestones,
        milestone_evals_done=sorted(e for e in milestones if (E / f"metrics_e{e:03d}.csv").exists()),
        checkpoints={int(k): v for k, v in res["checkpoints"].items()}, checkpoints_complete=bool(ck_ok),
        last_checkpoint=str(ckpt_dir / "last.pt"), device=str(dev), device_info=dinfo,
        train_seconds=res["train_seconds"], peak_gpu_memory_bytes=res["peak_gpu_memory_bytes"],
        peak_rss_mb=res["peak_rss_mb"], loss_after_dc=res["loss_after_dc"], sparse_only=extras.get("sparse_only"),
        runtime=extras.get("runtime"),
        observed_exact=bool(mrows and all(r["observed_exact"] == "True" for r in mrows)),
        metrics_finite=bool(mrows and all(r["finite"] == "True" and np.isfinite(float(r["missing_rmse"])) for r in mrows)))
    save_json(summary, run_dir / "models" / "arms" / f"{aid}.json")
    return dict(complete=True, summary=summary)


def stage_train(cfg, mode, run_dir, raw_dir, state, arms_req, stop_after, log, logger) -> dict:
    parent, D = load_data(cfg, mode, run_dir, raw_dir, state, log)
    D.s2_digest = state["data_sha256"]
    plan = run_plan(D, cfg)
    if plan.sha256 != state["plan_sha256"]:
        raise RuntimeError("training plan differs from the prepared record (refusing to mix)")
    dev, dinfo = P1.device_of(cfg)
    log(f"train: device {dinfo}")
    ref_state = reference_init(cfg["model"], parent.ct.n, int(cfg["seed"]), bool(cfg["train"].get("deterministic", True)))
    stopped, trained = False, []
    for a in cfg["arms"]:
        aid = a["id"]
        if arms_req is not None and aid not in arms_req:
            continue
        if aid in state["arms_done"]:
            log(f"train: {aid} already complete, skipped")
            continue
        log(f"train: {aid} (slots {a['slots']})")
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
        if aid in state["arms_done"]:
            with open(run_dir / "completed.tsv", "a") as fp:
                fp.write(f"arm:{aid}\t{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\t"
                         f"{state['arms_done'][aid]['train_seconds']:.1f}\n")
        if stopped:
            log(f"train: stopped by --stop-after-epoch during {aid}; resume with --resume {run_dir}")
            break
    return dict(stopped=stopped, trained=trained)


# ---------------------------------------------------------------------------
# stage: report
# ---------------------------------------------------------------------------
def reference_per_wave(cfg, parent, D, ext: Ext, rid: str, epoch: int, dev, tol: float) -> dict:
    """Validation per-wave squared missing errors of a reused reference arm at `epoch` for this run's val
    rows: the stored extension arrays (row subset) and a re-inference from the extension checkpoint
    (inference only, same pipeline); both are compared when available."""
    rows = val_rows(parent, D)
    out = dict(arm=rid, epoch=int(epoch), stored=False, checkpoint=False, per_wave_max_abs_diff=None,
               per_wave_max_rel_diff=None, ordering_verified=None, sq=None, metrics=None)
    p = ext.raw / "arms" / rid / f"per_wave_val_e{epoch:03d}.npz"
    budgets = [int(k) for k in parent.ct.budgets]
    stored = None
    if p.exists():
        z = np.load(p)
        stored = {k: z[f"K{k}"][rows] for k in budgets}
        out["stored"] = True
    ck = ext.raw / "arms" / rid / "checkpoints" / f"epoch_{epoch:03d}.pt"
    reinf = None
    if ck.exists():
        a = ext.arms[rid]
        ref_state = reference_init(ext.cfg["model"], parent.ct.n, int(ext.cfg["seed"]),
                                   bool(ext.cfg["train"].get("deterministic", True)))
        m, _ = build_arm_model(a["context"], int(ext.cfg["model"]["hidden"]), ext.cfg["model"], parent.ct.n,
                               int(ext.cfg["seed"]), ref_state, bool(ext.cfg["train"].get("deterministic", True)))
        m.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model_state"])
        m.to(dev)
        kind = ext.kind(rid)
        vin = ArmInputs(D.norm_x("val"), D.norm_ctx("val", kind), D.u_idx, dev)
        r_, sq, _ = evaluate(m, vin, D.arr["val"]["x"], D.n_groups["val"], parent.ct.segments, budgets, D.masks,
                             parent.fwd, ext.cfg["model"]["cond"], D.norm.mean, D.norm.std,
                             int(ext.cfg["train"]["eval_batch"]))
        reinf = {int(k): v for k, v in sq.items()}
        out["checkpoint"] = True
        out["metrics"] = [dict(arm=rid, epoch=int(epoch), split="val", status="reference_reinference", **r) for r in r_]
        del m, vin
    if stored is not None and reinf is not None:
        d = max(float(np.max(np.abs(stored[k] - reinf[k]))) for k in budgets)
        rel = max(float(np.max(np.abs(stored[k] - reinf[k]) / np.maximum(np.abs(stored[k]), 1e-30))) for k in budgets)
        out.update(per_wave_max_abs_diff=d, per_wave_max_rel_diff=rel, ordering_verified=bool(rel <= tol))
    out["sq"] = stored if stored is not None else reinf
    return out


def pooled_from_sq(sq: np.ndarray, n_missing: int) -> float:
    return float(np.sqrt(sq.sum() / (sq.size * n_missing)))


def rank_table(metrics: list, names: list, epoch_of: dict, primary, budgets, source: dict, n_params: dict) -> list:
    """One row per arm at its epoch (epoch_of[name]; None for baselines): val pooled missing RMSE (mV)."""
    val = {(m["arm"], m["epoch"], int(m["K"])): m["missing_rmse"] for m in metrics
           if m["split"] == "val" and m["stratum"] == "all"}
    out = []
    for nm in names:
        e = epoch_of.get(nm)
        ks = [val.get((nm, e, int(k))) for k in primary]
        prim = float(np.mean(ks)) if all(v is not None and np.isfinite(v) for v in ks) else None
        out.append(dict(arm=nm, source=source.get(nm), epoch=e, n_params=n_params.get(nm),
                        primary_rmse_V=prim, primary_rmse_mV=None if prim is None else prim * 1e3,
                        **{f"K{k}_rmse_mV": (None if val.get((nm, e, int(k))) is None else val[(nm, e, int(k))] * 1e3)
                           for k in budgets}))
    ref = {r["arm"]: r["primary_rmse_V"] for r in out}
    for r in out:
        for rf in ("SP-B0", "SP-CONCAT-S16"):
            if ref.get(rf) and r["primary_rmse_V"] is not None:
                r[f"rel_gain_vs_{rf}"] = (ref[rf] - r["primary_rmse_V"]) / ref[rf]
    ranked = sorted([r for r in out if r["primary_rmse_V"] is not None], key=lambda r: r["primary_rmse_V"])
    for i, r in enumerate(ranked):
        r["rank"] = i + 1
    return out


def logging_curves(hist: list, primary, sigma: float) -> list:
    """Adds the primary logging value (mean of val_K16/K32 normalized logging RMSE) and its approximate mV."""
    out = []
    for h in hist:
        v = [float(h[f"val_K{k}_norm"]) for k in primary]
        pv = float(np.mean(v))
        out.append(dict(h, val_primary_logging_norm=pv, val_primary_logging_mV_approx=pv * sigma * 1e3))
    return out


def stage_report(cfg, mode, run_dir: Path, raw_dir: Path, state, tag, log) -> dict:
    parent, D = load_data(cfg, mode, run_dir, raw_dir, state, log)
    ext = Ext(cfg)
    ct = parent.ct
    ids = [a["id"] for a in cfg["arms"]]
    refs = list(cfg["extension"]["references"])
    hist_ids = [h for h in cfg["extension"].get("historical", []) if h in ext.arms]
    tr = cfg["train"]
    milestones = sorted(int(e) for e in tr["save_epochs"])
    primary_epoch = int(tr["primary_epoch"])
    budgets, primary = [int(k) for k in ct.budgets], [int(k) for k in ct.primary]
    R, E = run_dir, run_dir / "eval"
    dev, _ = P1.device_of(cfg)
    rc = cfg["reference_check"]
    ref_epoch = {e: (e if mode == "pilot" else ext.primary_epoch) for e in milestones}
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
        m["source"] = "new"
    # LIN / PCHIP on this run's rows
    base_rows, sq_base = [], {}
    for sp in ("val", "train"):
        rows, sq = P1.baseline_eval(D, ct, sp)
        base_rows += rows
        sq_base.update(sq)
    for r in base_rows:
        r["epoch"] = None
        r["source"] = "baseline (recomputed, same centers / masks)"
    # references: stored per-wave errors (+ re-inference check) and metrics
    ext_metrics = [{k: P1._num(v) if k not in ("arm", "split", "stratum", "status") else v for k, v in r.items()}
                   for r in P1._csv(ext.dir / "eval" / "metrics.csv")]
    for m in ext_metrics:
        m["epoch"] = None if m.get("epoch") in (None, "") else int(m["epoch"])
    ref_rows, ref_metrics, per_wave_ref = [], [], {}
    for rid in refs:
        for re_ in sorted(set(ref_epoch.values())):
            rp = reference_per_wave(cfg, parent, D, ext, rid, re_, dev, float(rc["per_wave_rel_tol"]))
            row = {k: v for k, v in rp.items() if k not in ("sq", "metrics")}
            if rp["sq"] is not None:
                per_wave_ref[(rid, re_)] = rp["sq"]
            if not D.subset:
                auth = [m for m in ext_metrics if m["arm"] == rid and m["epoch"] == re_ and m["status"] == "ok"]
                rel = 0.0
                for k in budgets:
                    a = next((m for m in auth if m["split"] == "val" and m["stratum"] == "all" and int(m["K"]) == k), None)
                    if a is None or rp["sq"] is None:
                        rel = None
                        break
                    v = pooled_from_sq(rp["sq"][k], int((~D.masks[k]).sum()))
                    rel = max(rel, abs(v - a["missing_rmse"]) / a["missing_rmse"])
                row.update(aggregate_max_rel_diff=rel, aggregate_reproduced=None if rel is None
                           else bool(rel <= float(rc["metric_rel_tol"])))
                if rp["metrics"] is not None:
                    cm = compare_metric_rows([m for m in rp["metrics"]],
                                             [m for m in auth if m["split"] == "val"])
                    row.update(reinference_metrics_max_rel_diff=cm["max_rel_diff"], reinference_metrics_exact=cm["exact"])
                ref_metrics += [dict(m, source="extension (reused, authoritative)") for m in auth]
            else:
                row.update(aggregate_max_rel_diff=None, aggregate_reproduced=None)
                ref_metrics += [dict(m, epoch=re_, source=f"re-inference of extension epoch {re_} on the smoke subset")
                                for m in (rp["metrics"] or [])]
            row["paired_available"] = rp["sq"] is not None and row.get("ordering_verified") is not False \
                and row.get("aggregate_reproduced") is not False
            ref_rows.append(row)
    if not D.subset:
        for hid in hist_ids:
            ref_metrics += [dict(m, source="extension (historical; aggregate only)") for m in ext_metrics
                            if m["arm"] == hid and m["status"] == "ok" and m["epoch"] in set(ref_epoch.values())]
    for m in ref_metrics:
        m["observed_exact"] = m.get("observed_exact") in (True, "True")
    all_metrics = metrics + ref_metrics + base_rows
    save_csv(all_metrics, E / "metrics.csv")
    save_csv(ref_rows, E / "reference_reproduction.csv")
    # rankings
    n_params = {a: summaries[a]["n_params"] for a in summaries}
    for rid in refs + hist_ids:
        rec = ext.record(rid)
        n_params[rid] = None if rec is None else rec["n_params"]
    source = {**{a: "new" for a in ids}, **{r: "reference (extension)" for r in refs},
              **{h: "historical (extension)" for h in hist_ids}, "LIN": "baseline", "PCHIP": "baseline"}
    names = ids + refs + (hist_ids if not D.subset else []) + list(BASELINES)
    ranking = []
    for e in milestones:
        eo = {**{a: e for a in ids}, **{r: ref_epoch[e] for r in refs + hist_ids}, "LIN": None, "PCHIP": None}
        ranking += [dict(r, milestone=e) for r in rank_table(all_metrics, names, eo, primary, budgets, source, n_params)]
    save_csv(ranking, E / "milestone_ranking.csv")
    prim_rank = [r for r in ranking if r["milestone"] == primary_epoch]
    save_csv(prim_rank, E / "primary_ranking.csv")
    # paired comparisons (new arms vs new / reused references), every milestone
    blk = split_block_id(D.val_row, D.val_col, int(cfg["bootstrap"]["block_size"]), int(ct.info["nx"]))
    paired, unavailable = [], []
    for e in milestones:
        pw = dict(sq_base)
        for aid in summaries:
            z = np.load(raw_dir / "arms" / aid / f"per_wave_val_e{e:03d}.npz")
            for k in budgets:
                pw[(aid, k)] = z[f"K{k}"]
        ok_ref = {r["arm"] for r in ref_rows if r["epoch"] == ref_epoch[e] and r["paired_available"]}
        for rid in refs:
            if rid in ok_ref:
                for k in budgets:
                    pw[(rid, k)] = per_wave_ref[(rid, ref_epoch[e])][k]
        comps = [(a, r, q) for a, r, q in cfg["comparisons"]]
        rows = paired_rows(pw, comps, D.n_groups["val"], len(ct.segments), blk, budgets, primary, ct.n, D.masks,
                           int(cfg["bootstrap"]["seed"]), int(cfg["bootstrap"]["draws"]))
        done = {(r["arm"], r["reference"]) for r in rows}
        for a, r, q in comps:
            if (a, r) not in done:
                unavailable.append(dict(epoch=e, arm=a, reference=r, question=q,
                                        reason="paired artifact unavailable or unverified (no CI fabricated)"))
        paired += [dict(epoch=e, reference_epoch=(ref_epoch[e] if p["reference"] in refs else e), **p) for p in rows]
    save_csv(paired, E / "paired_summary.csv")
    save_csv(unavailable, E / "paired_unavailable.csv")
    # progress / gap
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
    # curves: new arms + references (extension histories), last 10 / 25 / 50 epochs
    sigma = float(D.norm.std)
    curves, curve_hist = [], []
    keys = ("val_primary_logging_norm", "val_logging_missing_rmse_norm", "train_loss_norm")
    for aid in summaries:
        h = logging_curves([r for r in hist if r["arm"] == aid], primary, sigma)
        curve_hist += h
        curves += [dict(arm=aid, source="new", **c) for c in curve_summary(h, tuple(int(w) for w in cfg["curves"]["windows"]), keys)]
    for rid in refs:
        f = ext.dir / "training" / "arms" / f"{rid}_history.csv"
        if f.exists():
            h = logging_curves([dict(r, arm=rid, source="reference (extension, full data)") for r in P1._csv(f)],
                               primary, sigma)
            curve_hist += h
            curves += [dict(arm=rid, source="reference (extension, full data)", **c)
                       for c in curve_summary(h, tuple(int(w) for w in cfg["curves"]["windows"]), keys)]
    for c in curves:
        if c["metric"] == "val_primary_logging_norm":
            for k in ("last", "mean", "std", "min", "max"):
                c[f"{k}_mV_approx"] = None if c.get(k) is None else c[k] * sigma * 1e3
    save_csv(curves, E / "curve_summary.csv")
    save_csv([{k: r.get(k) for k in ("arm", "source", "epoch", "train_loss_norm", "val_logging_missing_rmse_norm",
                                       "val_primary_logging_norm", "val_primary_logging_mV_approx")} for r in curve_hist],
             E / "logging_curves.csv")
    # runtime / checkpoints / models
    runtime, ckrows, msum = [], [], []
    for aid, s in summaries.items():
        rt = s.get("runtime") or {}
        runtime.append(dict(arm=aid, n_params=s["n_params"], updates=s["updates"], epochs=s["epochs"],
                            train_seconds=s["train_seconds"], seconds_per_epoch=s["train_seconds"] / max(1, s["epochs"]),
                            infer_K=rt.get("K"), infer_rows=rt.get("rows"), infer_seconds=rt.get("seconds"),
                            infer_waves_per_second=rt.get("waves_per_second"), nfe=1, device=s["device"],
                            device_name=(s.get("device_info") or {}).get("name"),
                            peak_gpu_memory_bytes=s["peak_gpu_memory_bytes"], peak_rss_mb=s["peak_rss_mb"],
                            resumed_from_epoch=s["resumed_from_epoch"], protocol=rt.get("protocol"),
                            note="timing is noisy and is not an acquisition cost"))
        for e, c in sorted(s["checkpoints"].items(), key=lambda kv: int(kv[0])):
            ckrows.append(dict(arm=aid, epoch=int(e), path=c["path"], sha256=c["sha256"], weights_sha256=c["weights_sha256"],
                               optimizer_sha256=c["optimizer_sha256"], updates=c["updates"],
                               optimizer_complete=c["optimizer"]["complete"], adam_step=c["optimizer"]["step_max"]))
        msum.append(dict(arm=aid, slots="+".join(s["slots"]), n_slots=s["n_slots"], hidden=s["hidden"],
                         center_input_dim=s["center_input_dim"], context_input_dim=s["context_input_dim"],
                         input_dim=s["input_dim"], ctx_proj_params=s["ctx_proj_params"], n_params=s["n_params"],
                         n_params_expected=s["n_params_expected"], init_sha256=s["init_sha256"],
                         epochs=s["epochs"], updates=s["updates"], device=s["device"], train_seconds=s["train_seconds"],
                         primary_checkpoint_sha256=s["checkpoints"].get(str(primary_epoch), {}).get("sha256")))
    save_csv(runtime, E / "runtime.csv")
    save_csv(ckrows, R / "training" / "checkpoints.csv")
    save_csv(msum, R / "models" / "model_summary.csv")
    save_csv(hist, R / "training" / "history.csv")
    abl = []
    for aid in summaries:
        p = E / "arms" / aid / "ablation.csv"
        if p.exists():
            abl += P1._csv(p)
    if abl:
        save_csv(abl, E / "ablation.csv")
    # figures
    F = R / "figures"
    ext_off = np.asarray(cfg["geometry"]["ext_offsets"])
    PL.geometry({a["id"]: (a["slots"], arm_offsets(a["slots"], ext_off)) for a in cfg["arms"]},
                int(cfg["geometry"]["outer_stride"]), F / "01_geometry.png", tag)
    PL.milestone_primary(ranking, ids, refs, F / "02_milestone_primary_rmse.png", tag)
    PL.final_ranking(prim_rank, F / "03_primary_ranking.png", tag)
    PL.rmse_by_k(prim_rank, ids + refs, budgets, F / "04_rmse_by_K.png", tag)
    PL.paired_ci([p for p in paired if p["epoch"] == primary_epoch], budgets, F / "05_paired_ci.png", tag)
    PL.last_curves(curve_hist, ids, refs, 50, F / "06_last50_logging.png", tag)
    return dict(status=status, ranking=ranking, prim_rank=prim_rank, paired=paired, unavailable=unavailable,
                progress=progress, curves=curves, summaries=summaries, ref_rows=ref_rows, runtime=runtime, ablation=abl,
                n_val_blocks=int(np.unique(blk).size), ids=ids, refs=refs, milestones=milestones, ref_epoch=ref_epoch)


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------
_f = P1._f


def write_summary(path: Path, mode, run_id, cfg, res, checks, contract):
    pe = int(cfg["train"]["primary_epoch"])
    L = [f"# Spatial Stage 2 (multi-scale concatenation) — run `{run_id}` ({mode})", ""]
    if mode == "smoke":
        L += ["> **SMOKE RUN**: subset, few epochs; references re-evaluated on the same subset at the extension's "
              "primary epoch. Pipeline validation only — NOT a research result.", ""]
    L += ["Automatically generated factual tables (draft material for Research Log 10). No hypothesis is decided "
          "automatically.", "", "## Data / parents", "",
          f"- Parent `{contract['parent_run']}` (data `{contract['parent_data_sha256'][:16]}…`); extension "
          f"`{contract['extension_run']}` (plan `{contract['extension_plan_sha256'][:16]}…`)",
          f"- Used: {'SUBSET ' if contract['used']['subset'] else ''}train {contract['used']['train_groups']} / val "
          f"{contract['used']['val_groups']} XY groups (F + B); new EXT context digests "
          f"{ {k: v[:12] for k, v in contract['new_context']['sha256'].items()} }",
          f"- Arms {res['ids']} (16 slots each); references {res['refs']} reused, not retrained; primary epoch {pe} "
          f"(fixed), K {cfg['eval']['primary']}; validation spatial blocks: {res['n_val_blocks']}", "",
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
        vals = [_f(next((x["primary_rmse_mV"] for x in res["ranking"] if x["arm"] == a and x["milestone"] == e), None))
                for e in res["milestones"]]
        L.append(f"| {a} | " + " | ".join(vals) + " |")
    L += ["", f"## Paired comparisons at epoch {pe} (arm − reference, primary; 95% spatial-block bootstrap, exploratory)",
          "", "| arm | reference | question | Δ (mV) | rel. gain | 95% CI (mV) | groups improved |", "|---|---|---|---|---|---|---|"]
    for p in res["paired"]:
        if p["K"] == "primary" and p["epoch"] == pe:
            L.append(f"| {p['arm']} | {p['reference']} | {p['question']} | {_f(p['delta_rmse_mV'])} | "
                     f"{_f(p['rel_gain'], '{:+.2%}')} | [{_f(p['ci95_lo_mV'])}, {_f(p['ci95_hi_mV'])}] | "
                     f"{_f(p['frac_groups_improved'], '{:.1%}')} |")
    un = [u for u in res["unavailable"] if u["epoch"] == pe]
    if un:
        L += ["", "Unavailable paired comparisons (no CI fabricated): " + ", ".join(f"{u['arm']} vs {u['reference']}" for u in un)]
    L += ["", "## Reference reuse checks", "", "| arm | epoch | stored per-wave | checkpoint | max rel Δ per-wave | "
          "aggregate reproduced | paired available |", "|---|---|---|---|---|---|---|"]
    for r in res["ref_rows"]:
        L.append(f"| {r['arm']} | {r['epoch']} | {r['stored']} | {r['checkpoint']} | {_f(r['per_wave_max_rel_diff'], '{:.3g}')} | "
                 f"{r.get('aggregate_reproduced')} | {r['paired_available']} |")
    L += ["", "## Train / validation primary (mV)", "", "| arm | epoch | val | train | val − train |", "|---|---|---|---|---|"]
    for r in res["progress"]:
        L.append(f"| {r['arm']} | {r['epoch']} | {_f(r['val_primary_mV'])} | {_f(r['train_primary_mV'])} | "
                 f"{_f(r['gap_val_minus_train_mV'])} |")
    L += ["", "## Last-window logging curves (val primary logging, approx. mV = normalized × σ; NOT the milestone metric)",
          "", "| arm | window | epochs | mean | std | min | max | slope / epoch (norm.) |", "|---|---|---|---|---|---|---|---|"]
    for c in res["curves"]:
        if c["metric"] == "val_primary_logging_norm":
            L.append(f"| {c['arm']} | {c['window']} | {c['last_epoch'] - c['window_effective'] + 1}–{c['last_epoch']} | "
                     f"{_f(c['mean_mV_approx'])} | {_f(c['std_mV_approx'])} | {_f(c['min_mV_approx'])} | "
                     f"{_f(c['max_mV_approx'])} | {_f(c['slope_per_epoch'], '{:.3g}')} |")
    if res["ablation"]:
        L += ["", "## OOD ablation (slot groups zeroed at the primary epoch; no training; not causal importance)", "",
              "| ablation | K | missing RMSE (mV) |", "|---|---|---|"]
        for r in res["ablation"]:
            L.append(f"| {r['ablation']} | {r['K']} | {_f(float(r['missing_rmse']) * 1e3)} |")
    L += ["", "## Runtime", "", "| arm | params | updates | train s | infer waves/s | peak GPU MB |", "|---|---|---|---|---|---|"]
    for r in res["runtime"]:
        L.append(f"| {r['arm']} | {r['n_params']} | {r['updates']} | {_f(r['train_seconds'], '{:.1f}')} | "
                 f"{_f(r['infer_waves_per_second'], '{:.0f}')} | "
                 f"{_f(None if r['peak_gpu_memory_bytes'] is None else r['peak_gpu_memory_bytes'] / 2**20, '{:.0f}')} |")
    L += ["", "## Checks", ""] + [f"- {k}: {v}" for k, v in checks.items() if not isinstance(v, (dict, list))]
    L += ["", "## Reading guide / limits", "",
          "- MS-CONCAT-S4-S16 vs MS-CONCAT-S16-EXT is the central contrast: same neighbour count, parameters, "
          "initialization and training; sampling geometry differs (angular sampling, distance distribution, redundancy). "
          "A difference supports complementarity under these geometries, not a physical mechanism.",
          "- New arms use more input observations (17K per center per segment) and more parameters (1,681,732) than "
          "SP-B0 / single-scale concat; no capacity-only or random control is trained here.",
          "- Fixed 300 epochs is a fair budget, not proof of convergence. Single NHF, single seed, in-file validation "
          "previously used to choose candidates, 10 validation blocks: exploratory CIs; no test evaluation.",
          "- The ablation is out-of-distribution (zeroed inputs at inference) and is not a causal importance estimate."]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# gate / compare
# ---------------------------------------------------------------------------
def verify_gate(gate: Path, args) -> int:
    """Complete smoke of the current code / base config / parent identity (not the git HEAD). Parent identity
    is taken from the config file plus any --set overrides given with --verify-gate."""
    st = json.loads((gate / "run_state.json").read_text())
    ck = json.loads((gate / "checks.json").read_text()) if (gate / "checks.json").exists() else {}
    base = load_config(args.config)
    cur, _, _ = P1.resolve_config(args)
    rep = dict(gate=str(gate), mode=st.get("mode"), status=st.get("status"), all_invariants_pass=ck.get("all_invariants_pass"),
               code_matches=st.get("code_sha256") == code_sha256(),
               base_config_matches=st.get("base_config_sha256") == P1.cfg_sha(base),
               parent_identity_matches=st.get("identity") == identity_keys(cur))
    rep["valid"] = bool(rep["mode"] == "smoke" and rep["status"] == "complete" and rep["all_invariants_pass"] is True
                        and rep["code_matches"] and rep["base_config_matches"] and rep["parent_identity_matches"])
    print(json.dumps(rep, indent=1))
    return 0 if rep["valid"] else 4


def compare_runs(a: Path, b: Path) -> int:
    out, same = [], True
    sa, sb = (json.loads((d / "run_state.json").read_text()) for d in (a, b))
    for aid in sorted(set(sa["arms_done"]) | set(sb["arms_done"])):
        ja, jb = (json.loads((d / "models" / "arms" / f"{aid}.json").read_text()) if (d / "models" / "arms" / f"{aid}.json").exists()
                  else None for d in (a, b))
        if ja is None or jb is None:
            out.append(dict(arm=aid, comparable=False))
            same = False
            continue
        eps = sorted(set(ja["checkpoints"]) | set(jb["checkpoints"]), key=int)
        w = all(ja["checkpoints"].get(e, {}).get("weights_sha256") == jb["checkpoints"].get(e, {}).get("weights_sha256") for e in eps)
        o = all(ja["checkpoints"].get(e, {}).get("optimizer_sha256") == jb["checkpoints"].get(e, {}).get("optimizer_sha256") for e in eps)
        ha, hb = (history_core(P1._csv(d / "training" / "arms" / f"{aid}_history.csv")) for d in (a, b))
        ma, mb = ([r for r in P1._csv(d / "eval" / "metrics.csv") if r["arm"] == aid] if (d / "eval" / "metrics.csv").exists()
                  else [] for d in (a, b))
        rec = dict(arm=aid, milestones=eps, weights_equal=w, optimizer_equal=o, history_equal=ha == hb, metrics_equal=ma == mb,
                   resumed_from=(ja.get("resumed_from_epoch"), jb.get("resumed_from_epoch")))
        same &= w and o and ha == hb and ma == mb
        out.append(rec)
    print(json.dumps(dict(run_a=str(a), run_b=str(b), identical=same, arms=out), indent=1))
    return 0 if same else 4


# ---------------------------------------------------------------------------
def validate_config(cfg, args) -> None:
    ids = [a["id"] for a in cfg["arms"]]
    if len(set(ids)) != len(ids) or len(ids) == 0:
        raise ValueError(f"arm ids must be unique and non-empty: {ids}")
    for a in cfg["arms"]:
        if len(a["slots"]) * 8 != N_SLOTS:
            raise ValueError(f"{a['id']}: {len(a['slots'])} kinds x 8 != {N_SLOTS} slots")
        for k in a["slots"]:
            if k != "EXT" and not (k.startswith("S") and k[1:].isdigit()):
                raise ValueError(f"{a['id']}: unknown slot kind {k}")
    if np.asarray(cfg["geometry"]["ext_offsets"]).shape != (8, 2):
        raise ValueError("geometry.ext_offsets must be 8 (dy, dx) pairs")
    known = set(ids) | set(cfg["extension"]["references"]) | set(BASELINES)
    for c in cfg["comparisons"]:
        if len(c) != 3 or c[0] not in ids or c[1] not in known:
            raise ValueError(f"comparison {c}: needs [new arm, arm / reference, question]")
    if not any(c[0] in ids and c[1] in ids for c in cfg["comparisons"]):
        raise ValueError("the new-vs-new paired comparison is mandatory")
    if unknown := sorted(set(a.strip() for a in (args.arms or "").split(",") if a.strip()) - set(ids)):
        raise ValueError(f"--arms: unknown arm ids {unknown}")
    if int(cfg["train"]["primary_epoch"]) not in [int(e) for e in cfg["train"]["save_epochs"]]:
        raise ValueError("train.primary_epoch must be one of train.save_epochs")
    if (cfg.get("ablation") or {}).get("enabled") and cfg["ablation"]["arm"] not in ids:
        raise ValueError("ablation.arm must be a new arm")


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.verify_gate:
        return verify_gate(Path(args.verify_gate), args)
    if args.compare_runs:
        return compare_runs(Path(args.compare_runs[0]), Path(args.compare_runs[1]))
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
        run_id = args.run_id or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"_stage2_{mode}"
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
        save_json(dict(provenance(REPO), code_sha256=code, config_sha256=csha, base_config_sha256=base_sha,
                       identity=identity_keys(cfg)), run_dir / "provenance.json")
        save_json(state, run_dir / "run_state.json")
        (run_dir / "completed.tsv").write_text("stage\tcompleted_utc\tseconds\n")
        (run_dir / "commands.sh").write_text("#!/usr/bin/env bash\n# commands of this run (repository root)\n")
    with open(run_dir / "commands.sh", "a") as fp:
        fp.write(" ".join(["python"] + [json.dumps(a) if " " in a else a for a in sys.argv]) + "\n")
    set_progress("log", 30)
    logger = get_logger(run_dir, "spatial2")
    log = logger.info
    tag = f"{mode} | run {run_id}" + (" | SMOKE: not a research result" if mode == "smoke" else "")
    arms_req = None if not args.arms else [a.strip() for a in args.arms.split(",") if a.strip()]
    wanted = list(STAGES) if args.stage == "all" else [args.stage]
    if "prepare" not in wanted and "prepare" not in state["completed"]:
        log("refused: prepare has not completed in this run")
        return 1
    timings, stopped, res = {}, False, None
    for st in wanted:
        if st == "prepare" and "prepare" in state["completed"]:
            log("stage prepare: already completed, skipped")
            continue
        all_done = all(a["id"] in state["arms_done"] for a in cfg["arms"])
        if st == "report" and (stopped or not all_done):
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
        timings[st] = time.perf_counter() - t0
        if st != "train" and st not in state["completed"]:
            state["completed"].append(st)
        if st != "train":
            with open(run_dir / "completed.tsv", "a") as fp:
                fp.write(f"{st}\t{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\t{timings[st]:.1f}\n")
        save_json(state, run_dir / "run_state.json")
        log(f"stage {st}: done ({timings[st]:.1f}s, peak RSS {rss_mb():.0f} MB)")

    ids = [a["id"] for a in cfg["arms"]]
    complete = all(a in state["arms_done"] for a in ids)
    failed = sorted(state["arms_failed"])
    if res is None:
        if complete and not failed and "report" in state["completed"] and state.get("status") == "complete":
            log("nothing new; the existing report / complete status remain valid")
            return 0
        if failed:
            state["status"] = "failed"
        elif state["completed"] == ["prepare"] and not state["arms_done"] and not state["arms_progress"]:
            state["status"] = "prepared"
        else:
            state["status"] = "partial"
        save_json(state, run_dir / "run_state.json")
        save_json(dict(run_id=run_id, mode=mode, status=state["status"], completed=state["completed"],
                       arms_done=sorted(state["arms_done"]), arms_progress=state["arms_progress"],
                       arms_failed=state["arms_failed"], seconds_this_invocation=time.perf_counter() - t_start,
                       prepare_checks=(json.loads((run_dir / "data" / "prepare_checks.json").read_text())
                                       if (run_dir / "data" / "prepare_checks.json").exists() else None),
                       note="not complete: report not generated in this invocation"), run_dir / "run_summary.json")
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
        same_init_all_arms=len({s["init_sha256"] for s in sm.values()}) == 1,
        context_columns_zero_init=all(s["ctx_proj_zero_init"] for s in sm.values()),
        param_counts_match=all(s["n_params"] == s["n_params_expected"] for s in sm.values())
        and len({s["n_params"] for s in sm.values()}) == 1,
        checkpoints_complete=all(s["checkpoints_complete"] and Path(s["last_checkpoint"]).exists() for s in sm.values()),
        sparse_only=all(s["sparse_only"] and all(v.get("prediction_unchanged") is True and v.get("prediction_finite") is True
                                                 for v in s["sparse_only"].values()) for s in sm.values()),
        hard_dc_exact=all(s["observed_exact"] for s in sm.values()),
        metrics_finite=all(s["metrics_finite"] for s in sm.values()),
        new_vs_new_paired_present=any(p["arm"] in ids and p["reference"] in ids for p in res["paired"]),
        parent_references_verified=all(r["ordering_verified"] is not False and r.get("aggregate_reproduced") is not False
                                       for r in res["ref_rows"]),
        no_test_evaluation=True)
    contract = json.loads((run_dir / "data" / "parent_contract.json").read_text())
    checks["references"] = dict(
        note="paired comparisons against reused references need a stored / re-inferred per-wave error; listed below",
        paired_available=sorted({f"{r['arm']}@{r['epoch']}" for r in res["ref_rows"] if r["paired_available"]}),
        paired_unavailable=sorted({f"{u['arm']} vs {u['reference']}@{u['epoch']}" for u in res["unavailable"]}))
    expected = ["resolved_config.yaml", "provenance.json", "commands.sh", "completed.tsv", "run_state.json",
                "data/parent_contract.json", "data/plan_check.csv", "data/init_check.csv", "data/training_plan.json",
                "data/prepare_checks.json", "data/offsets.csv", "data/context_manifest.csv.gz", "data/geometry.json",
                "data/footprint.json", "data/qc.json", "models/model_summary.csv", "training/history.csv",
                "training/checkpoints.csv", "eval/metrics.csv", "eval/milestone_ranking.csv", "eval/primary_ranking.csv",
                "eval/paired_summary.csv", "eval/arm_progress.csv", "eval/curve_summary.csv", "eval/logging_curves.csv",
                "eval/runtime.csv", "eval/reference_reproduction.csv"] + [f"figures/{f}" for f in (
                    "01_geometry.png", "02_milestone_primary_rmse.png", "03_primary_ranking.png", "04_rmse_by_K.png",
                    "05_paired_ci.png", "06_last50_logging.png")]
    expected += ["data/smoke_subset.json"] if mode == "smoke" else []
    write_summary(run_dir / "summary.md", mode, run_id, cfg, res, checks, contract)
    missing = [e for e in expected + ["summary.md"] if not (run_dir / e).is_file()]
    checks["required_outputs_present"] = not missing
    checks["missing_outputs"] = missing
    bad = [k for k, v in checks.items() if isinstance(v, bool) and v is not True]
    checks["failed"] = bad
    checks["failed_arms"] = state["arms_failed"]
    checks["all_invariants_pass"] = not bad
    state["status"] = "complete" if (not bad and complete) else ("failed" if failed or (complete and bad) else "partial")
    checks["status"] = state["status"]
    save_json(checks, run_dir / "checks.json")
    save_json(state, run_dir / "run_state.json")
    save_json(dict(run_id=run_id, mode=mode, version=__version__, status=state["status"], completed=state["completed"],
                   arms_done=sorted(state["arms_done"]), arms_failed=state["arms_failed"],
                   all_invariants_pass=checks["all_invariants_pass"], references=checks["references"],
                   stage_seconds_this_invocation=timings, total_seconds_this_invocation=time.perf_counter() - t_start,
                   peak_rss_mb=rss_mb(), no_test_evaluation=True, raw_dir=str(raw_dir)), run_dir / "run_summary.json")
    log(f"status={state['status']} all_invariants_pass={checks['all_invariants_pass']} -> {run_dir}"
        + (f" FAILED: {bad}" if bad else ""))
    return 0 if checks["all_invariants_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
