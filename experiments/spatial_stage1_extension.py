"""Spatial Stage 1 epoch extension (instruction.md; Research Log 09-1 target).

SP-B0 and SP-CONCAT-S1/S4/S16 are retrained from the parent Stage 1 initialization for 300 epochs on the
parent's exact data contract (manifests, row order, normalization, masks), with the parent plan extended
by the same generator (epochs 1-100 = the parent plan). Full checkpoints (model + AdamW + RNG + history)
after every epoch allow an exact resume at an epoch boundary.

Stages (resumable; an arm is recorded as done only after all its epochs and milestones finished):
  prepare  parent contract (Stage 0 contract, data digest, arrays from the parent raw cache or rebuilt
           from the manifests), fixed-config identity, 100-epoch plan prefix (digest + every parent arm /
           epoch batch hash), initialization hashes; smoke: seeded subset + full-data epoch-1 probe
  train    every arm (or --arms): resumes from its last full checkpoint when present
  report   LIN / PCHIP, milestone metrics / ranking / paired bootstrap, curves, train-val gap, runtime,
           parent reproduction table, figures 01-05, summary.md, checks.json
Usage:
  python experiments/spatial_stage1_extension.py --mode smoke|pilot [--stage all|prepare|train|report]
         [--arms ID,ID] [--resume RUN_DIR] [--run-id ID] [--stop-after-epoch E] [--set key=value ...]
  python experiments/spatial_stage1_extension.py --verify-gate SMOKE_RUN_DIR
  python experiments/spatial_stage1_extension.py --compare-runs RUN_A RUN_B   (identical weights / metrics?)
Outputs: results/spatial/stage1_extension/<run_id>/ ; checkpoints / arrays: runs/spatial/stage1_extension/<run_id>/.
No test waveform is read; no test metric is computed. Exit: 0 complete (or partial by request), 1 failed
invariant / arm, 2 config error (no run created), 3 prepare blocker, 4 resume refused / gate invalid /
runs differ.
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
from src.progressive.utils import (get_dotted, get_logger, load_config, provenance, save_csv, save_json,  # noqa: E402
                                   save_yaml, set_progress)
from src.spatial import __version__  # noqa: E402
from src.spatial import plots_stage1_ext as PL  # noqa: E402
from src.spatial.data import SPLIT_CODE, BlockReader, sha256_array  # noqa: E402
from src.spatial.p_residual import p_forward  # noqa: E402
from src.spatial.stage05 import load_contract  # noqa: E402
from src.spatial.stage1 import ctx_kind, paired_rows, primary_table, resolve_arms, validate_arms  # noqa: E402
from src.spatial.stage1_data import (gather_split, read_manifests, save_arrays, split_block_id,  # noqa: E402
                                     union_index)
from src.spatial.stage1_ext import (compare_metric_rows, curve_summary, history_core,  # noqa: E402
                                    load_checkpoint, primary_of, state_max_abs_diff, train_arm_resumable,
                                    truncated_plan)
from src.spatial.stage1_model import build_arm_model, reference_init, state_sha256  # noqa: E402
from src.spatial.stage1_train import (ArmInputs, evaluate, make_plan, rss_mb, sparse_only_check,  # noqa: E402
                                      timed_inference)


def _load_parent_cli():
    """The Stage 1 CLI module (Prepared, baseline_eval, forward_cfg, ... are reused, not copied)."""
    spec = importlib.util.spec_from_file_location("spatial_stage1_cli", REPO / "experiments" / "spatial_stage1.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P1 = _load_parent_cli()
STAGES = ("prepare", "train", "report")
FIXED_KEYS = ("seed", "model", "forward", "train.plan_seed", "train.batch_size", "train.lr", "train.weight_decay",
              "train.grad_clip", "train.loss", "train.loss_after_dc", "train.include_full_budget",
              "train.max_batches_per_epoch", "train.deterministic", "train.cpu_threads", "eval.budgets",
              "eval.primary", "bootstrap.seed", "bootstrap.block_size")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(REPO / "configs" / "spatial_stage1_extension.yaml"))
    p.add_argument("--mode", choices=("smoke", "pilot"))
    p.add_argument("--stage", choices=("all",) + STAGES, default="all")
    p.add_argument("--arms", default=None)
    p.add_argument("--run-id")
    p.add_argument("--resume")
    p.add_argument("--set", action="append", default=[], dest="overrides")
    p.add_argument("--stop-after-epoch", type=int, default=None,
                   help="stop this invocation after epoch E of the arm being trained (interruption / resume test)")
    p.add_argument("--verify-gate", metavar="SMOKE_RUN_DIR")
    p.add_argument("--compare-runs", nargs=2, metavar=("RUN_A", "RUN_B"))
    a = p.parse_args(argv)
    if not (a.verify_gate or a.compare_runs) and not a.mode:
        p.error("--mode smoke|pilot is required (no default heavy run)")
    return a


def code_sha256() -> str:
    h = hashlib.sha256()
    files = (sorted((REPO / "src" / "spatial").glob("*.py")) + sorted((REPO / "src" / "progressive").glob("*.py"))
             + [Path(__file__).resolve(), REPO / "experiments" / "spatial_stage1.py"])
    for f in files:
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO / p


def _sha_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


# ---------------------------------------------------------------------------
# parent contract and data
# ---------------------------------------------------------------------------
class Parent:
    """Parent Stage 1 run: config, Stage 0 contract, verified arrays (P1.Prepared checks the data digest
    and the parent's own 100-epoch plan digest)."""

    def __init__(self, cfg: dict, ext_raw: Path, log):
        self.dir = _abs(cfg["parent"]["run_dir"])
        self.state = json.loads((self.dir / "run_state.json").read_text())
        self.cfg = yaml.safe_load((self.dir / "resolved_config.yaml").read_text())["config"]
        self.ct = load_contract(self.cfg["stage0"]["run_dir"], REPO)
        self.fwd = p_forward(P1.forward_cfg(self.cfg, self.ct.source), self.ct.n)
        raw = Path(self.state["raw_dir"])
        have = all((raw / "data" / f"{sp}.npz").is_file() for sp in ("train", "val"))
        self.reader_stats = None
        if have and not cfg["parent"].get("force_rebuild"):
            self.source, self.raw = "parent_raw_cache (read-only)", raw
        else:
            self.source, self.raw = "rebuilt_from_parent_manifests", ext_raw / "parent_rebuild"
            if not all((self.raw / "data" / f"{sp}.npz").is_file() for sp in ("train", "val")):
                self.reader_stats = self._rebuild(log)
            else:
                stats_p = self.raw / "data" / "reader_stats.json"
                self.reader_stats = json.loads(stats_p.read_text()) if stats_p.exists() else None
        self.pr = P1.Prepared(self.ct, self.cfg, self.fwd, self.dir, self.raw, self.state)

    def _rebuild(self, log) -> dict:
        strides = [int(s) for s in self.cfg["selection"]["strides"]]
        sel = read_manifests(self.dir / "data", strides)
        tb = P1.training_budgets(self.fwd, self.cfg)
        masks = {int(k): self.fwd.mask(int(k)) for k in sorted(set(tb) | set(self.ct.budgets))}
        u_idx, _ = union_index(masks)
        (self.raw / "data").mkdir(parents=True, exist_ok=True)
        reader = BlockReader(self.ct.path, self.ct.info, self.ct.segments, self.ct.labels,
                             (SPLIT_CODE["train"], SPLIT_CODE["val"]), int(self.cfg["data"]["read_slab_blocks"]),
                             self.cfg["data"]["out_of_range"])
        for sp in ("train", "val"):
            save_arrays(gather_split(reader, sel, self.ct.segments, sp, u_idx), self.raw / "data" / f"{sp}.npz")
        read_blocks = np.flatnonzero(reader.lut >= 0)
        stats = dict(reader.stats, blocks_cached=int(read_blocks.size),
                     only_train_val=bool(np.all(np.isin(self.ct.labels.ravel()[read_blocks],
                                                        [SPLIT_CODE["train"], SPLIT_CODE["val"]]))))
        reader.close()
        save_json(stats, self.raw / "data" / "reader_stats.json")
        log(f"parent arrays rebuilt from manifests ({stats['blocks_cached']} blocks, train/val only)")
        return stats

    def arm_record(self, aid: str) -> dict | None:
        p = self.dir / "models" / "arms" / f"{aid}.json"
        return json.loads(p.read_text()) if p.exists() else None


class ExtData:
    """Arrays used by the extension: the full parent data (pilot) or a seeded XY-group subset (smoke).
    Rows stay segment-major (all F rows, then all B rows); a group keeps its F and B rows together."""

    def __init__(self, parent: Parent, groups: dict | None = None):
        pr, S = parent.pr, len(parent.ct.segments)
        self.arr, self.n_groups, self.groups = {}, {}, {}
        for sp in ("train", "val"):
            G = pr.n_groups[sp]
            g = np.arange(G) if groups is None else np.asarray(sorted(groups[sp]), np.int64)
            rows = np.concatenate([g + s * G for s in range(S)])
            self.arr[sp] = dict(x=pr.arr[sp]["x"][rows], ctx={k: v[rows] for k, v in pr.arr[sp]["ctx"].items()})
            self.n_groups[sp], self.groups[sp] = int(g.size), g
        vi = pr.sel.idx("val")[self.groups["val"]]
        self.val_row, self.val_col = pr.sel.row[vi], pr.sel.col[vi]
        self.norm, self.masks, self.u_idx, self.train_budgets = pr.norm, pr.masks, pr.u_idx, pr.train_budgets
        self.subset = groups is not None
        self.digest = _sha_json(dict(parent_data_sha256=parent.state["data_sha256"],
                                     groups={sp: sha256_array(self.groups[sp]) for sp in self.groups}))

    def norm_x(self, sp):
        return ((self.arr[sp]["x"] - self.norm.mean) / self.norm.std).astype(np.float32)

    def norm_ctx(self, sp, kind):
        if kind is None:
            return None
        return ((self.arr[sp]["ctx"][kind].astype(np.float64) - self.norm.mean) / self.norm.std).astype(np.float32)


def smoke_groups(parent: Parent, sc: dict) -> dict:
    rng = np.random.default_rng(int(sc["seed"]))
    out = {}
    for sp, key in (("train", "train_groups"), ("val", "val_groups")):
        G = parent.pr.n_groups[sp]
        out[sp] = np.sort(rng.choice(G, size=min(int(sc[key]), G), replace=False)).astype(np.int64)
    return out


def load_data(cfg: dict, mode: str, run_dir: Path, raw_dir: Path, log) -> tuple[Parent, ExtData]:
    parent = Parent(cfg, raw_dir, log)
    groups = None
    if mode == "smoke":
        sj = json.loads((run_dir / "data" / "smoke_subset.json").read_text())
        groups = {sp: np.asarray(sj["groups"][sp], np.int64) for sp in ("train", "val")}
    return parent, ExtData(parent, groups)


def run_plan(D: ExtData, cfg: dict):
    tr = cfg["train"]
    return make_plan(int(D.arr["train"]["x"].shape[0]), int(tr["batch_size"]), int(tr["epochs"]), D.train_budgets,
                     int(tr["plan_seed"]), tr.get("max_batches_per_epoch"))


# ---------------------------------------------------------------------------
# stage: prepare
# ---------------------------------------------------------------------------
def stage_prepare(cfg, mode, run_dir: Path, raw_dir: Path, log, logger) -> dict:
    D_ = run_dir / "data"
    try:
        parent = Parent(cfg, raw_dir, log)
    except (RuntimeError, ValueError, FileNotFoundError, KeyError) as e:
        return dict(blocker=f"parent contract failed: {type(e).__name__}: {e}", checks=dict(parent_contract_ok=False))
    pc, pr, ct = parent.cfg, parent.pr, parent.ct
    exp = cfg["parent"].get("expected") or {}
    cfg_diff = {k: dict(extension=get_dotted(cfg, k), parent=get_dotted(pc, k)) for k in FIXED_KEYS
                if get_dotted(cfg, k) != get_dotted(pc, k)}
    p_strides = [int(s) for s in pc["selection"]["strides"]]
    strides_ok = all(int(a["stride"]) in p_strides for a in cfg["arms"] if a.get("source") == "local")
    # null = take the parent's own record; any other value is compared as a string (never a silent fallback)
    data_expected = parent.state["data_sha256"] if exp.get("data_sha256") is None else str(exp["data_sha256"])
    plan_expected = parent.state["plan_sha256"] if exp.get("plan_sha256") is None else str(exp["plan_sha256"])
    # normalization recomputed from the parent train arrays
    re_norm = AffineNorm.fit(pr.arr["train"]["x"])
    norm_eq = bool(re_norm.mean == pr.norm.mean and re_norm.std == pr.norm.std)
    # plan prefix: the extension generator (same seed, never re-seeded) reproduces the parent plan
    tr = cfg["train"]
    pe = int(pc["train"]["epochs"])
    n_rows_full = int(pr.arr["train"]["x"].shape[0])
    full_plan = make_plan(n_rows_full, int(tr["batch_size"]), max(pe, int(tr["epochs"])), pr.train_budgets,
                          int(tr["plan_seed"]), tr.get("max_batches_per_epoch"))
    prefix = truncated_plan(full_plan, pe)
    prefix_ok = bool(prefix.sha256 == parent.state["plan_sha256"] == plan_expected)
    hrows, hist_ok = [], True
    for f in sorted((parent.dir / "training" / "arms").glob("*_history.csv")):
        rows = P1._csv(f)
        aid = f.name[:-len("_history.csv")]
        got = {int(r["epoch"]): r["batch_order_sha256"] for r in rows}
        match = [got.get(e) == prefix.epoch_sha256[e - 1] for e in range(1, pe + 1)]
        bad = [e for e, m in zip(range(1, pe + 1), match) if not m]
        hrows.append(dict(parent_arm=aid, epochs_expected=pe, epochs_in_history=len(got), epochs_matching=sum(match),
                          first_mismatch_epoch=bad[0] if bad else None))
        hist_ok &= not bad
    hist_ok &= len(hrows) > 0
    save_csv(hrows, D_ / "plan_prefix_check.csv")
    # initialization: same seed / reference state -> parent init hashes
    ref_state = reference_init(cfg["model"], ct.n, int(cfg["seed"]), bool(tr.get("deterministic", True)))
    irows, init_ok = [], True
    for a in cfg["arms"]:
        _, info = build_arm_model(a["context"], int(cfg["model"]["hidden"]), cfg["model"], ct.n, int(cfg["seed"]),
                                  ref_state, bool(tr.get("deterministic", True)))
        rec = parent.arm_record(a["id"])
        ok = rec is not None and rec["init_sha256"] == info["init_sha256"]
        init_ok &= ok
        irows.append(dict(arm=a["id"], init_sha256=info["init_sha256"], parent_init_sha256=None if rec is None else
                          rec["init_sha256"], equal=ok, n_params=info["n_params"],
                          parent_n_params=None if rec is None else rec["n_params"]))
    save_csv(irows, D_ / "init_check.csv")
    # data used by this run
    groups = None
    if mode == "smoke":
        groups = smoke_groups(parent, cfg["smoke"])
        vi = pr.sel.idx("val")[groups["val"]]
        ti = pr.sel.idx("train")[groups["train"]]
        save_json(dict(groups={sp: groups[sp].tolist() for sp in groups},
                       parent_center_ids=dict(train=ti.tolist(), val=vi.tolist()),
                       rule="seeded subset (numpy default_rng(seed).choice without replacement, sorted) of the parent "
                            "train / val XY groups; F and B rows of a group stay together; parent normalization, "
                            "masks and context sets unchanged (smoke statistics are NOT the pilot data contract)",
                       seed=int(cfg["smoke"]["seed"])), D_ / "smoke_subset.json")
    D = ExtData(parent, groups)
    plan = run_plan(D, cfg)
    save_json(dict(plan.meta(), epoch_sha256=plan.epoch_sha256, parent_prefix_epochs=pe,
                   parent_prefix_digest=prefix.sha256 if not D.subset else None,
                   note=("pilot plan: epochs 1-%d are the parent plan (same generator, not re-seeded)" % pe
                         if not D.subset else "smoke plan over the subset rows (not the parent plan)")),
              D_ / "training_plan.json")
    if not D.subset:
        prefix_run_ok = truncated_plan(plan, pe).sha256 == parent.state["plan_sha256"]
    else:
        prefix_run_ok = None
    no_test = True if parent.reader_stats is None else bool(parent.reader_stats["refused_requests"] == 0
                                                          and parent.reader_stats["only_train_val"])
    contract = dict(parent_run=parent.dir.name, parent_commit_recorded=cfg["parent"].get("commit"),
                    parent_provenance=json.loads((parent.dir / "provenance.json").read_text()).get("commit"),
                    parent_status=parent.state.get("status"), parent_data_sha256=parent.state["data_sha256"],
                    expected_data_sha256=data_expected, parent_plan_sha256=parent.state["plan_sha256"],
                    expected_plan_sha256=plan_expected, recomputed_prefix_digest=prefix.sha256,
                    arrays_source=parent.source, arrays_dir=str(parent.raw), reader_stats=parent.reader_stats,
                    stage0_contract_checks=ct.checks, config_differences=cfg_diff, parent_strides=p_strides,
                    normalization=dict(mean=pr.norm.mean, std=pr.norm.std, recomputed_mean=re_norm.mean,
                                       recomputed_std=re_norm.std, equal=norm_eq),
                    counts=dict(train_groups=pr.n_groups["train"], val_groups=pr.n_groups["val"],
                                train_waves=n_rows_full, val_waves=int(pr.arr["val"]["x"].shape[0])),
                    used=dict(subset=D.subset, train_groups=D.n_groups["train"], val_groups=D.n_groups["val"],
                              data_digest=D.digest),
                    note="the data digest is the parent definition (P1.Prepared: selection, arrays, union indices, "
                         "normalization); random contexts stay in the verified contract but are not model inputs")
    save_json(contract, D_ / "parent_contract.json")
    checks = dict(parent_contract_ok=bool(ct.checks["stage0_contract_ok"]),
                  parent_data_sha_expected=bool(parent.state["data_sha256"] == data_expected),
                  parent_complete=bool(parent.state.get("status") == "complete"),
                  config_matches_parent=not cfg_diff, arm_strides_in_parent=bool(strides_ok),
                  normalization_recomputed_equal=norm_eq, plan_prefix_digest_ok=prefix_ok,
                  plan_prefix_history_ok=bool(hist_ok), init_matches_parent=bool(init_ok),
                  no_test_waveform_read=no_test)
    if prefix_run_ok is not None:
        checks["run_plan_prefix_ok"] = bool(prefix_run_ok)
    probe = None
    if mode == "smoke" and int(cfg["smoke"].get("prefix_probe_epochs") or 0) > 0:
        probe = prefix_probe(cfg, parent, full_plan, ref_state, raw_dir, logger)
        save_csv(probe, run_dir / "eval" / "prefix_probe.csv")
        checks["prefix_probe_plan_match"] = bool(probe and all(r["batch_order_match"] for r in probe))
    log(f"prepare: parent={parent.dir.name} arrays={parent.source} data={parent.state['data_sha256'][:12]} "
        f"prefix={prefix.sha256[:12]} (ok={prefix_ok}) history_ok={hist_ok} init_ok={init_ok} cfg_diff={list(cfg_diff)} "
        f"used={D.n_groups} plan={plan.sha256[:12]} updates={plan.n_updates}")
    bad = [k for k, v in checks.items() if v is not True]
    return dict(checks=checks, data_sha256=D.digest, plan_sha256=plan.sha256, probe=probe,
                blocker=(f"prepare checks failed: {bad}" if bad else None))


def prefix_probe(cfg, parent: Parent, full_plan, ref_state, raw_dir: Path, logger) -> list:
    """Smoke only: epoch(s) 1..E of every arm on the FULL parent data with the FULL plan, compared with the
    parent history (batch hash; train loss / val logging values exactly as written)."""
    E = int(cfg["smoke"]["prefix_probe_epochs"])
    D = ExtData(parent, None)
    dev, _ = P1.device_of(cfg)
    tp = truncated_plan(full_plan, E)
    out = []
    for a in cfg["arms"]:
        model, info = build_arm_model(a["context"], int(cfg["model"]["hidden"]), cfg["model"], parent.ct.n,
                                      int(cfg["seed"]), ref_state, bool(cfg["train"].get("deterministic", True)))
        model.to(dev)
        kind = ctx_kind(dict(a, stride=a.get("stride")))
        tin = ArmInputs(D.norm_x("train"), D.norm_ctx("train", kind), D.u_idx, dev)
        vin = ArmInputs(D.norm_x("val"), D.norm_ctx("val", kind), D.u_idx, dev)
        res = train_arm_resumable(model, a["id"], tin, vin, tp, parent.fwd, cfg["train"], cfg["model"]["cond"],
                                  [int(k) for k in parent.ct.budgets], D.masks, raw_dir / "probe" / a["id"], [],
                                  lambda m, e: None, logger, dict(arm=a["id"], probe=True), save_last=False)
        ph = {int(r["epoch"]): r for r in P1._csv(parent.dir / "training" / "arms" / f"{a['id']}_history.csv")}
        for r in res["history"]:
            p = ph.get(int(r["epoch"]), {})
            vk = [k for k in r if k.startswith("val_K")]
            out.append(dict(arm=a["id"], epoch=r["epoch"], device=str(dev),
                            batch_order_match=p.get("batch_order_sha256") == r["batch_order_sha256"],
                            train_loss=r["train_loss_norm"], parent_train_loss=P1._num(p.get("train_loss_norm")),
                            train_loss_exact=repr(r["train_loss_norm"]) == p.get("train_loss_norm"),
                            val_logging_exact=all(repr(r[k]) == p.get(k) for k in vk),
                            val_logging_max_abs_diff=max(abs(r[k] - float(p[k])) for k in vk) if all(k in p for k in vk)
                            else None))
        del model, tin, vin
    return out


# ---------------------------------------------------------------------------
# stage: train
# ---------------------------------------------------------------------------
def resolved_arms(cfg, n):
    arms, _ = resolve_arms(cfg["arms"], cfg["model"], n, {"tolerance": 0.02, "search_max_width": 4096},
                           sorted({int(a["stride"]) for a in cfg["arms"] if a.get("source") == "local"}) or [1])
    return arms


def train_one(arm, parent: Parent, D: ExtData, cfg, mode, plan, run_dir: Path, raw_dir: Path, ref_state, ref_hash,
              dev, dinfo, logger, stop_after) -> dict:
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
    model, info = build_arm_model(arm["context"], arm["hidden"], cfg["model"], ct.n, int(cfg["seed"]), ref_state,
                                  bool(tr.get("deterministic", True)))
    model.to(dev)
    identity = dict(arm=aid, run_id=run_dir.name, config_sha256=P1.cfg_sha(cfg), data_sha256=D.digest,
                    plan_sha256=plan.sha256, init_sha256=info["init_sha256"])
    kind = ctx_kind(arm)
    tin = ArmInputs(D.norm_x("train"), D.norm_ctx("train", kind), D.u_idx, dev)
    vin = ArmInputs(D.norm_x("val"), D.norm_ctx("val", kind), D.u_idx, dev)
    eval_budgets = [int(k) for k in ct.budgets]
    prec = parent.arm_record(aid)
    parent_ms = {} if (D.subset or prec is None) else {int(k): v for k, v in prec["checkpoints"].items()}
    parent_metrics = [] if D.subset else P1._csv(parent.dir / "eval" / "arms" / f"{aid}_metrics.csv")
    tol = float(cfg["prefix_check"]["metric_rel_tol"])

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
            save_json(dict(sparse_only=sparse_only_check(m, vin, D.arr["val"]["x"], D.masks[k0], k0, fwd, cond),
                           runtime=timed_inference(m, vin, D.masks[k0], k0, fwd, cond, int(tr["eval_batch"]))),
                      E / "primary_extras.json")
        if epoch in parent_ms:
            sd = m.state_dict()
            w = state_sha256(sd)
            pk = parent_ms[epoch]
            rec = dict(arm=aid, epoch=epoch, weights_sha256=w, parent_weights_sha256=pk.get("weights_sha256"),
                       weights_exact=w == pk.get("weights_sha256"), weights_max_abs_diff=None)
            if not rec["weights_exact"] and Path(pk["path"]).exists():
                pst = torch.load(pk["path"], map_location="cpu", weights_only=False)["model_state"]
                rec["weights_max_abs_diff"] = state_max_abs_diff({k: v.cpu() for k, v in sd.items()}, pst)["max_abs_diff"]
            elif rec["weights_exact"]:
                rec["weights_max_abs_diff"] = 0.0
            pm = [r for r in parent_metrics if int(float(r["epoch"])) == epoch and r["status"] == "ok"]
            cm = compare_metric_rows(rows, pm)
            rec.update({f"metrics_{k}": v for k, v in cm.items()}, metric_rel_tol=tol,
                       metrics_within_tolerance=bool(cm["n_values"] > 0 and not cm["missing_rows"]
                                                     and cm["max_rel_diff"] <= tol))
            save_json(rec, E / f"prefix_e{epoch:03d}.json")
        save_csv(rows, E / f"metrics_e{epoch:03d}.csv")            # written last = milestone completion marker

    ckpt_dir = A / "checkpoints"
    resume = None
    if (ckpt_dir / "last.pt").exists():
        resume = load_checkpoint(ckpt_dir / "last.pt", identity, dev)
        logger.info(f"{aid}: resuming after epoch {resume['epoch']} (updates {resume['updates']})")
        for e in milestones:                     # a milestone checkpoint whose evaluation did not finish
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
    save_csv(res["history"], run_dir / "training" / "arms" / f"{aid}_history.csv")
    extras = json.loads((E / "primary_extras.json").read_text()) if (E / "primary_extras.json").exists() else {}
    mrows = [r for e in milestones if (E / f"metrics_e{e:03d}.csv").exists() for r in P1._csv(E / f"metrics_e{e:03d}.csv")]
    ck_ok = all(e in res["checkpoints"] and Path(res["checkpoints"][e]["path"]).exists()
                and res["checkpoints"][e]["optimizer"]["complete"] for e in milestones)
    summary = dict(
        arm=aid, context=arm["context"], source=arm["source"], stride=arm.get("stride"), ctx_kind=kind,
        hidden=int(arm["hidden"]), input_dim=info["input_dim"], n_params=info["n_params"],
        n_params_expected=arm["n_params_expected"], parent_n_params=None if prec is None else prec["n_params"],
        init_sha256=info["init_sha256"], parent_init_sha256=None if prec is None else prec["init_sha256"],
        base_init_sha256=info["base_init_sha256"], base_init_equals_reference=info["base_init_sha256"] == ref_hash,
        ctx_proj_zero_init=info["ctx_proj_zero"], epochs=len(res["history"]), updates=res["updates"],
        plan_updates=plan.n_updates, plan_consumed_ok=res["plan_consumed_ok"],
        consumed_plan_sha256=res["consumed_plan_sha256"], resumed_from_epoch=res["resumed_from"],
        milestones_done=sorted(int(e) for e in res["checkpoints"]), milestones_expected=milestones,
        milestone_evals_done=sorted(e for e in milestones if (E / f"metrics_e{e:03d}.csv").exists()),
        checkpoints={int(k): v for k, v in res["checkpoints"].items()}, checkpoints_complete=bool(ck_ok),
        last_checkpoint=str(ckpt_dir / "last.pt"), device=str(dev), device_info=dinfo,
        parent_device=None if prec is None else (prec.get("device_info") or {}).get("name", prec.get("device")),
        train_seconds=res["train_seconds"], peak_gpu_memory_bytes=res["peak_gpu_memory_bytes"],
        peak_rss_mb=res["peak_rss_mb"], loss_after_dc=res["loss_after_dc"], sparse_only=extras.get("sparse_only"),
        runtime=extras.get("runtime"),
        observed_exact=bool(mrows and all(r["observed_exact"] == "True" for r in mrows)),
        metrics_finite=bool(mrows and all(r["finite"] == "True" and np.isfinite(float(r["missing_rmse"]))
                                          for r in mrows)))
    save_json(summary, run_dir / "models" / "arms" / f"{aid}.json")
    return dict(complete=True, summary=summary)


def stage_train(cfg, mode, run_dir, raw_dir, state, arms_req, stop_after, log, logger) -> dict:
    parent, D = load_data(cfg, mode, run_dir, raw_dir, log)
    if D.digest != state["data_sha256"]:
        raise RuntimeError("extension data digest differs from the prepared record (refusing to mix)")
    plan = run_plan(D, cfg)
    if plan.sha256 != state["plan_sha256"]:
        raise RuntimeError("training plan differs from the prepared record (refusing to mix)")
    dev, dinfo = P1.device_of(cfg)
    log(f"train: device {dinfo}")
    ref_state = reference_init(cfg["model"], parent.ct.n, int(cfg["seed"]), bool(cfg["train"].get("deterministic", True)))
    ref_hash = state_sha256({f"base.{k}": v for k, v in ref_state.items()}, "base.")
    arms = resolved_arms(cfg, parent.ct.n)
    stopped, trained = False, []
    for a in arms:
        aid = a["id"]
        if arms_req is not None and aid not in arms_req:
            continue
        if aid in state["arms_done"]:
            log(f"train: {aid} already complete, skipped")
            continue
        log(f"train: {aid} (context={a['context']} stride={a.get('stride')} hidden={a['hidden']})")
        try:
            out = train_one(a, parent, D, cfg, mode, plan, run_dir, raw_dir, ref_state, ref_hash, dev, dinfo, logger,
                            stop_after)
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
def stage_report(cfg, mode, run_dir: Path, raw_dir: Path, state, tag, log) -> dict:
    parent, D = load_data(cfg, mode, run_dir, raw_dir, log)
    ct = parent.ct
    arms = resolved_arms(cfg, ct.n)
    ids = [a["id"] for a in arms]
    tr = cfg["train"]
    milestones = sorted(int(e) for e in tr["save_epochs"])
    primary_epoch = int(tr["primary_epoch"])
    budgets, primary = [int(k) for k in ct.budgets], [int(k) for k in ct.primary]
    R, E = run_dir, run_dir / "eval"
    status = {a: ("complete" if a in state["arms_done"] else ("failed" if a in state["arms_failed"] else "not_run"))
              for a in ids}
    metrics, summaries, hist, prefix = [], {}, [], []
    for aid in ids:
        if status[aid] != "complete":
            continue
        summaries[aid] = json.loads((R / "models" / "arms" / f"{aid}.json").read_text())
        for e in milestones:
            metrics += [{k: P1._num(v) if k not in ("arm", "split", "stratum", "status") else v for k, v in r.items()}
                        for r in P1._csv(E / "arms" / aid / f"metrics_e{e:03d}.csv")]
            pf = E / "arms" / aid / f"prefix_e{e:03d}.json"
            if pf.exists():
                prefix.append(json.loads(pf.read_text()))
        hist += P1._csv(R / "training" / "arms" / f"{aid}_history.csv")
    base_rows = []
    sq_base = {}
    for sp in ("val", "train"):
        rows, sq = P1.baseline_eval(D, ct, sp)
        base_rows += rows
        sq_base.update(sq)
    metrics += base_rows
    for m in metrics:
        if m.get("epoch") not in ("", None):
            m["epoch"] = int(m["epoch"])
        m["observed_exact"] = m.get("observed_exact") in (True, "True")
    save_csv(metrics, E / "metrics.csv")
    # LIN / PCHIP reproduce the parent's baseline values (pilot: same centers / masks)
    base_match = None
    if not D.subset:
        pm = [r for r in P1._csv(parent.dir / "eval" / "metrics.csv") if r["status"] == "baseline"]
        cmp = {nm: compare_metric_rows([r for r in base_rows if r["arm"] == nm], [r for r in pm if r["arm"] == nm])
               for nm in ("LIN", "PCHIP")}
        base_match = all(c["exact"] for c in cmp.values())
        save_json(cmp, E / "baselines_vs_parent.json")
    ok_rows = [m for m in metrics if m.get("status") in ("ok", "baseline")]
    ranking = []
    for e in milestones:                          # baselines (no training) are repeated per milestone, epoch = NA
        ranking += [dict(r, milestone=e) for r in primary_table(ok_rows, arms, status, primary, budgets, e)]
    save_csv(ranking, E / "milestone_ranking.csv")
    comps = [(a, r, f"{a} vs {r}") for a, r in cfg["comparisons"] if a in ids and r in ids]
    blk = split_block_id(D.val_row, D.val_col, int(cfg["bootstrap"]["block_size"]), int(ct.info["nx"]))
    paired = []
    for e in milestones:
        per_wave = dict(sq_base)
        for aid in summaries:
            z = np.load(raw_dir / "arms" / aid / f"per_wave_val_e{e:03d}.npz")
            for k in budgets:
                per_wave[(aid, k)] = z[f"K{k}"]
        for p in paired_rows(per_wave, comps, D.n_groups["val"], len(ct.segments), blk, budgets, primary, ct.n, D.masks,
                             int(cfg["bootstrap"]["seed"]), int(cfg["bootstrap"]["draws"])):
            paired.append(dict(epoch=e, **p))
    save_csv(paired, E / "paired_summary.csv")
    progress = []
    for aid in summaries:
        prev = None
        for e in milestones:
            v, t = primary_of(metrics, aid, "val", e, primary), primary_of(metrics, aid, "train", e, primary)
            row = dict(arm=aid, epoch=e, val_primary_mV=None if v is None else v * 1e3,
                       train_primary_mV=None if t is None else t * 1e3,
                       gap_val_minus_train_mV=None if v is None or t is None else (v - t) * 1e3,
                       val_change_from_prev_milestone_mV=None if prev is None or v is None else (v - prev) * 1e3)
            for kk in budgets:
                rv = [m for m in metrics if m["arm"] == aid and m["split"] == "val" and m["stratum"] == "all"
                      and int(m["K"]) == kk and m["epoch"] == e]
                row[f"val_K{kk}_mV"] = rv[0]["missing_rmse"] * 1e3 if rv else None
            progress.append(row)
            prev = v
    save_csv(progress, E / "arm_progress.csv")
    curves = []
    for aid in summaries:
        h = [r for r in hist if r["arm"] == aid]
        curves += [dict(arm=aid, **c) for c in curve_summary(h, tuple(int(w) for w in cfg["curves"]["windows"]))]
    save_csv(curves, E / "curve_summary.csv")
    runtime, ckrows, msum = [], [], []
    for aid, s in summaries.items():
        rt = s.get("runtime") or {}
        runtime.append(dict(arm=aid, n_params=s["n_params"], updates=s["updates"], epochs=s["epochs"],
                            train_seconds=s["train_seconds"], seconds_per_epoch=s["train_seconds"] / max(1, s["epochs"]),
                            infer_K=rt.get("K"), infer_rows=rt.get("rows"), infer_seconds=rt.get("seconds"),
                            infer_waves_per_second=rt.get("waves_per_second"), nfe=1, device=s["device"],
                            device_name=(s.get("device_info") or {}).get("name"), parent_device_name=s["parent_device"],
                            same_device_as_parent=((s.get("device_info") or {}).get("name") == s["parent_device"]),
                            peak_gpu_memory_bytes=s["peak_gpu_memory_bytes"], peak_rss_mb=s["peak_rss_mb"],
                            resumed_from_epoch=s["resumed_from_epoch"], protocol=rt.get("protocol")))
        for e, c in sorted(s["checkpoints"].items(), key=lambda kv: int(kv[0])):
            ckrows.append(dict(arm=aid, epoch=int(e), path=c["path"], sha256=c["sha256"], weights_sha256=c["weights_sha256"],
                               optimizer_sha256=c["optimizer_sha256"], updates=c["updates"],
                               optimizer_complete=c["optimizer"]["complete"], adam_step=c["optimizer"]["step_max"]))
    for a in arms:
        s = summaries.get(a["id"])
        msum.append(dict(arm=a["id"], status=status[a["id"]], context=a["context"], stride=a.get("stride"),
                         hidden=a["hidden"], input_dim=None if s is None else s["input_dim"],
                         n_params=a["n_params_expected"] if s is None else s["n_params"],
                         parent_n_params=None if s is None else s["parent_n_params"],
                         init_equals_parent=None if s is None else s["init_sha256"] == s["parent_init_sha256"],
                         epochs=None if s is None else s["epochs"], updates=None if s is None else s["updates"],
                         primary_checkpoint_sha256=None if s is None else s["checkpoints"].get(str(primary_epoch), {}).get("sha256"),
                         device=None if s is None else s["device"], train_seconds=None if s is None else s["train_seconds"]))
    save_csv(runtime, E / "runtime.csv")
    save_csv(ckrows, R / "training" / "checkpoints.csv")
    save_csv(msum, R / "models" / "model_summary.csv")
    save_csv(hist, R / "training" / "history.csv")
    save_csv(prefix, E / "prefix_reproduction.csv")
    F = R / "figures"
    PL.learning_curves(hist, ids, milestones, F / "01_learning_curves.png", tag)
    PL.milestone_primary(ranking, ids, F / "02_milestone_primary_rmse.png", tag)
    k_eps = sorted({e for e in (100, primary_epoch) if e in milestones}) or [primary_epoch]
    PL.rmse_by_k(ranking, ids, budgets, k_eps, F / "03_rmse_by_K.png", tag)
    PL.paired_over_epochs(paired, F / "04_paired_differences.png", tag)
    PL.train_val_gap(progress, ids, F / "05_train_val_gap.png", tag)
    return dict(status=status, ranking=ranking, paired=paired, progress=progress, curves=curves, prefix=prefix,
                summaries=summaries, metrics=metrics, baselines_match_parent=base_match, runtime=runtime,
                n_val_blocks=int(np.unique(blk).size), ids=ids, milestones=milestones)


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------
_f = P1._f


def write_summary(path: Path, mode, run_id, cfg, res, checks, contract, probe):
    pe = int(cfg["train"]["primary_epoch"])
    L = [f"# Spatial Stage 1 epoch extension — run `{run_id}` ({mode})", ""]
    if mode == "smoke":
        L += ["> **SMOKE RUN**: subset, few epochs. Numbers validate the pipeline only and are NOT research results.", ""]
    L += ["Automatically generated factual tables (draft material for Research Log 09-1). No hypothesis is decided "
          "automatically; convergence is not assumed.", "", "## Data / parent", "",
          f"- Parent run `{contract['parent_run']}` (data `{contract['parent_data_sha256'][:16]}…`, 100-epoch plan "
          f"`{contract['parent_plan_sha256'][:16]}…`); arrays: {contract['arrays_source']}",
          f"- Used: {'SUBSET ' if contract['used']['subset'] else ''}train {contract['used']['train_groups']} / val "
          f"{contract['used']['val_groups']} XY groups (F + B)",
          f"- Arms {res['ids']}; milestones {res['milestones']}; primary epoch {pe} (fixed), K {cfg['eval']['primary']}",
          f"- Validation spatial blocks for the bootstrap: {res['n_val_blocks']} (single seed; exploratory CIs)", "",
          "## Primary metric per milestone (val pooled missing RMSE, mean of K16/K32, mV)", "",
          "| arm | " + " | ".join(f"e{e}" for e in res["milestones"]) + " |",
          "|---|" + "---|" * len(res["milestones"])]
    for a in res["ids"] + ["LIN", "PCHIP"]:
        vals = []
        for e in res["milestones"]:
            r = next((x for x in res["ranking"] if x["arm"] == a and x["milestone"] == e), None)
            vals.append(_f(None if r is None else r["primary_rmse_mV"]))
        L.append(f"| {a} | " + " | ".join(vals) + " |")
    L += ["", f"## Paired comparisons at the primary epoch {pe} (arm − reference; 95% spatial-block bootstrap)", "",
          "| arm | reference | Δ (mV) | rel. gain | 95% CI (mV) | groups improved |", "|---|---|---|---|---|---|"]
    for p in res["paired"]:
        if p["K"] == "primary" and p["epoch"] == pe:
            L.append(f"| {p['arm']} | {p['reference']} | {_f(p['delta_rmse_mV'])} | {_f(p['rel_gain'], '{:+.2%}')} | "
                     f"[{_f(p['ci95_lo_mV'])}, {_f(p['ci95_hi_mV'])}] | {_f(p['frac_groups_improved'], '{:.1%}')} |")
    L += ["", "## Train / validation (primary, mV) and change between milestones", "",
          "| arm | epoch | val | train | val − train | Δ val vs previous milestone |", "|---|---|---|---|---|---|"]
    for r in res["progress"]:
        L.append(f"| {r['arm']} | {r['epoch']} | {_f(r['val_primary_mV'])} | {_f(r['train_primary_mV'])} | "
                 f"{_f(r['gap_val_minus_train_mV'])} | {_f(r['val_change_from_prev_milestone_mV'])} |")
    if res["prefix"]:
        L += ["", "## Reproduction of the parent run at common milestones (same plan / init / data)", "",
              "| arm | epoch | weights exact | max |Δw| | metrics max rel. diff | within tol. |", "|---|---|---|---|---|---|"]
        for p in res["prefix"]:
            L.append(f"| {p['arm']} | {p['epoch']} | {p['weights_exact']} | {_f(p['weights_max_abs_diff'], '{:.3g}')} | "
                     f"{_f(p['metrics_max_rel_diff'], '{:.3g}')} | {p['metrics_within_tolerance']} |")
    if probe:
        L += ["", "## Smoke: full-data epoch-1 probe vs parent history", "",
              "| arm | batch order | train loss exact | val logging exact | max |Δ val log| |", "|---|---|---|---|---|"]
        for p in probe:
            L.append(f"| {p['arm']} | {p['batch_order_match']} | {p['train_loss_exact']} | {p['val_logging_exact']} | "
                     f"{_f(p['val_logging_max_abs_diff'], '{:.3g}')} |")
    L += ["", "## Checks", ""] + [f"- {k}: {v}" for k, v in checks.items() if not isinstance(v, (dict, list))]
    L += ["", "## Reading guide / limits", "",
          "- Weighted mean / uniform / random concat / capacity-matched P were NOT retrained: their 100-epoch numbers "
          "are historical references, not equal-training comparisons; no claim against those controls at 300 epochs.",
          "- 10 validation spatial blocks, single seed: CIs are exploratory and do not represent seed variability.",
          "- Concat arms have more parameters than SP-B0 (1,055,044 vs 428,356).",
          "- Single file, in-file spatial split; full-rate references include measurement noise."]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# gate / compare
# ---------------------------------------------------------------------------
def verify_gate(gate: Path, cfg_path: str) -> int:
    st = json.loads((gate / "run_state.json").read_text())
    ck = json.loads((gate / "checks.json").read_text()) if (gate / "checks.json").exists() else {}
    rep = dict(gate=str(gate), mode=st.get("mode"), status=st.get("status"), all_invariants_pass=ck.get("all_invariants_pass"),
               code_matches=st.get("code_sha256") == code_sha256(),
               base_config_matches=st.get("base_config_sha256") == P1.cfg_sha(load_config(cfg_path)))
    rep["valid"] = bool(rep["mode"] == "smoke" and rep["status"] == "complete" and rep["all_invariants_pass"] is True
                        and rep["code_matches"] and rep["base_config_matches"])
    print(json.dumps(rep, indent=1))
    return 0 if rep["valid"] else 4


def compare_runs(a: Path, b: Path) -> int:
    """Interrupted-and-resumed vs uninterrupted: milestone weights / optimizer hashes, milestone metrics and the
    history (wall-clock fields excluded) must be identical."""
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
        w = all(ja["checkpoints"].get(e, {}).get("weights_sha256") == jb["checkpoints"].get(e, {}).get("weights_sha256")
                for e in eps)
        o = all(ja["checkpoints"].get(e, {}).get("optimizer_sha256") == jb["checkpoints"].get(e, {}).get("optimizer_sha256")
                for e in eps)
        ha, hb = (history_core(P1._csv(d / "training" / "arms" / f"{aid}_history.csv")) for d in (a, b))
        ma = P1._csv(a / "eval" / "metrics.csv") if (a / "eval" / "metrics.csv").exists() else []
        mb = P1._csv(b / "eval" / "metrics.csv") if (b / "eval" / "metrics.csv").exists() else []
        mm = [r for r in ma if r["arm"] == aid] == [r for r in mb if r["arm"] == aid]
        rec = dict(arm=aid, milestones=eps, weights_equal=w, optimizer_equal=o, history_equal=ha == hb,
                   metrics_equal=mm, resumed_from=(ja.get("resumed_from_epoch"), jb.get("resumed_from_epoch")))
        same &= w and o and ha == hb and mm
        out.append(rec)
    print(json.dumps(dict(run_a=str(a), run_b=str(b), identical=same, arms=out), indent=1))
    return 0 if same else 4


# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    args = parse_args(argv)
    if args.verify_gate:
        return verify_gate(Path(args.verify_gate), args.config)
    if args.compare_runs:
        return compare_runs(Path(args.compare_runs[0]), Path(args.compare_runs[1]))
    t_start = time.perf_counter()
    cfg, applied, base_sha = P1.resolve_config(args)
    mode = args.mode
    try:
        validate_arms([dict(a, stride=a.get("stride"), hidden=a.get("hidden", cfg["model"]["hidden"]))
                       for a in cfg["arms"]], sorted({int(a["stride"]) for a in cfg["arms"] if a.get("source") == "local"}))
        if any(isinstance(a.get("hidden"), str) or a["context"] in ("uniform", "wmean") for a in cfg["arms"]):
            raise ValueError("the extension trains center-only / concat arms at the parent hidden width only")
        if arms_unknown := sorted(set(a.strip() for a in (args.arms or "").split(",") if a.strip())
                                  - {a["id"] for a in cfg["arms"]}):
            raise ValueError(f"--arms: unknown arm ids {arms_unknown}")
        if int(cfg["train"]["primary_epoch"]) not in [int(e) for e in cfg["train"]["save_epochs"]]:
            raise ValueError("train.primary_epoch must be one of train.save_epochs")
    except ValueError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    csha, code = P1.cfg_sha(cfg), code_sha256()
    if args.resume:
        run_dir = Path(args.resume)
        run_dir = run_dir if run_dir.is_absolute() else (Path.cwd() / run_dir)
        state = json.loads((run_dir / "run_state.json").read_text())
        raw_dir = Path(state["raw_dir"])
        why = [w for w, bad in (("config", state["config_sha256"] != csha), ("code", state["code_sha256"] != code),
                                ("mode", state["mode"] != mode)) if bad]
        if why:
            print(f"resume refused: {', '.join(why)} differ from run {run_dir.name} (start a new run instead)")
            return 4
        run_id = state["run_id"]
    else:
        run_id = args.run_id or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"_stage1ext_{mode}"
        run_dir = _abs(cfg["run"]["output"]) / run_id
        raw_dir = _abs(cfg["run"]["raw_output"]) / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        raw_dir.mkdir(parents=True, exist_ok=False)
        for sub in ("data", "models", "training", "eval", "figures"):
            (run_dir / sub).mkdir()
        state = dict(run_id=run_id, mode=mode, status="running", config_sha256=csha, base_config_sha256=base_sha,
                     code_sha256=code, raw_dir=str(raw_dir), completed=[], arms_done={}, arms_failed={},
                     arms_progress={}, data_sha256=None, plan_sha256=None)
        save_yaml(dict(config=cfg, applied_overrides=applied, mode=mode, version=__version__,
                       parent_run=str(_abs(cfg["parent"]["run_dir"]))), run_dir / "resolved_config.yaml")
        save_json(dict(provenance(REPO), parent_run=str(_abs(cfg["parent"]["run_dir"])),
                       parent_commit_recorded=cfg["parent"].get("commit")), run_dir / "provenance.json")
        save_json(state, run_dir / "run_state.json")
        (run_dir / "completed.tsv").write_text("stage\tcompleted_utc\tseconds\n")
        (run_dir / "commands.sh").write_text("#!/usr/bin/env bash\n# commands of this run (repository root)\n")
    with open(run_dir / "commands.sh", "a") as fp:
        fp.write(" ".join(["python"] + [json.dumps(a) if " " in a else a for a in sys.argv]) + "\n")
    set_progress("log", 30)
    logger = get_logger(run_dir, "spatial1ext")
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
            out = stage_prepare(cfg, mode, run_dir, raw_dir, log, logger)
            save_json(out["checks"], run_dir / "data" / "prepare_checks.json")
            if out.get("blocker"):
                state["status"] = "failed"
                save_json(state, run_dir / "run_state.json")
                save_json(dict(out["checks"], all_invariants_pass=False, blocker=out["blocker"]), run_dir / "checks.json")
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
        state["status"] = "failed" if failed else "partial"
        save_json(state, run_dir / "run_state.json")
        save_json(dict(run_id=run_id, mode=mode, status=state["status"], completed=state["completed"],
                       arms_done=sorted(state["arms_done"]), arms_progress=state["arms_progress"],
                       arms_failed=state["arms_failed"], seconds_this_invocation=time.perf_counter() - t_start,
                       note="partial: report not generated in this invocation"), run_dir / "run_summary.json")
        log(f"{state['status']} run; continue with --resume {run_dir}")
        return 1 if failed else 0
    # ---- checks ----
    checks = dict(json.loads((run_dir / "data" / "prepare_checks.json").read_text()))
    sm = res["summaries"]
    checks.update(
        all_arms_complete=complete and not failed,
        all_milestones_complete=all(s["milestones_done"] == s["milestones_expected"]
                                    and s["milestone_evals_done"] == s["milestones_expected"] for s in sm.values()),
        same_plan_all_arms=all(s["plan_consumed_ok"] and s["consumed_plan_sha256"] == state["plan_sha256"]
                               and s["updates"] == s["plan_updates"] for s in sm.values()),
        init_matches_parent_trained=all(s["init_sha256"] == s["parent_init_sha256"] for s in sm.values()),
        same_hidden_init_equal=all(s["base_init_equals_reference"] for s in sm.values()),
        context_columns_zero_init=all(s["ctx_proj_zero_init"] for s in sm.values()),
        param_counts_match=all(s["n_params"] == s["n_params_expected"] == s["parent_n_params"] for s in sm.values()),
        checkpoints_complete=all(s["checkpoints_complete"] and Path(s["last_checkpoint"]).exists() for s in sm.values()),
        sparse_only=all((s["sparse_only"] or {}).get("prediction_unchanged") is True for s in sm.values()),
        hard_dc_exact=all(s["observed_exact"] for s in sm.values()) and all(
            m["observed_exact"] for m in res["metrics"] if m.get("status") == "baseline"),
        metrics_finite=all(s["metrics_finite"] for s in sm.values()),
        no_test_evaluation=True)
    if res["baselines_match_parent"] is not None:
        checks["baselines_match_parent"] = bool(res["baselines_match_parent"])
    contract = json.loads((run_dir / "data" / "parent_contract.json").read_text())
    probe = P1._csv(run_dir / "eval" / "prefix_probe.csv") if (run_dir / "eval" / "prefix_probe.csv").exists() else None
    checks["reproduction"] = dict(
        note="informational (not part of all_invariants_pass): numeric reproduction of the parent run; plan / data / "
             "config / init identity are hard checks above",
        prefix_weights_exact=[f"{p['arm']}@{p['epoch']}" for p in res["prefix"] if p["weights_exact"]],
        prefix_weights_differ=[f"{p['arm']}@{p['epoch']}" for p in res["prefix"] if not p["weights_exact"]],
        prefix_metrics_within_tolerance=all(p["metrics_within_tolerance"] for p in res["prefix"]) if res["prefix"] else None,
        prefix_metrics_max_rel_diff=max((p["metrics_max_rel_diff"] for p in res["prefix"]), default=None),
        probe_exact=(all(r["train_loss_exact"] == "True" and r["val_logging_exact"] == "True" for r in probe)
                     if probe else None))
    expected = ["resolved_config.yaml", "provenance.json", "commands.sh", "completed.tsv", "run_state.json",
                "data/parent_contract.json", "data/plan_prefix_check.csv", "data/init_check.csv",
                "data/training_plan.json", "data/prepare_checks.json", "models/model_summary.csv",
                "training/history.csv", "training/checkpoints.csv", "eval/metrics.csv", "eval/milestone_ranking.csv",
                "eval/paired_summary.csv", "eval/arm_progress.csv", "eval/curve_summary.csv", "eval/runtime.csv",
                "eval/prefix_reproduction.csv"] + [f"figures/{f}" for f in (
                    "01_learning_curves.png", "02_milestone_primary_rmse.png", "03_rmse_by_K.png",
                    "04_paired_differences.png", "05_train_val_gap.png")]
    expected += ["data/smoke_subset.json", "eval/prefix_probe.csv"] if mode == "smoke" else ["eval/baselines_vs_parent.json"]
    write_summary(run_dir / "summary.md", mode, run_id, cfg, res, checks, contract,
                  [dict(r, val_logging_max_abs_diff=P1._num(r["val_logging_max_abs_diff"])) for r in probe] if probe else None)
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
                   all_invariants_pass=checks["all_invariants_pass"], reproduction=checks["reproduction"],
                   stage_seconds_this_invocation=timings, total_seconds_this_invocation=time.perf_counter() - t_start,
                   peak_rss_mb=rss_mb(), no_test_evaluation=True, raw_dir=str(raw_dir)), run_dir / "run_summary.json")
    log(f"status={state['status']} all_invariants_pass={checks['all_invariants_pass']} -> {run_dir}"
        + (f" FAILED: {bad}" if bad else "") + f" | reproduction: {checks['reproduction']}")
    return 0 if checks["all_invariants_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
