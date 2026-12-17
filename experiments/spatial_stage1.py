"""Spatial Stage 1: naive spatial reconstruction (instruction.md; Research Log 09 target).

Stages (resumable; a stage / arm is recorded only after it finished):
  prepare  verify the Stage 0 contract (label map, geometry, masks), max-stride common eligible
           centers (block-stratified, QC), stride 1/4/16 + random contexts, train-only Stage 1
           normalization, masks, shared training plan, capacity matching       -> data/, models/
  train    every arm (or --arms subset) sequentially: fresh init, shared plan, milestone checkpoints,
           evaluation at every milestone (train diagnostic + val, V units, hard DC)
                                                                                 -> training/, eval/arms/
  report   LIN / PCHIP baselines, metrics / primary table / paired spatial-block bootstrap, runtime,
           figures 01-08, summary.md, checks.json                               -> eval/, figures/
Usage:
  python experiments/spatial_stage1.py --mode smoke|pilot [--stage all|prepare|train|report]
         [--arms ID,ID] [--resume RUN_DIR] [--run-id ID] [--set key=value ...]
  python experiments/spatial_stage1.py --verify-gate SMOKE_RUN_DIR   (successful smoke of the same code/config?)
Outputs: results/spatial/stage1/<run_id>/ ; arrays / checkpoints: runs/spatial/stage1/<run_id>/ (git-ignored).
No test waveform is read; no test metric is computed. Exit: 0 ok (complete, or partial by request),
1 failed invariant / failed arm, 2 config error (no run created), 3 prepare blocker, 4 resume refused / gate invalid.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from src.progressive.data import AffineNorm  # noqa: E402
from src.progressive.train import resolve_device  # noqa: E402
from src.progressive.utils import (apply_overrides, get_logger, load_config, provenance, save_csv,  # noqa: E402
                                   save_json, save_yaml, set_dotted, set_progress)
from src.spatial import __version__  # noqa: E402
from src.spatial import plots_stage1 as PL  # noqa: E402
from src.spatial.data import SPLIT_CODE, BlockReader, read_xy_nm, sha256_array  # noqa: E402
from src.spatial.p_residual import p_forward  # noqa: E402
from src.spatial.probes import center_metrics, interp_linear_sparse, interp_pchip_sparse  # noqa: E402
from src.spatial.sparse import SparseView, mask_hash  # noqa: E402
from src.spatial.stage05 import load_contract  # noqa: E402
from src.spatial.stage1 import (comparisons, ctx_kind, paired_rows, primary_table, validate_arms,  # noqa: E402
                                resolve_arms)
from src.spatial.stage1_data import (build_selection, distance_report, eligibility_summary,  # noqa: E402
                                     example_centers, footprint_report, gather_split, load_arrays, random_contexts,
                                     read_manifests, save_arrays, select_common_centers, selection_checks,
                                     split_block_id, union_index, write_manifests)
from src.spatial.stage1_model import build_arm_model, reference_init, state_sha256, weight_stats  # noqa: E402
from src.spatial.stage1_train import (ArmInputs, evaluate, make_plan, rss_mb, sparse_only_check,  # noqa: E402
                                      timed_inference, train_arm)

STAGES = ("prepare", "train", "report")
MIN_UPDATES_ALPHA = 3     # zero-init head + zero-init W_ctx: dL/dalpha = 0 for updates 1 and 2 (see STAGE1_NOTES)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(REPO / "configs" / "spatial_stage1.yaml"))
    p.add_argument("--mode", choices=("smoke", "pilot"))
    p.add_argument("--stage", choices=("all",) + STAGES, default="all")
    p.add_argument("--arms", default=None, help="comma-separated arm ids to train in this invocation")
    p.add_argument("--run-id")
    p.add_argument("--resume")
    p.add_argument("--set", action="append", default=[], dest="overrides")
    p.add_argument("--verify-gate", metavar="SMOKE_RUN_DIR")
    a = p.parse_args(argv)
    if not a.verify_gate and not a.mode:
        p.error("--mode smoke|pilot is required (no default heavy run)")
    return a


# ---------------------------------------------------------------------------
# hashes / config
# ---------------------------------------------------------------------------
def code_sha256() -> str:
    h = hashlib.sha256()
    files = sorted((REPO / "src" / "spatial").glob("*.py")) + sorted((REPO / "src" / "progressive").glob("*.py")) + [
        Path(__file__).resolve()]
    for f in files:
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def cfg_sha(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()


def resolve_config(args) -> tuple[dict, list, str]:
    cfg = load_config(args.config)
    base_sha = cfg_sha(cfg)
    applied = []
    for k, v in ((cfg.get("modes") or {}).get(args.mode) or {}).items():
        set_dotted(cfg, k, copy.deepcopy(v))
        applied.append({k: v})
    applied += apply_overrides(cfg, args.overrides)
    return cfg, applied, base_sha


def forward_cfg(cfg: dict, source: str) -> dict:
    f = dict(cfg["forward"])
    if source == "synthetic":
        f["budgets"] = list(f["synthetic_budgets"])
        f["steps"] = len(f["budgets"]) - 1
    f.pop("synthetic_budgets", None)
    return f


def training_budgets(fwd, cfg) -> list[int]:
    return [int(k) for k in fwd.schedule.budgets if int(k) < fwd.n or cfg["train"].get("include_full_budget")]


def device_of(cfg) -> tuple[torch.device, dict]:
    if cfg["train"].get("cpu_threads"):
        torch.set_num_threads(int(cfg["train"]["cpu_threads"]))
    dev, info = resolve_device(cfg["train"].get("device", "auto"))
    info.update(torch_cpu_threads=torch.get_num_threads(), torch=torch.__version__,
                deterministic_algorithms=bool(cfg["train"].get("deterministic", True)))
    if info.get("fallback_reason"):
        info["warning"] = "GPU requested via auto but unavailable -> CPU fallback (see fallback_reason)"
    return dev, info


def _csv(path: Path) -> list[dict]:
    with open(path, newline="") as fp:
        return list(csv.DictReader(fp))


def _num(v):
    if v in (None, "", "NA", "None"):
        return None
    try:
        return float(v)
    except ValueError:
        return v


# ---------------------------------------------------------------------------
# stage: prepare
# ---------------------------------------------------------------------------
def stage_prepare(ct, cfg, fwd, run_dir: Path, raw_dir: Path, log) -> dict:
    D = run_dir / "data"
    sc = cfg["selection"]
    strides = [int(s) for s in sc["strides"]]
    nx, ny = int(ct.info["nx"]), int(ct.info["ny"])
    S = len(ct.segments)
    checks: dict = {k: ct.checks[k] for k in ("stage0_contract_ok", "geometry_ok", "fb_pairing_ok", "unit_volt",
                                               "label_map_matches", "masks_match_stage0", "nhf_metadata_matches_stage0")}
    reader = BlockReader(ct.path, ct.info, ct.segments, ct.labels, (SPLIT_CODE["train"], SPLIT_CODE["val"]),
                         int(cfg["data"]["read_slab_blocks"]), cfg["data"]["out_of_range"])
    elig = eligibility_summary(ct.labels, strides, ct.block_size, ct.sel.block, ct.sel.split)
    old = (ct.sel.block, ct.sel.split) if sc.get("reuse_stage0_if_eligible", True) else (None, None)
    chosen, rep = select_common_centers(ct.labels, nx, ny, strides, sc["targets"], reader, int(sc["center_seed"]),
                                        ct.block_size, *old)
    elig["selection"] = rep
    short = {k: v for k, v in rep["shortfall"].items() if v > 0}
    if short:
        elig["blocker"] = (f"selection shortfall {short}: common max-stride pool {elig['common']} "
                           f"(blocks {elig.get('n_blocks_with_pool')}). Candidates: lower selection.targets or a "
                           f"smaller max stride in a NEW run (not silently relaxed).")
        save_json(elig, D / "eligibility_summary.json")
        reader.close()
        return dict(blocker=elig["blocker"], checks=dict(checks, selection_targets_met=False))
    rc = sc["random"]
    if int(rc["min_chebyshev"]) <= max(strides):
        raise ValueError("selection.random.min_chebyshev must exceed the max stride")
    try:
        randoms, rrep = random_contexts(chosen, ct.labels, nx, ny, reader, int(rc["seed"]), int(rc["n_slots"]),
                                        int(rc["min_chebyshev"]), int(rc["candidates_per_center"]))
    except ValueError as e:
        elig["blocker"] = f"random context shortfall: {e} (no relaxation)"
        save_json(elig, D / "eligibility_summary.json")
        reader.close()
        return dict(blocker=elig["blocker"], checks=dict(checks, random_controls_ok=False))
    sel = build_selection(chosen, randoms, nx, ny, strides, dict(selection=rep, random=rrep))
    scheck = selection_checks(sel, ct.labels, nx, ny, int(rc["min_chebyshev"]))
    old_set = set(ct.sel.block.tolist())
    elig["overlap_with_stage0_centers"] = {sp: int(sum(int(b) in old_set for b in sel.block[sel.idx(sp)]))
                                           for sp in ("train", "val")}
    elig["comparability"] = ("Stage 0 manifest reused: Stage 0/0.5 numbers are on the same centers"
                             if rep["method"] == "stage0_manifest_reused" else
                             "NEW common center set: Stage 0 / 0.5 RMSE are historical references only "
                             "(not directly comparable)")
    elig["random_report"] = rrep
    save_json(elig, D / "eligibility_summary.json")
    xy = read_xy_nm(ct.path, ct.info, ct.segments)
    write_manifests(sel, nx, ct.block_size, ct.segments, D, xy)
    pitch = min(ct.geometry["segments"][s]["pitch_min_nm"] for s in ct.segments)
    save_json(dict(geometry_ok=ct.geometry["geometry_ok"], fb_pairing_ok=ct.geometry["fb_pairing_ok"],
                   fb_offset=ct.geometry.get("fb_offset"), pitch_min_nm=pitch,
                   distances=distance_report(xy, sel, pitch), nx=nx, ny=ny, n_samples=ct.n,
                   calibration={s: ct.info["segments"][s]["calibration"] for s in ct.segments}),
              D / "geometry.json")
    save_json(footprint_report(sel, S), D / "observed_footprint.json")
    # masks: eval masks (Stage 0) must equal the forward masks; union U covers all of them
    tb = training_budgets(fwd, cfg)
    masks = {int(k): fwd.mask(int(k)) for k in sorted(set(tb) | set(ct.budgets))}
    eval_eq = all(np.array_equal(masks[k], ct.masks[k]) for k in ct.budgets)
    u_idx, k_u = union_index(masks)
    prev, nested = None, True
    for k in sorted(masks):
        nested &= prev is None or bool(np.all(masks[k] >= prev))
        prev = masks[k]
    save_csv([dict(K=k, n_observed=int(m.sum()), mask_sha256=mask_hash(np.flatnonzero(m)), training=k in tb,
                   evaluation=k in ct.budgets, equals_stage0=(np.array_equal(m, ct.masks[k]) if k in ct.masks else None),
                   endpoints=bool(m[0] and m[-1]), indices=" ".join(map(str, np.flatnonzero(m).tolist())))
              for k, m in masks.items()], D / "masks.csv")
    # arrays (train / val) -> raw dir; normalization from train centers only
    t0 = time.perf_counter()
    arr = {sp: gather_split(reader, sel, ct.segments, sp, u_idx) for sp in ("train", "val")}
    t_read = time.perf_counter() - t0
    digests = {sp: save_arrays(arr[sp], raw_dir / "data" / f"{sp}.npz") for sp in ("train", "val")}
    norm = AffineNorm.fit(arr["train"]["x"])
    n_train = int(arr["train"]["x"].shape[0])
    norm_ok = norm.n_values == n_train * ct.n and n_train == S * len(sel.idx("train"))
    save_json(dict(norm.to_dict(), role="Stage 1 train-only scalar normalization (common train centers, F + B, "
                                        "full-rate supervision); used for every arm and every position",
                   n_waves=n_train, source_arrays_sha256=digests["train"],
                   not_reused="Stage 0 / 0.5 normalization is NOT reused (different center set)"),
              D / "normalization.json")
    read_blocks = np.flatnonzero(reader.lut >= 0)
    no_test = bool(reader.stats["refused_requests"] == 0
                   and np.all(np.isin(ct.labels.ravel()[read_blocks], [SPLIT_CODE["train"], SPLIT_CODE["val"]])))
    rstats = dict(reader.stats, blocks_cached=int(read_blocks.size), cache_bytes=reader.cache_bytes, seconds=t_read)
    reader.close()
    ex = example_centers(sel, int(sc["example_centers"]), int(sc["example_seed"]))
    save_json(dict(center_ids=ex, rule="seeded choice among val centers at prepare time (before training)",
                   seed=int(sc["example_seed"])), D / "examples.json")
    # shared training plan + capacity matching
    tr = cfg["train"]
    plan = make_plan(n_train, int(tr["batch_size"]), int(tr["epochs"]), tb, int(tr["plan_seed"]),
                     tr.get("max_batches_per_epoch"))
    save_json(dict(plan.meta(), epoch_sha256=plan.epoch_sha256), D / "training_plan.json")
    arms, match_rows = resolve_arms(cfg["arms"], cfg["model"], ct.n, cfg["capacity"], strides)
    (run_dir / "models").mkdir(exist_ok=True)
    save_csv(match_rows, run_dir / "models" / "capacity_matching.csv")
    cap_ok = all(r["within_tolerance"] for r in match_rows)
    checks.update(max_stride_eligible=scheck["max_stride_eligible"], stride_rings_exact=scheck["stride_rings_exact"],
                  selection_targets_met=True, qc_inputs_valid=True,
                  split_context_disjoint=scheck["split_context_disjoint"],
                  random_controls_ok=scheck["random_controls_ok"], eval_masks_equal_forward=bool(eval_eq),
                  masks_nested=bool(nested), norm_train_only=bool(norm_ok), no_test_waveform_read=no_test,
                  capacity_within_tolerance=bool(cap_ok or cfg["capacity"].get("allow_out_of_tolerance")))
    save_json(dict(scheck, prepare_checks=checks), D / "split_checks.json")
    sel_digest = sel.digest()
    data_sha = hashlib.sha256(json.dumps(dict(sel=sel_digest, arrays=digests, u=sha256_array(u_idx),
                                              norm=[norm.mean, norm.std]), sort_keys=True).encode()).hexdigest()
    s0prov = json.loads((ct.stage0_dir / "provenance.json").read_text())
    save_json(dict(stage0_run=ct.stage0_dir.name, stage0_commit=s0prov.get("commit"), stage0_dirty=s0prov.get("dirty"),
                   stage0_hashes=ct.hashes, stage0_contract_checks=ct.checks, nhf=ct.path.name, source=ct.source,
                   selection_sha256=sel_digest, arrays_sha256=digests, data_sha256=data_sha,
                   union_budget=k_u, union_indices_sha256=sha256_array(u_idx), reader=rstats,
                   strides=strides, segments=ct.segments,
                   counts=dict(train_groups=int(len(sel.idx("train"))), val_groups=int(len(sel.idx("val"))),
                               train_waves=n_train, val_waves=int(arr["val"]["x"].shape[0]))),
              D / "stage0_reference.json")
    log(f"prepare: method={rep['method']} train={len(sel.idx('train'))} val={len(sel.idx('val'))} "
        f"pool={elig['common']} disjoint={scheck['split_context_disjoint']} random_ok={scheck['random_controls_ok']} "
        f"norm=({norm.mean:.6f}, {norm.std:.6f}) plan={plan.sha256[:12]} updates={plan.n_updates} "
        f"capacity={[(r['arm'], r['width'], round(100 * r['rel_mismatch'], 3)) for r in match_rows]}")
    bad = [k for k, v in checks.items() if v is not True]
    return dict(checks=checks, data_sha256=data_sha, plan_sha256=plan.sha256, arms=arms,
                blocker=(f"prepare checks failed: {bad}" if bad else None))


# ---------------------------------------------------------------------------
# shared loading for train / report
# ---------------------------------------------------------------------------
class Prepared:
    def __init__(self, ct, cfg, fwd, run_dir: Path, raw_dir: Path, state: dict):
        D = run_dir / "data"
        self.strides = [int(s) for s in cfg["selection"]["strides"]]
        self.sel = read_manifests(D, self.strides)
        self.arr, self.digests = {}, {}
        for sp in ("train", "val"):
            self.arr[sp], self.digests[sp] = load_arrays(raw_dir / "data" / f"{sp}.npz")
        nj = json.loads((D / "normalization.json").read_text())
        self.norm = AffineNorm(mean=float(nj["mean"]), std=float(nj["std"]), n_values=int(nj["n_values"]), source="train")
        tb = training_budgets(fwd, cfg)
        self.train_budgets = tb
        self.masks = {int(k): fwd.mask(int(k)) for k in sorted(set(tb) | set(ct.budgets))}
        self.u_idx, _ = union_index(self.masks)
        data_sha = hashlib.sha256(json.dumps(dict(sel=self.sel.digest(), arrays=self.digests,
                                                  u=sha256_array(self.u_idx), norm=[self.norm.mean, self.norm.std]),
                                             sort_keys=True).encode()).hexdigest()
        if data_sha != state.get("data_sha256"):
            raise RuntimeError("prepared data / manifests differ from the recorded prepare digest (refusing to mix)")
        tr = cfg["train"]
        self.plan = make_plan(int(self.arr["train"]["x"].shape[0]), int(tr["batch_size"]), int(tr["epochs"]), tb,
                              int(tr["plan_seed"]), tr.get("max_batches_per_epoch"))
        if self.plan.sha256 != state.get("plan_sha256"):
            raise RuntimeError("training plan differs from the recorded plan (refusing to mix)")
        self.arms, self.match_rows = resolve_arms(cfg["arms"], cfg["model"], ct.n, cfg["capacity"], self.strides)
        self.n_groups = {sp: int(len(self.sel.idx(sp))) for sp in ("train", "val")}
        self.examples = json.loads((D / "examples.json").read_text())["center_ids"]

    def norm_x(self, sp):
        return ((self.arr[sp]["x"] - self.norm.mean) / self.norm.std).astype(np.float32)

    def norm_ctx(self, sp, kind):
        if kind is None:
            return None
        return ((self.arr[sp]["ctx"][kind].astype(np.float64) - self.norm.mean) / self.norm.std).astype(np.float32)


# ---------------------------------------------------------------------------
# stage: train
# ---------------------------------------------------------------------------
def train_one(arm: dict, pr: Prepared, ct, cfg, fwd, run_dir: Path, raw_dir: Path, ref_state: dict, ref_hash: str,
              dev, dinfo, logger) -> dict:
    aid = arm["id"]
    A = raw_dir / "arms" / aid
    if A.exists():                                         # an earlier incomplete attempt: keep it, start fresh
        A.rename(raw_dir / "arms" / f"{aid}.incomplete_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}")
    A.mkdir(parents=True)
    tr = cfg["train"]
    cond = cfg["model"]["cond"]
    model, info = build_arm_model(arm["context"], arm["hidden"], cfg["model"], ct.n, int(cfg["seed"]), ref_state,
                                  bool(tr.get("deterministic", True)))
    model.to(dev)
    kind = ctx_kind(arm)
    tin = ArmInputs(pr.norm_x("train"), pr.norm_ctx("train", kind), pr.u_idx, dev)
    vin = ArmInputs(pr.norm_x("val"), pr.norm_ctx("val", kind), pr.u_idx, dev)
    eval_budgets = [int(k) for k in ct.budgets]
    primary_epoch = int(tr["primary_epoch"])
    metrics, per_wave, wrows, extra = [], {}, [], {}
    ex_local = [int(np.flatnonzero(pr.sel.idx("val") == c)[0]) for c in pr.examples]

    def on_milestone(m, epoch):
        for sp, inp in (("val", vin), ("train", tin)):
            rows, sq, xhs = evaluate(m, inp, pr.arr[sp]["x"], pr.n_groups[sp], ct.segments, eval_budgets, pr.masks,
                                     fwd, cond, pr.norm.mean, pr.norm.std, int(tr["eval_batch"]))
            for r in rows:
                metrics.append(dict(arm=aid, epoch=epoch, split=sp, status="ok", **r))
            if sp == "val":
                for k, v in sq.items():
                    per_wave[f"val_e{epoch:03d}_K{k}"] = v
                if epoch == primary_epoch:
                    extra["examples"] = {f"K{k}": xhs[k][ex_local] for k in xhs}
        ws = weight_stats(m)
        if ws is not None:
            wrows.append(dict(arm=aid, epoch=epoch, context=arm["context"], stride=arm.get("stride"),
                              **{f"w_{i}": v for i, v in enumerate(ws["weights"])},
                              **({f"logit_{i}": v for i, v in enumerate(ws["logits"])} if ws["logits"] else {}),
                              entropy=ws["entropy"], entropy_max=ws["entropy_max"], n_eff=ws["n_eff"], w_max=ws["w_max"],
                              w_min=ws["w_min"], l1_to_uniform=ws["l1_to_uniform"], w_sum=ws["w_sum"],
                              finite=ws["finite"], nonnegative=ws["nonnegative"]))
        if epoch == primary_epoch:
            k0 = int(cfg["eval"]["runtime_budget"])
            extra["sparse_only"] = sparse_only_check(m, vin, pr.arr["val"]["x"], pr.masks[k0], k0, fwd, cond)
            extra["runtime"] = timed_inference(m, vin, pr.masks[k0], k0, fwd, cond, int(tr["eval_batch"]))

    t0 = time.perf_counter()
    res = train_arm(model, aid, tin, vin, pr.plan, fwd, tr, cond, eval_budgets, pr.masks, A / "checkpoints",
                    on_milestone, logger)
    milestones = sorted(int(e) for e in tr["save_epochs"])
    np.savez(A / "per_wave_val.npz", **per_wave)
    if "examples" in extra:
        np.savez(A / "examples.npz", **extra["examples"])
    R = run_dir
    for sub in ("training/arms", "eval/arms", "models/arms"):
        (R / sub).mkdir(parents=True, exist_ok=True)
    save_csv(res["history"], R / "training" / "arms" / f"{aid}_history.csv")
    if wrows:
        save_csv(wrows, R / "training" / "arms" / f"{aid}_weights.csv")
    if res["alpha_by_epoch"]:
        save_csv(res["alpha_by_epoch"], R / "training" / "arms" / f"{aid}_alpha_by_epoch.csv")
    save_csv(metrics, R / "eval" / "arms" / f"{aid}_metrics.csv")
    pck = res["checkpoints"].get(primary_epoch, {})
    # softmax is evaluated in float32 (model dtype): |sum - 1| is O(1e-7), not O(1e-16)
    wm_ok = all(r["finite"] and r["nonnegative"] and abs(r["w_sum"] - 1.0) < 1e-5 for r in wrows)
    logits_updated, logits_note = None, None
    if arm["context"] == "wmean" and wrows:
        moved = bool(any(abs(r.get(f"logit_{i}", 0.0)) > 0 for r in wrows for i in range(8)))
        if res["updates"] >= MIN_UPDATES_ALPHA:
            logits_updated = moved
        else:
            # zero-init head (update 1: no gradient reaches W_ctx) and zero-init W_ctx (update 2: dL/dalpha = 0)
            # -> alpha cannot move before update 3. Verify that exact expectation instead of "updated".
            grads_zero = all(h.get("alpha_grad_mean_abs") == 0.0 for h in res["history"])
            logits_updated = None if (not moved and grads_zero) else False
            logits_note = (f"not testable: {res['updates']} updates < {MIN_UPDATES_ALPHA} (alpha moves from update 3 "
                           f"by construction); alpha gradients exactly 0 and logits unchanged as expected: "
                           f"{not moved and grads_zero}")
    summary = dict(
        arm=aid, context=arm["context"], source=arm["source"], stride=arm.get("stride"), ctx_kind=kind,
        hidden=int(arm["hidden"]), input_dim=info["input_dim"], n_params=info["n_params"],
        n_params_expected=arm["n_params_expected"], match_target=arm.get("match_target"),
        init_sha256=info["init_sha256"], base_init_sha256=info["base_init_sha256"],
        base_init_equals_reference=(info["base_init_sha256"] == ref_hash) if int(arm["hidden"]) == int(cfg["model"]["hidden"]) else None,
        ctx_proj_zero_init=info["ctx_proj_zero"], alpha_zero_init=info["alpha_zero"],
        epochs=len(res["history"]), updates=res["updates"], plan_updates=pr.plan.n_updates,
        plan_consumed_ok=res["plan_consumed_ok"], consumed_plan_sha256=res["consumed_plan_sha256"],
        milestones_done=sorted(res["checkpoints"]), milestones_expected=milestones,
        primary_checkpoint=pck.get("path"), primary_checkpoint_sha256=pck.get("sha256"),
        primary_weights_sha256=pck.get("weights_sha256"), checkpoints=res["checkpoints"],
        device=str(dev), device_info=dinfo, train_seconds=res["train_seconds"], wall_seconds=time.perf_counter() - t0,
        peak_gpu_memory_bytes=res["peak_gpu_memory_bytes"], peak_rss_mb=res["peak_rss_mb"],
        loss_after_dc=res["loss_after_dc"], sparse_only=extra.get("sparse_only"), runtime=extra.get("runtime"),
        weights_valid=wm_ok, wmean_logits_updated=logits_updated, wmean_logits_note=logits_note,
        observed_exact=bool(all(m["observed_exact"] for m in metrics)),
        metrics_finite=bool(all(m["finite"] and np.isfinite(m["missing_rmse"]) for m in metrics)))
    save_json(summary, R / "models" / "arms" / f"{aid}.json")
    return summary


def stage_train(ct, cfg, fwd, run_dir, raw_dir, state, arms_req, log, logger) -> dict:
    pr = Prepared(ct, cfg, fwd, run_dir, raw_dir, state)
    dev, dinfo = device_of(cfg)
    log(f"train: device {dinfo}")
    ref_state = reference_init(cfg["model"], ct.n, int(cfg["seed"]), bool(cfg["train"].get("deterministic", True)))
    # same key convention as build_arm_model's base_init_sha256 (SpatialP state keys carry the "base." prefix)
    ref_hash = state_sha256({f"base.{k}": v for k, v in ref_state.items()}, "base.")
    todo = [a for a in pr.arms if (arms_req is None or a["id"] in arms_req)]
    unknown = sorted(set(arms_req or []) - {a["id"] for a in pr.arms})
    if unknown:
        raise ValueError(f"unknown arms {unknown}")
    trained = []
    for a in todo:
        aid = a["id"]
        if aid in state["arms_done"]:
            log(f"train: {aid} already complete, skipped")
            continue
        log(f"train: {aid} (context={a['context']} source={a['source']} stride={a.get('stride')} hidden={a['hidden']})")
        try:
            s = train_one(a, pr, ct, cfg, fwd, run_dir, raw_dir, ref_state, ref_hash, dev, dinfo, logger)
            state["arms_done"][aid] = dict(seconds=s["wall_seconds"], primary_sha256=s["primary_checkpoint_sha256"])
            state["arms_failed"].pop(aid, None)
            trained.append(aid)
        except Exception as e:  # noqa: BLE001  (recorded; the run ends with status failed)
            state["arms_failed"][aid] = f"{type(e).__name__}: {e}"
            logger.error(f"train: {aid} FAILED\n{traceback.format_exc()}")
        save_json(state, run_dir / "run_state.json")
        if aid in state["arms_done"]:
            with open(run_dir / "completed.tsv", "a") as fp:
                fp.write(f"arm:{aid}\t{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\t"
                         f"{state['arms_done'][aid]['seconds']:.1f}\n")
    return dict(device=dinfo, trained=trained)


# ---------------------------------------------------------------------------
# stage: report
# ---------------------------------------------------------------------------
def baseline_eval(pr: Prepared, ct, split: str) -> tuple[list, dict]:
    rows, sq = [], {}
    x = pr.arr[split]["x"]
    seg_of = np.repeat(np.arange(len(ct.segments)), pr.n_groups[split])
    for k in ct.budgets:
        m = pr.masks[k]
        view = SparseView.observe(x, m)
        for name, fn in (("LIN", interp_linear_sparse), ("PCHIP", interp_pchip_sparse)):
            xh = fn(view)[:, 0]
            xh[:, m] = x[:, m]
            for st, sl in [("all", slice(None))] + [(f"segment={s}", seg_of == si) for si, s in enumerate(ct.segments)]:
                met = center_metrics(xh[sl], x[sl], m)
                met.pop("_sq")
                rows.append(dict(arm=name, epoch="", split=split, status="baseline", K=int(k), stratum=st,
                                 n_groups=pr.n_groups[split], observed_exact=bool(np.array_equal(xh[:, m], x[:, m])), **met))
            if split == "val":
                sq[(name, int(k))] = np.sum((xh[:, ~m] - x[:, ~m]) ** 2, axis=1)
    return rows, sq


def stage_report(ct, cfg, fwd, run_dir: Path, raw_dir: Path, state: dict, tag: str, log) -> dict:
    pr = Prepared(ct, cfg, fwd, run_dir, raw_dir, state)
    R = run_dir
    tr = cfg["train"]
    primary_epoch = int(tr["primary_epoch"])
    arms = pr.arms
    status = {a["id"]: ("complete" if a["id"] in state["arms_done"] else
                        ("failed" if a["id"] in state["arms_failed"] else "not_run")) for a in arms}
    metrics, summaries, per_wave, hist, wts, alph = [], {}, {}, [], [], []
    for a in arms:
        aid = a["id"]
        if status[aid] != "complete":
            continue
        metrics += [{k: _num(v) if k not in ("arm", "split", "stratum", "status") else v for k, v in r.items()}
                    for r in _csv(R / "eval" / "arms" / f"{aid}_metrics.csv")]
        summaries[aid] = json.loads((R / "models" / "arms" / f"{aid}.json").read_text())
        z = np.load(raw_dir / "arms" / aid / "per_wave_val.npz")
        for k in ct.budgets:
            key = f"val_e{primary_epoch:03d}_K{int(k)}"
            if key in z.files:
                per_wave[(aid, int(k))] = z[key]
        hist += _csv(R / "training" / "arms" / f"{aid}_history.csv")
        if (R / "training" / "arms" / f"{aid}_weights.csv").exists():
            wts += _csv(R / "training" / "arms" / f"{aid}_weights.csv")
        if (R / "training" / "arms" / f"{aid}_alpha_by_epoch.csv").exists():
            alph += _csv(R / "training" / "arms" / f"{aid}_alpha_by_epoch.csv")
    for sp in ("val", "train"):
        rows, sq = baseline_eval(pr, ct, sp)
        metrics += rows
        per_wave.update(sq)
    for a in arms:
        if status[a["id"]] == "failed":
            metrics.append(dict(arm=a["id"], epoch=primary_epoch, split="val", status="failed",
                                reason=state["arms_failed"][a["id"]]))
    E = R / "eval"
    save_csv(metrics, E / "metrics.csv")
    for m in metrics:
        if m.get("epoch") not in ("", None):
            m["epoch"] = int(m["epoch"])
    table = primary_table([m for m in metrics if m.get("status") in ("ok", "baseline")], arms, status, ct.primary,
                          ct.budgets, primary_epoch)
    save_csv(table, E / "primary_ranking.csv")
    comps = comparisons(arms)
    bcfg = cfg["bootstrap"]
    vi = pr.sel.idx("val")
    blk = split_block_id(pr.sel.row[vi], pr.sel.col[vi], int(bcfg["block_size"]), int(ct.info["nx"]))
    paired = paired_rows(per_wave, comps, pr.n_groups["val"], len(ct.segments), blk, ct.budgets, ct.primary, ct.n,
                         pr.masks, int(bcfg["seed"]), int(bcfg["draws"]))
    save_csv(paired, E / "paired_summary.csv")
    runtime = []
    for aid, s in summaries.items():
        rt = s.get("runtime") or {}
        runtime.append(dict(arm=aid, n_params=s["n_params"], updates=s["updates"], epochs=s["epochs"],
                            train_seconds=s["train_seconds"], seconds_per_epoch=s["train_seconds"] / max(1, s["epochs"]),
                            infer_K=rt.get("K"), infer_rows=rt.get("rows"), infer_seconds=rt.get("seconds"),
                            infer_waves_per_second=rt.get("waves_per_second"), nfe=1, device=s["device"],
                            peak_gpu_memory_bytes=s["peak_gpu_memory_bytes"], peak_rss_mb=s["peak_rss_mb"],
                            protocol=rt.get("protocol")))
    save_csv(runtime, E / "runtime.csv")
    msum = []
    for a in arms:
        s = summaries.get(a["id"])
        mr = next((r for r in pr.match_rows if r["arm"] == a["id"]), None)
        msum.append(dict(arm=a["id"], status=status[a["id"]], context=a["context"], source=a["source"],
                         stride=a.get("stride"), hidden=a["hidden"], input_dim=None if s is None else s["input_dim"],
                         n_params=a["n_params_expected"] if s is None else s["n_params"],
                         match_target=a.get("match_target"), match_target_params=None if mr is None else mr["target"],
                         match_rel_mismatch_pct=None if mr is None else 100 * mr["rel_mismatch"],
                         epochs=None if s is None else s["epochs"], updates=None if s is None else s["updates"],
                         primary_checkpoint_sha256=None if s is None else s["primary_checkpoint_sha256"],
                         primary_weights_sha256=None if s is None else s["primary_weights_sha256"],
                         device=None if s is None else s["device"], train_seconds=None if s is None else s["train_seconds"],
                         peak_gpu_memory_bytes=None if s is None else s["peak_gpu_memory_bytes"]))
    save_csv(msum, R / "models" / "model_summary.csv")
    save_csv(hist, R / "training" / "history.csv")
    uni = [dict(arm=a["id"], epoch=e, context="uniform", stride=a.get("stride"), **{f"w_{i}": 0.125 for i in range(8)},
                entropy=float(np.log(8)), n_eff=8.0, l1_to_uniform=0.0, note="fixed uniform reference")
           for a in arms if a["context"] == "uniform" and status[a["id"]] == "complete"
           for e in sorted(int(x) for x in tr["save_epochs"])]
    save_csv(wts + [u for u in uni if not any(w["arm"] == u["arm"] and int(w["epoch"]) == u["epoch"] for w in wts)],
             R / "training" / "weights.csv")
    # ---- figures ----
    F = R / "figures"
    geo = json.loads((R / "data" / "geometry.json").read_text())
    PL.geometry_stride(ct.labels, pr.sel, geo, F / "01_geometry_stride.png", tag)
    PL.learning_curves(hist, F / "02_learning_curves.png", tag)
    PL.primary_rmse(table, F / "03_primary_rmse.png", tag)
    PL.rmse_by_k(table, ct.budgets, F / "04_rmse_by_K.png", tag)
    PL.stride_comparison(table, pr.strides, F / "05_stride_comparison.png", tag)
    PL.weight_maps(wts, primary_epoch, F / "06_weight_maps.png", tag)
    PL.paired_controls(paired, F / "07_capacity_and_random_controls.png", tag)
    k_ex = int(cfg["figures"]["example_budget"])
    ex = {}
    for aid in cfg["figures"]["example_arms"]:
        p = raw_dir / "arms" / aid / "examples.npz"
        if status.get(aid) == "complete" and p.exists():
            ex[aid] = np.load(p)[f"K{k_ex}"]
    ex_local = [int(np.flatnonzero(vi == c)[0]) for c in pr.examples]
    xv = pr.arr["val"]["x"][ex_local]
    lin = interp_linear_sparse(SparseView.observe(xv, pr.masks[k_ex]))[:, 0]
    PL.examples(xv, lin, ex, pr.masks[k_ex], [(int(pr.sel.row[c]), int(pr.sel.col[c])) for c in pr.examples],
                ct.segments[0], k_ex, F / "08_reconstruction_examples.png", tag)
    return dict(status=status, table=table, paired=paired, summaries=summaries, metrics=metrics, runtime=runtime,
                weights=wts, match_rows=pr.match_rows, comps=comps, n_val_blocks=int(np.unique(blk).size))


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------
def _f(v, fmt="{:.3f}"):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "NA"
    try:
        return fmt.format(v)
    except (TypeError, ValueError):
        return str(v)


def write_summary(path: Path, mode: str, run_id: str, cfg: dict, res: dict, checks: dict, prep_ref: dict, elig: dict):
    L = [f"# Spatial Stage 1 summary — run `{run_id}` ({mode})", ""]
    if mode == "smoke":
        L += ["> **SMOKE RUN**: small subset, 1–2 epochs. Numbers validate the pipeline only and are NOT research "
              "results.", ""]
    L += ["Automatically generated factual tables (draft material for Research Log 09). No hypothesis is decided "
          "automatically.", "", "## Data", "",
          f"- Stage 0 run: `{prep_ref['stage0_run']}` (commit {prep_ref.get('stage0_commit')}); NHF `{prep_ref['nhf']}`",
          f"- Centers: train {prep_ref['counts']['train_groups']} / val {prep_ref['counts']['val_groups']} XY "
          f"({prep_ref['counts']['train_waves']} / {prep_ref['counts']['val_waves']} waveforms); selection "
          f"`{elig['selection']['method']}`; common pool {elig['common']}",
          f"- {elig['comparability']}",
          f"- Strides {prep_ref['strides']}; masks nested_uniform + endpoints; eval K {cfg['eval']['budgets']}, "
          f"primary {cfg['eval']['primary']}; primary epoch {cfg['train']['primary_epoch']} (fixed)",
          f"- Validation spatial blocks for the bootstrap: {res['n_val_blocks']} (single seed; exploratory CIs)", "",
          "## Primary table (validation pooled missing RMSE, mean of K16/K32)", "",
          "| rank | arm | status | params | primary (mV) | " + " | ".join(f"K{k} (mV)" for k in cfg["eval"]["budgets"])
          + " | gain vs SP-B0 |", "|---|---|---|---|---|" + "---|" * len(cfg["eval"]["budgets"]) + "---|"]
    for r in sorted(res["table"], key=lambda r: (r.get("rank") is None, r.get("rank") or 0)):
        L.append(f"| {r.get('rank', '-')} | {r['arm']} | {r['status']} | {r['n_params'] or ''} | "
                 f"{_f(r['primary_rmse_mV'])} | " + " | ".join(_f(r.get(f'K{k}_rmse_mV')) for k in cfg["eval"]["budgets"])
                 + f" | {_f(r.get('rel_gain_vs_SP-B0'), '{:+.2%}')} |")
    L += ["", "## Pre-specified paired comparisons (primary; arm − reference; 95% spatial-block bootstrap CI)", "",
          "| question | arm | reference | Δ RMSE (mV) | rel. gain | 95% CI (mV) | groups improved |",
          "|---|---|---|---|---|---|---|"]
    for p in res["paired"]:
        if p["K"] == "primary":
            L.append(f"| {p['question']} | {p['arm']} | {p['reference']} | {_f(p['delta_rmse_mV'])} | "
                     f"{_f(p['rel_gain'], '{:+.2%}')} | [{_f(p['ci95_lo_mV'])}, {_f(p['ci95_hi_mV'])}] | "
                     f"{_f(p['frac_groups_improved'], '{:.1%}')} |")
    if res["weights"]:
        L += ["", "## Learned mean weights (primary epoch)", ""]
        for w in res["weights"]:
            if int(w["epoch"]) == int(cfg["train"]["primary_epoch"]):
                ws = [float(w[f"w_{i}"]) for i in range(8)]
                L.append(f"- {w['arm']}: w = [{', '.join(f'{v:.4f}' for v in ws)}], n_eff {_f(_num(w['n_eff']))}, "
                         f"L1 to uniform {_f(_num(w['l1_to_uniform']), '{:.4f}')}")
    L += ["", "## Capacity matching", ""] + [
        f"- {r['arm']}: width {r['width']}, params {r['count']} vs target {r['target']} ({r['target_arm']}), "
        f"mismatch {100 * r['rel_mismatch']:+.3f}% (tolerance ±{100 * r['tolerance']:.1f}%)" for r in res["match_rows"]]
    L += ["", "## Checks", ""] + [f"- {k}: {v}" for k, v in checks.items() if not isinstance(v, (dict, list))]
    L += ["", "## Reading guide / limits", "",
          f"- {100 * cfg['heuristic_rel_gain']:.0f} % relative gain is an exploratory effect-size reference, not a "
          "significance test or an adoption rule.",
          "- Local vs random differs in distance, arrangement and correlation, not only in 'spatial-ness'.",
          "- CONCAT vs WMEAN have different parameter counts at the same hidden width; widened P controls are a "
          "different architecture. Information preservation is not isolated.",
          "- Stride 16 is a dilated 3x3 context, not a whole-map global context.",
          "- Learned direction weights are not physical material properties.",
          "- Single file, single seed, in-file spatial split (not a held-out file); full-rate references include "
          "measurement noise."]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
def verify_gate(gate: Path, cfg_path: str) -> int:
    st = json.loads((gate / "run_state.json").read_text())
    ck = json.loads((gate / "checks.json").read_text()) if (gate / "checks.json").exists() else {}
    base_sha = cfg_sha(load_config(cfg_path))
    rep = dict(gate=str(gate), mode=st.get("mode"), status=st.get("status"),
               all_invariants_pass=ck.get("all_invariants_pass"),
               code_matches=st.get("code_sha256") == code_sha256(), base_config_matches=st.get("base_config_sha256") == base_sha)
    rep["valid"] = bool(rep["mode"] == "smoke" and rep["status"] == "complete" and rep["all_invariants_pass"] is True
                        and rep["code_matches"] and rep["base_config_matches"])
    print(json.dumps(rep, indent=1))
    return 0 if rep["valid"] else 4


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.verify_gate:
        return verify_gate(Path(args.verify_gate), args.config)
    t_start = time.perf_counter()
    cfg, applied, base_sha = resolve_config(args)
    mode = args.mode
    try:   # config errors (arm / stride mismatch, ...) are reported before any run directory is created
        validate_arms([dict(a, stride=a.get("stride"), hidden=a.get("hidden", cfg["model"]["hidden"]))
                       for a in cfg["arms"]], cfg["selection"]["strides"])
        if arms_unknown := sorted(set(a.strip() for a in (args.arms or "").split(",") if a.strip())
                                  - {a["id"] for a in cfg["arms"]}):
            raise ValueError(f"--arms: unknown arm ids {arms_unknown}")
    except ValueError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    csha, code = cfg_sha(cfg), code_sha256()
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
        run_id = args.run_id or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"_stage1_{mode}"
        out, raw = Path(cfg["run"]["output"]), Path(cfg["run"]["raw_output"])
        run_dir = (out if out.is_absolute() else REPO / out) / run_id
        raw_dir = (raw if raw.is_absolute() else REPO / raw) / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        raw_dir.mkdir(parents=True, exist_ok=False)
        for sub in ("data", "models", "training", "eval", "figures"):
            (run_dir / sub).mkdir()
        (raw_dir / "data").mkdir()
        state = dict(run_id=run_id, mode=mode, status="running", config_sha256=csha, base_config_sha256=base_sha,
                     code_sha256=code, raw_dir=str(raw_dir), completed=[], arms_done={}, arms_failed={},
                     data_sha256=None, plan_sha256=None)
        save_yaml(dict(config=cfg, applied_overrides=applied, mode=mode, version=__version__), run_dir / "resolved_config.yaml")
        save_json(provenance(REPO), run_dir / "provenance.json")
        save_json(state, run_dir / "run_state.json")
        (run_dir / "completed.tsv").write_text("stage\tcompleted_utc\tseconds\n")
        (run_dir / "commands.sh").write_text("#!/usr/bin/env bash\n# commands of this run (repository root)\n")
    with open(run_dir / "commands.sh", "a") as fp:
        fp.write(" ".join(["python"] + [json.dumps(a) if " " in a else a for a in sys.argv]) + "\n")
    set_progress("log", 30)
    logger = get_logger(run_dir, "spatial1")
    log = logger.info
    tag = f"{mode} | run {run_id}" + (" | SMOKE: not a research result" if mode == "smoke" else "")
    arms_req = None if not args.arms else [a.strip() for a in args.arms.split(",") if a.strip()]

    ct = load_contract(cfg["stage0"]["run_dir"], REPO)
    if not ct.checks["stage0_contract_ok"]:
        save_json(dict(ct.checks, all_invariants_pass=False, blocker="Stage 0 contract verification failed"),
                  run_dir / "checks.json")
        log(f"blocker: Stage 0 contract failed {[k for k, v in ct.checks.items() if not v]}")
        return 3
    if [int(k) for k in cfg["eval"]["budgets"]] != ct.budgets or [int(k) for k in cfg["eval"]["primary"]] != ct.primary:
        log("blocker: eval budgets / primary differ from the Stage 0 masks")
        return 3
    fwd = p_forward(forward_cfg(cfg, ct.source), ct.n)
    wanted = list(STAGES) if args.stage == "all" else [args.stage]
    if "prepare" not in wanted and "prepare" not in state["completed"]:
        log("refused: prepare has not completed in this run")
        return 1
    timings = {}
    for st in wanted:
        if st == "prepare" and "prepare" in state["completed"]:
            log("stage prepare: already completed, skipped")
            continue
        t0 = time.perf_counter()
        log(f"stage {st}: start")
        if st == "prepare":
            out = stage_prepare(ct, cfg, fwd, run_dir, raw_dir, log)
            if out.get("blocker"):
                state["status"] = "failed"
                save_json(state, run_dir / "run_state.json")
                save_json(dict(out["checks"], all_invariants_pass=False, blocker=out["blocker"]), run_dir / "checks.json")
                log(f"blocker: {out['blocker']}")
                return 3
            state.update(data_sha256=out["data_sha256"], plan_sha256=out["plan_sha256"])
            save_json(out["checks"], run_dir / "data" / "prepare_checks.json")
        elif st == "train":
            tout = stage_train(ct, cfg, fwd, run_dir, raw_dir, state, arms_req, log, logger)
            if tout["trained"] and "report" in state["completed"]:
                state["completed"].remove("report")       # earlier report is stale (new arms trained)
                state["status"] = "partial"
        elif st == "report":
            res = stage_report(ct, cfg, fwd, run_dir, raw_dir, state, tag, log)
        timings[st] = time.perf_counter() - t0
        if st != "train":
            if st not in state["completed"]:
                state["completed"].append(st)
            with open(run_dir / "completed.tsv", "a") as fp:
                fp.write(f"{st}\t{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\t{timings[st]:.1f}\n")
        save_json(state, run_dir / "run_state.json")
        log(f"stage {st}: done ({timings[st]:.1f}s, peak RSS {rss_mb():.0f} MB)")

    all_ids = [a["id"] for a in resolve_arms(cfg["arms"], cfg["model"], ct.n, cfg["capacity"], cfg["selection"]["strides"])[0]]
    complete = all(a in state["arms_done"] for a in all_ids)
    failed = sorted(state["arms_failed"])
    if "report" not in wanted:
        if complete and not failed and "report" in state["completed"] and state.get("status") == "complete":
            log("nothing new trained; the existing report / complete status remain valid")
            return 0
        state["status"] = "failed" if failed else "partial"
        save_json(state, run_dir / "run_state.json")
        save_json(dict(run_id=run_id, mode=mode, status=state["status"], completed=state["completed"],
                       arms_done=sorted(state["arms_done"]), arms_failed=state["arms_failed"],
                       seconds_this_invocation=time.perf_counter() - t_start,
                       note="partial: report not generated in this invocation"), run_dir / "run_summary.json")
        log(f"{state['status']} run; continue with --resume {run_dir}")
        return 1 if failed else 0
    # ---- checks ----
    prep = json.loads((run_dir / "data" / "prepare_checks.json").read_text())
    checks = dict(prep)
    sm = res["summaries"]
    concat_inits = {sm[a]["init_sha256"] for a in sm if sm[a]["context"] == "concat"}
    checks.update(
        all_arms_complete=complete and not failed,
        all_milestones_complete=all(s["milestones_done"] == s["milestones_expected"] for s in sm.values()),
        same_plan_all_arms=all(s["plan_consumed_ok"] and s["consumed_plan_sha256"] == state["plan_sha256"]
                               and s["updates"] == s["plan_updates"] for s in sm.values()),
        same_hidden_init_equal=all(s["base_init_equals_reference"] in (True, None) for s in sm.values()),
        context_columns_zero_init=all(s["ctx_proj_zero_init"] and s["alpha_zero_init"] for s in sm.values()),
        concat_init_equal_local_random=len(concat_inits) <= 1,
        param_counts_match=all(s["n_params"] == s["n_params_expected"] for s in sm.values()),
        weights_valid=all(s["weights_valid"] for s in sm.values()),
        wmean_logits_updated=all(s["wmean_logits_updated"] is not False for s in sm.values()),
        wmean_logits_note=sorted({s["wmean_logits_note"] for s in sm.values() if s.get("wmean_logits_note")}) or None,
        sparse_only=all((s["sparse_only"] or {}).get("prediction_unchanged") is True for s in sm.values()),
        hard_dc_exact=all(s["observed_exact"] for s in sm.values())
        and all(m.get("observed_exact") in (True, "True") for m in res["metrics"] if m.get("status") == "baseline"),
        metrics_finite=all(s["metrics_finite"] for s in sm.values()),
        no_test_evaluation=True)
    expected = ["resolved_config.yaml", "provenance.json", "commands.sh", "completed.tsv", "run_state.json",
                "data/eligibility_summary.json", "data/center_manifest.csv", "data/context_manifest.csv.gz",
                "data/split_checks.json", "data/normalization.json", "data/masks.csv", "data/geometry.json",
                "data/observed_footprint.json", "data/stage0_reference.json", "data/training_plan.json",
                "models/model_summary.csv", "models/capacity_matching.csv", "training/history.csv",
                "training/weights.csv", "eval/metrics.csv", "eval/primary_ranking.csv", "eval/paired_summary.csv",
                "eval/runtime.csv"] + [f"figures/{f}" for f in (
                    "01_geometry_stride.png", "02_learning_curves.png", "03_primary_rmse.png", "04_rmse_by_K.png",
                    "05_stride_comparison.png", "06_weight_maps.png", "07_capacity_and_random_controls.png",
                    "08_reconstruction_examples.png")]
    prep_ref = json.loads((run_dir / "data" / "stage0_reference.json").read_text())
    elig = json.loads((run_dir / "data" / "eligibility_summary.json").read_text())
    write_summary(run_dir / "summary.md", mode, run_id, cfg, res, checks, prep_ref, elig)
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
                   all_invariants_pass=checks["all_invariants_pass"], stage_seconds_this_invocation=timings,
                   total_seconds_this_invocation=time.perf_counter() - t_start, peak_rss_mb=rss_mb(),
                   no_test_evaluation=True, raw_dir=str(raw_dir)), run_dir / "run_summary.json")
    log(f"status={state['status']} all_invariants_pass={checks['all_invariants_pass']} -> {run_dir}"
        + (f" FAILED: {bad}" if bad else ""))
    if state["status"] == "partial":
        return 0
    return 0 if checks["all_invariants_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
