"""Spatial Stage 1 arms, capacity matching, pre-specified paired comparisons and the primary table
(instruction §4, §6.2).

Arm spec (configs/spatial_stage1.yaml `arms`):
    id       : e.g. SP-WMEAN-S4
    context  : none | uniform | wmean | concat
    source   : none | local | random
    stride   : int (local) | null
    hidden   : int | "match:<arm id>" (widened center-only capacity control)
Comparison rules (arm - reference, lower RMSE = better), generated from the arm metadata:
    spatial utility   : every local arm vs SP-B0, and vs the capacity control of its family
                        (mean family: uniform / wmean -> the control matched to a wmean arm;
                         concat family -> the control matched to a concat arm)
    mean weighting    : wmean vs uniform at the same stride
    aggregation       : concat vs wmean at the same stride
    spatial range     : larger vs smaller stride within wmean and within concat (all pairs)
    real vs random    : every local concat vs the random concat
    model capacity    : every widened control vs SP-B0
    reference         : SP-B0 vs LIN (linear interpolation of the same center / mask)
"""
from __future__ import annotations

import numpy as np

from .residual_similarity import block_bootstrap_rmse
from .stage1_data import kind_name, split_block_id
from .stage1_model import match_width, spatial_param_count

BASELINES = ("LIN", "PCHIP")


def family(arm: dict) -> str | None:
    return {"uniform": "mean", "wmean": "mean", "concat": "concat"}.get(arm["context"])


def ctx_kind(arm: dict) -> str | None:
    if arm["source"] == "local":
        return kind_name(arm["stride"])
    if arm["source"] == "random":
        return "RAND"
    return None


def validate_arms(arms: list[dict], strides) -> None:
    ids = [a["id"] for a in arms]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate arm ids: {ids}")
    for a in arms:
        if a["context"] not in ("none", "uniform", "wmean", "concat"):
            raise ValueError(f"{a['id']}: bad context {a['context']}")
        if (a["context"] == "none") != (a["source"] == "none"):
            raise ValueError(f"{a['id']}: context/source mismatch")
        if a["source"] == "local" and int(a["stride"]) not in [int(s) for s in strides]:
            raise ValueError(f"{a['id']}: stride {a['stride']} not prepared (strides {list(strides)})")
        h = a.get("hidden")
        if isinstance(h, str) and (not h.startswith("match:") or h[6:] not in ids or a["context"] != "none"):
            raise ValueError(f"{a['id']}: hidden '{h}' must be match:<arm id> on a center-only arm")


def resolve_arms(arms_cfg: list[dict], cfg_model: dict, n: int, cap_cfg: dict, strides) -> tuple[list[dict], list[dict]]:
    """Resolved arms (hidden as int, expected parameter count) + capacity matching rows."""
    arms = [dict(a, stride=a.get("stride"), hidden=a.get("hidden", cfg_model["hidden"])) for a in arms_cfg]
    validate_arms(arms, strides)
    by = {a["id"]: a for a in arms}
    dims = (int(cfg_model["depth"]), int(cfg_model["cond_dim"]), int(cfg_model["n_freq"]))
    cond = cfg_model.get("cond", "log_budget")
    match_rows = []
    for a in arms:
        if not isinstance(a["hidden"], str):
            a["hidden"] = int(a["hidden"])
    for a in arms:
        if isinstance(a["hidden"], str):
            t = by[a["hidden"][6:]]
            target = spatial_param_count(n, int(t["hidden"]), *dims, t["context"], cond)
            mw = match_width(target, n, cfg_model, int(cfg_model["hidden"]), int(cap_cfg["search_max_width"]),
                             float(cap_cfg["tolerance"]))
            a["match_target"] = t["id"]
            a["hidden"] = mw["width"]
            match_rows.append(dict(arm=a["id"], target_arm=t["id"], **mw))
    for a in arms:
        a["n_params_expected"] = spatial_param_count(n, int(a["hidden"]), *dims, a["context"], cond)
        a["family"] = family(a)
        a["ctx_kind"] = ctx_kind(a)
    return arms, match_rows


def comparisons(arms: list[dict]) -> list[tuple]:
    """[(arm, reference, question)] following the module docstring rules."""
    out = []
    ids = {a["id"] for a in arms}

    def add(a, r, why):
        if a in ids | set(BASELINES) and r in ids | set(BASELINES) and a != r and (a, r, why) not in out:
            out.append((a, r, why))

    b0 = next((a["id"] for a in arms if a["context"] == "none" and not a.get("match_target")), None)
    caps = {}
    for a in arms:
        if a.get("match_target"):
            t = next(x for x in arms if x["id"] == a["match_target"])
            caps[family(t)] = a["id"]
    local = [a for a in arms if a["source"] == "local"]
    rnd = [a for a in arms if a["source"] == "random"]
    for a in local:
        if b0:
            add(a["id"], b0, "spatial utility vs center-only P")
        if family(a) in caps:
            add(a["id"], caps[family(a)], "spatial utility vs capacity-matched widened P")
    for a in local:
        if a["context"] == "wmean":
            for u in local:
                if u["context"] == "uniform" and int(u["stride"]) == int(a["stride"]):
                    add(a["id"], u["id"], "mean weighting: learnable vs uniform")
        if a["context"] == "concat":
            for w in local:
                if w["context"] == "wmean" and int(w["stride"]) == int(a["stride"]):
                    add(a["id"], w["id"], "aggregation: concat vs weighted mean (same stride / hidden)")
    for ctx in ("wmean", "concat"):
        fam = sorted([a for a in local if a["context"] == ctx], key=lambda a: int(a["stride"]))
        for i, lo in enumerate(fam):
            for hi in fam[i + 1:]:
                add(hi["id"], lo["id"], f"spatial range ({ctx}): stride {hi['stride']} vs {lo['stride']}")
    for a in local:
        if a["context"] == "concat":
            for r in rnd:
                if r["context"] == "concat":
                    add(a["id"], r["id"], "real vs random neighbours (concat)")
    for c in caps.values():
        if b0:
            add(c, b0, "model capacity: widened P vs center-only P")
    if b0:
        add(b0, "LIN", "reference: center-only P vs linear interpolation")
    return out


def group_ids(row: np.ndarray, col: np.ndarray, block_size: int, nx: int) -> np.ndarray:
    return split_block_id(row, col, block_size, nx)


def paired_rows(per_wave: dict, comps: list, n_groups: int, n_segments: int, block_id: np.ndarray, budgets,
                primary, n: int, masks: dict, seed: int, draws: int) -> list[dict]:
    """per_wave[(arm, K)] = squared missing error per val wave [S * G] (segment-major rows).
    XY groups (F + B summed) are the resampling unit inside spatial blocks (block_id [G])."""
    out = []
    for arm, ref, why in comps:
        for kk in list(budgets) + ["primary"]:
            ks = list(primary) if kk == "primary" else [kk]
            if not all((arm, k) in per_wave and (ref, k) in per_wave for k in ks):
                continue
            ne = np.stack([np.full(n_groups, n_segments * int((~masks[k]).sum()), np.float64) for k in ks])
            sa = np.stack([per_wave[(arm, k)].reshape(n_segments, n_groups).sum(0) for k in ks])
            sr = np.stack([per_wave[(ref, k)].reshape(n_segments, n_groups).sum(0) for k in ks])
            ra = float(np.mean(np.sqrt(sa.sum(1) / ne.sum(1))))
            rr = float(np.mean(np.sqrt(sr.sum(1) / ne.sum(1))))
            bt = block_bootstrap_rmse(sa, sr, ne, block_id, seed, draws)
            out.append(dict(K=kk, arm=arm, reference=ref, question=why, n_groups=int(n_groups),
                            n_val_blocks=bt["n_blocks"], rmse_arm_V=ra, rmse_ref_V=rr, delta_rmse_V=ra - rr,
                            delta_rmse_mV=(ra - rr) * 1e3, rel_gain=(rr - ra) / rr if rr > 0 else None,
                            frac_groups_improved=float(np.mean(sa.sum(0) < sr.sum(0))),
                            ci95_lo_mV=None if bt["ci_lo"] is None else bt["ci_lo"] * 1e3,
                            ci95_hi_mV=None if bt["ci_hi"] is None else bt["ci_hi"] * 1e3,
                            bootstrap_draws=draws, bootstrap_seed=seed, ci_method=bt["note"]))
    return out


def primary_table(metric_rows: list[dict], arms: list[dict], status: dict, primary, budgets, epoch: int) -> list[dict]:
    """One row per arm (and LIN / PCHIP): validation pooled missing RMSE at the fixed primary epoch;
    failed / missing arms stay in the table with their status (never silently dropped)."""
    val = {(m["arm"], int(m["K"])): m["missing_rmse"] for m in metric_rows
           if m["split"] == "val" and m["stratum"] == "all" and (m["epoch"] == epoch or m["arm"] in BASELINES)}
    out = []
    names = [a["id"] for a in arms] + list(BASELINES)
    meta = {a["id"]: a for a in arms}
    for nm in names:
        ks = [val.get((nm, int(k))) for k in primary]
        prim = float(np.mean(ks)) if all(v is not None and np.isfinite(v) for v in ks) else None
        a = meta.get(nm, {})
        out.append(dict(arm=nm, status=status.get(nm, "baseline" if nm in BASELINES else "not_run"),
                        context=a.get("context", "baseline"), source=a.get("source", "none"), stride=a.get("stride"),
                        hidden=a.get("hidden"), n_params=a.get("n_params_expected"), epoch=epoch if nm in meta else None,
                        primary_rmse_V=prim, primary_rmse_mV=None if prim is None else prim * 1e3,
                        **{f"K{k}_rmse_mV": (None if val.get((nm, int(k))) is None else val[(nm, int(k))] * 1e3)
                           for k in budgets}))
    ref = {r["arm"]: r["primary_rmse_V"] for r in out}
    b0 = next((a["id"] for a in arms if a["context"] == "none" and not a.get("match_target")), None)
    for r in out:
        for rf in (b0, "LIN"):
            if rf and ref.get(rf) and r["primary_rmse_V"] is not None:
                r[f"rel_gain_vs_{rf}"] = (ref[rf] - r["primary_rmse_V"]) / ref[rf]
    ranked = sorted([r for r in out if r["primary_rmse_V"] is not None], key=lambda r: r["primary_rmse_V"])
    for i, r in enumerate(ranked):
        r["rank"] = i + 1
    return out
