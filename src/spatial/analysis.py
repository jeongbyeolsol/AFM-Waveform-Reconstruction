"""Stage 0-A aggregate tables and the Stage 0-B ranking / shortlist (validation only).

Pair arrays have shape [S*C, 48] (segment-major rows; columns 0..23 = local OFFSETS24 slots,
24..47 = random control slots). Repeated positions across patches mean pair counts are NOT
independent samples: every table reports pair-level statistics together with the mean of
per-center-wave means and the mean of per-XY-group (F + B) means.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import spearmanr

from src.progressive.features import shift_group

from .similarity import REASONS, phase
from .stage0 import DESCRIPTORS, EUCLID_BINS, _bin_name

QUANTS = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)


def pair_meta(sel, segments, xy_dist_nm: dict) -> dict:
    """Metadata aligned with pair arrays: split, segment, center row id, group id, class labels."""
    C = len(sel.block)
    S = len(segments)
    offs = sel.offsets
    cheb = np.maximum(np.abs(offs[:, 0]), np.abs(offs[:, 1]))
    euc = np.hypot(offs[:, 0], offs[:, 1])
    loc_cls = np.array([_bin_name(e) for e in euc])
    cls = np.concatenate([loc_cls, np.full(24, "random")])
    kind = np.concatenate([np.full(24, "local"), np.full(24, "random")])
    chebq = np.concatenate([cheb, np.full(24, -1)])
    dist = np.concatenate([np.stack([xy_dist_nm[s]["local"] for s in segments]),
                           np.stack([xy_dist_nm[s]["random"] for s in segments])], axis=-1).reshape(S * C, 48) \
        if xy_dist_nm else np.full((S * C, 48), np.nan)
    return dict(split=np.tile(sel.split, S), seg=np.repeat(np.asarray(segments), C), center=np.arange(S * C),
                group=np.tile(sel.group_id, S), cls=cls, kind=kind, cheb=chebq, dist_nm=dist, C=C, S=S)


def _summ(v: np.ndarray, center: np.ndarray, group: np.ndarray) -> dict:
    ok = np.isfinite(v)
    if not ok.any():
        return dict(n=0, mean=None, median=None, center_mean=None, group_mean=None)
    v, center, group = v[ok], center[ok], group[ok]
    uc, ic = np.unique(center, return_inverse=True)
    cm = np.bincount(ic, weights=v) / np.bincount(ic)
    cg = group[np.unique(ic, return_index=True)[1]]
    ug, ig = np.unique(cg, return_inverse=True)
    gm = np.bincount(ig, weights=cm) / np.bincount(ig)
    return dict(n=int(v.size), mean=float(v.mean()), median=float(np.median(v)), center_mean=float(cm.mean()),
                group_mean=float(gm.mean()), n_centers=int(uc.size), n_groups=int(ug.size))


def _classes(meta, radius_cols=True):
    out = [(f"local_d={nme}", np.flatnonzero((meta["kind"] == "local") & (meta["cls"] == nme)))
           for nme in EUCLID_BINS.values()]
    out += [("local_r1", np.flatnonzero((meta["kind"] == "local") & (meta["cheb"] == 1))),
            ("local_r2ring", np.flatnonzero((meta["kind"] == "local") & (meta["cheb"] == 2))),
            ("random", np.flatnonzero(meta["kind"] == "random"))]
    return out


def _split_seg_sets(meta):
    for s in ("train", "val"):
        for g in ["all"] + sorted(set(meta["seg"].tolist())):
            rows = np.flatnonzero((meta["split"] == s) & ((meta["seg"] == g) if g != "all" else True))
            yield s, g, rows


def distance_summary(pair, cen, meta, strata) -> list[dict]:
    """Full-rate ORACLE similarities by distance class, random control, center strata and
    same / different full-fit shift group."""
    out = []
    keys = [k for k in pair if k.startswith("oracle_") and "_K" not in k]
    has_fit = "q_full_shift" in pair
    if has_fit:
        g_c = shift_group(cen["full_shift"])
        g_q = shift_group(pair["q_full_shift"])
        same = g_q == g_c[:, None]
        dshift = np.abs(pair["q_full_shift"] - cen["full_shift"][:, None]).astype(float)
        da = np.abs(pair["q_full_a"] - cen["full_a"][:, None])
        db = np.abs(pair["q_full_b"] - cen["full_b"][:, None])
    for s, g, rows in _split_seg_sets(meta):
        cstrata = [("all", np.ones(rows.size, bool))]
        if strata["available"]:
            cstrata += [("center_boundary_proxy", strata["boundary"][rows]), ("center_interior", ~strata["boundary"][rows])]
            cstrata += [(f"center_shift_group={['low', 'mid', 'high'][j]}", strata["group"][rows] == j) for j in range(3)]
        for cname, cm in cstrata:
            r = rows[cm]
            for cls, cols in _classes(meta):
                if r.size == 0 or cols.size == 0:
                    continue
                pstrata = [("all_pairs", None)]
                if has_fit:
                    pstrata += [("same_shift_group", True), ("different_shift_group", False)]
                for pname, pv in pstrata:
                    sub = np.ones((r.size, cols.size), bool) if pv is None else (same[np.ix_(r, cols)] == pv)
                    if not sub.any():
                        continue
                    cid = np.broadcast_to(meta["center"][r][:, None], sub.shape)[sub]
                    gid = np.broadcast_to(meta["group"][r][:, None], sub.shape)[sub]
                    row = dict(split=s, segment=g, center_stratum=cname, pair_class=cls, pair_stratum=pname,
                               n_pairs=int(sub.sum()), median_dist_nm=float(np.nanmedian(meta["dist_nm"][np.ix_(r, cols)][sub])))
                    for k in keys:
                        sm = _summ(pair[k][np.ix_(r, cols)][sub], cid, gid)
                        nm = k[len("oracle_"):]
                        row.update({f"{nm}_mean": sm["mean"], f"{nm}_median": sm["median"],
                                    f"{nm}_center_mean": sm["center_mean"], f"{nm}_group_mean": sm["group_mean"]})
                    if has_fit:
                        row["shift_group_agreement"] = float(same[np.ix_(r, cols)][sub].mean())
                        for nm, arr in (("abs_dshift", dshift), ("abs_da", da), ("abs_db_V", db)):
                            v = arr[np.ix_(r, cols)][sub]
                            row[f"{nm}_median"] = float(np.nanmedian(v)) if np.isfinite(v).any() else None
                    out.append(row)
    return out


def _corr(a, b):
    if a.size < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None, None, "constant or < 3 pairs"
    return float(np.corrcoef(a, b)[0, 1]), float(spearmanr(a, b).statistic), None


def _contexts(meta):
    loc1 = np.flatnonzero((meta["kind"] == "local") & (meta["cheb"] == 1))
    loc2 = np.flatnonzero(meta["kind"] == "local")
    rnd2 = np.flatnonzero(meta["kind"] == "random")
    rnd1 = rnd2[loc1]                                     # random slots matched to the R1 offsets
    return [("local_r1", loc1), ("local_r2", loc2), ("random_r1", rnd1), ("random_r2", rnd2)]


ORACLE_OF = {"RAW": "oracle_raw_cos", "RES": "oracle_res_cos", "POD3": "oracle_pod3_cos",
             "POD8": "oracle_pod8_cos", "POD16": "oracle_pod16_cos"}


def similarity_summary(pair, meta, budgets, sat=(0.99, 0.999)) -> list[dict]:
    out = []
    for s in ("train", "val"):
        rows = np.flatnonzero(meta["split"] == s)
        for k in budgets:
            common = np.ones((rows.size, 48), bool)
            for d in DESCRIPTORS:
                common &= np.isfinite(pair[f"s_{d}_K{k}"][rows])
            for ctx, cols in _contexts(meta):
                for d in DESCRIPTORS:
                    sp = pair[f"s_{d}_K{k}"][np.ix_(rows, cols)]
                    rs = pair[f"reason_{d}_K{k}"][np.ix_(rows, cols)]
                    orc_key = ORACLE_OF[d]
                    orc = pair[orc_key][np.ix_(rows, cols)] if orc_key in pair else np.full(sp.shape, np.nan)
                    for subset, msk in (("own_valid", np.isfinite(sp)), ("common_valid", common[:, cols])):
                        v = sp[msk]
                        row = dict(split=s, K=k, descriptor=d, context=ctx, subset=subset, n_pairs=int(sp.size),
                                   n_valid=int(msk.sum()), valid_fraction=float(msk.mean()) if sp.size else None)
                        if subset == "own_valid":
                            row.update({f"invalid_{REASONS[c]}": int((rs == c).sum()) for c in (1, 2, 3, 4)})
                        if v.size:
                            qs = np.quantile(v, QUANTS)
                            row.update(mean=float(v.mean()), std=float(v.std()),
                                       **{f"q{int(q * 100):02d}": float(x) for q, x in zip(QUANTS, qs)},
                                       **{f"frac_ge_{t}": float(np.mean(v >= t)) for t in sat})
                            o = orc[msk]
                            okp = np.isfinite(o)
                            pr, sr, why = _corr(v[okp], o[okp])
                            row.update(oracle=orc_key, oracle_n=int(okp.sum()), oracle_pearson=pr, oracle_spearman=sr,
                                       oracle_mae=float(np.mean(np.abs(v[okp] - o[okp]))) if okp.any() else None,
                                       oracle_corr_note=why)
                            if d == "RES" and f"oracle_resJ_cos_K{k}" in pair:
                                oj = pair[f"oracle_resJ_cos_K{k}"][np.ix_(rows, cols)][msk]
                                okj = np.isfinite(oj)
                                pj, sj, wj = _corr(v[okj], oj[okj])
                                row.update(oracle_resJ_pearson=pj, oracle_resJ_spearman=sj,
                                           oracle_resJ_mae=float(np.mean(np.abs(v[okj] - oj[okj]))) if okj.any() else None)
                        out.append(row)
    return out


def phase_summary(pair, meta, budgets, maps) -> list[dict]:
    out = []
    for s in ("train", "val"):
        rows = np.flatnonzero(meta["split"] == s)
        for k in budgets:
            for ctx, cols in _contexts(meta):
                for d in DESCRIPTORS:
                    sp = pair[f"s_{d}_K{k}"][np.ix_(rows, cols)]
                    ok = np.isfinite(sp)
                    for mp in maps:
                        th = phase(sp, mp)
                        if not (np.isfinite(th) == ok).all():
                            raise AssertionError("phase map changed the valid pair set")
                        v = np.degrees(th[ok])
                        row = dict(split=s, K=k, descriptor=d, context=ctx, mapping=mp, n_valid=int(ok.sum()))
                        if v.size:
                            z = np.exp(1j * th)
                            zc = np.where(ok, z, 0)
                            cnt = ok.sum(1)
                            mr = np.abs(zc.sum(1)[cnt > 0] / cnt[cnt > 0])
                            qs = np.quantile(v, (0.05, 0.25, 0.5, 0.75, 0.95))
                            row.update(theta_deg_median=float(qs[2]), theta_deg_q05=float(qs[0]),
                                       theta_deg_q25=float(qs[1]), theta_deg_q75=float(qs[3]), theta_deg_q95=float(qs[4]),
                                       frac_theta_eq_0=float(np.mean(v == 0)), frac_theta_eq_180=float(np.mean(v == 180)),
                                       frac_lt_1deg=float(np.mean(v < 1)), frac_lt_5deg=float(np.mean(v < 5)),
                                       frac_lt_15deg=float(np.mean(v < 15)), re_mean=float(np.real(z[ok]).mean()),
                                       im_mean=float(np.imag(z[ok]).mean()),
                                       center_resultant_median=float(np.median(mr)),
                                       center_resultant_mean=float(np.mean(mr)))
                        out.append(row)
    return out


def fit_stability(cen, meta_center_split, budgets, has_res) -> list[dict]:
    out = []
    for s in ("train", "val"):
        r = np.flatnonzero(meta_center_split == s)
        if "full_shift" in cen:
            fr = cen["full_r2"][r]
            out.append(dict(split=s, K="full", n=int(r.size), full_shift_median=float(np.median(cen["full_shift"][r])),
                            full_a_median=float(np.median(cen["full_a"][r])), full_b_V_median=float(np.median(cen["full_b"][r])),
                            full_r2_median=float(np.nanmedian(fr)), full_r2_q05=float(np.nanquantile(fr, 0.05)),
                            full_shift_group_counts={g: int(np.sum(shift_group(cen["full_shift"][r]) == j))
                                                     for j, g in enumerate(("low", "mid", "high"))}))
        if not has_res:
            continue
        for k in budgets:
            if f"sfit_valid_K{k}" not in cen:
                out.append(dict(split=s, K=k, n=int(r.size), status="RES unavailable at this K"))
                continue
            v = cen[f"sfit_valid_K{k}"][r].astype(bool)
            ds = (cen[f"sfit_shift_K{k}"][r] - cen["full_shift"][r])[v].astype(float)
            da = np.abs(cen[f"sfit_a_K{k}"][r] - cen["full_a"][r])[v]
            db = np.abs(cen[f"sfit_b_K{k}"][r] - cen["full_b"][r])[v]
            r2 = cen[f"sfit_r2_K{k}"][r][v]
            row = dict(split=s, K=k, n=int(r.size), valid_fraction=float(v.mean()))
            if v.any():
                row.update(shift_exact_rate=float(np.mean(ds == 0)), abs_dshift_median=float(np.median(np.abs(ds))),
                           abs_dshift_mean=float(np.mean(np.abs(ds))), abs_dshift_p90=float(np.quantile(np.abs(ds), 0.9)),
                           abs_da_median=float(np.median(da)), abs_db_V_median=float(np.median(db)),
                           sparse_r2_median=float(np.nanmedian(r2)) if np.isfinite(r2).any() else None,
                           sparse_r2_q05=float(np.nanquantile(r2, 0.05)) if np.isfinite(r2).any() else None,
                           shift_group_agreement=float(np.mean(shift_group(cen[f"sfit_shift_K{k}"][r][v])
                                                               == shift_group(cen["full_shift"][r][v]))))
            out.append(row)
    return out


def pod_condition(kcs, cen, meta_center_split) -> list[dict]:
    out = []
    for k, kc in kcs.items():
        for d, ps in kc.pods.items():
            row = dict(K=k, **{kk: v for kk, v in ps.diag.items() if kk not in ("K",)})
            for s in ("train", "val"):
                e = cen[f"podcoef_relerr{d}_K{k}"][meta_center_split == s]
                row[f"{s}_coef_relerr_median"] = float(np.median(e))
                row[f"{s}_coef_relerr_p90"] = float(np.quantile(e, 0.9))
            out.append(row)
    return out


def residual_context(pair, meta, budgets) -> list[dict]:
    out = []
    for s in ("train", "val"):
        rows = np.flatnonzero(meta["split"] == s)
        for k in budgets:
            for cls, cols in _classes(meta):
                row = dict(split=s, K=k, pair_class=cls, n_pairs=int(rows.size * cols.size))
                for nm in ("e_cos", "e_corr", "e_rmse_absdiff", "e_mae_absdiff"):
                    v = pair[f"{nm}_K{k}"][np.ix_(rows, cols)]
                    cid = np.broadcast_to(meta["center"][rows][:, None], v.shape).ravel()
                    gid = np.broadcast_to(meta["group"][rows][:, None], v.shape).ravel()
                    sm = _summ(v.ravel(), cid, gid)
                    unit = "_V" if "absdiff" in nm else ""
                    row.update({f"{nm}{unit}_mean": sm["mean"], f"{nm}{unit}_median": sm["median"],
                                f"{nm}{unit}_center_mean": sm["center_mean"], f"{nm}{unit}_group_mean": sm["group_mean"]})
                out.append(row)
    return out


# ---------------------------------------------------------------------------
# ranking / shortlist (validation only)
# ---------------------------------------------------------------------------
def primary_ranking(metrics: list[dict], budgets, primary) -> list[dict]:
    val = {(m["arm"], m["K"]): m for m in metrics if m["split"] == "val" and m["stratum"] == "all"
           and m.get("n_waves", 0) > 0}
    arms = sorted({a for a, _ in val})
    rows = []
    for a in arms:
        r = {f"K{k}_rmse_V": val[(a, k)]["missing_rmse"] for k in budgets if (a, k) in val}
        prim = [val[(a, k)]["missing_rmse"] for k in primary if (a, k) in val]
        allk = [val[(a, k)]["missing_rmse"] for k in budgets if (a, k) in val]
        m0 = next(val[(a, k)] for k in budgets if (a, k) in val)
        rows.append(dict(arm=a, kind=m0["kind"], context=m0["context"], radius=m0["radius"], similarity=m0["similarity"],
                         primary_rmse_V=float(np.mean(prim)) if len(prim) == len(primary) else None,
                         all_k_mean_rmse_V=float(np.mean(allk)) if len(allk) == len(budgets) else None,
                         diagnostic_only=any(val[(a, k)].get("diagnostic_only") for k in budgets if (a, k) in val), **r))
    ref = {x["arm"]: x for x in rows}
    for x in rows:
        for nm in ("LIN", "CENTER", "LOCAL_MEAN_R1", "POD_RECON_8"):
            if nm in ref and x["primary_rmse_V"] is not None and ref[nm]["primary_rmse_V"]:
                x[f"rel_gain_vs_{nm}"] = (ref[nm]["primary_rmse_V"] - x["primary_rmse_V"]) / ref[nm]["primary_rmse_V"]
        if x["arm"].startswith("LOCAL_"):
            rnd = "RAND_" + x["arm"][len("LOCAL_"):]
            if rnd in ref and ref[rnd]["primary_rmse_V"]:
                x["matched_random"] = rnd
                x["rel_gain_vs_matched_random"] = (ref[rnd]["primary_rmse_V"] - x["primary_rmse_V"]) / ref[rnd]["primary_rmse_V"]
        for k in budgets:
            if f"K{k}_rmse_V" in x and "CENTER" in ref and f"K{k}_rmse_V" in ref["CENTER"]:
                c = ref["CENTER"][f"K{k}_rmse_V"]
                x[f"K{k}_rel_gain_vs_CENTER"] = (c - x[f"K{k}_rmse_V"]) / c
    rows.sort(key=lambda x: (x["primary_rmse_V"] is None, x["primary_rmse_V"] or 0.0))
    for i, x in enumerate(rows):
        x["rank"] = i + 1
    return rows


def shortlist(ranking, sim_rows, kcs, primary, gate_frac, heuristic, invariants_ok) -> dict:
    """Stage 0 shortlist (no automatic model decision). Candidate set = LOCAL_{desc}_R1."""
    rank = {x["arm"]: x for x in ranking}
    gates = {}
    for d in DESCRIPTORS:
        vf = {k: next((r["valid_fraction"] for r in sim_rows if r["split"] == "val" and r["K"] == k and r["descriptor"] == d
                       and r["context"] == "local_r1" and r["subset"] == "own_valid"), None) for k in primary}
        pod_ok = True
        if d.startswith("POD"):
            pod_ok = all(not kcs[k].pods[int(d[3:])].diag["unreliable"] for k in primary)
        g = dict(valid_fraction=vf, valid_gate=all(v is not None and v >= gate_frac for v in vf.values()),
                 pod_condition_gate=pod_ok, invariants=invariants_ok)
        g["pass"] = bool(g["valid_gate"] and g["pod_condition_gate"] and invariants_ok)
        gates[d] = g
    cands = [dict(arm=f"LOCAL_{d}_R1", descriptor=d, primary_rmse_V=rank[f"LOCAL_{d}_R1"]["primary_rmse_V"],
                  **{k: v for k, v in rank[f"LOCAL_{d}_R1"].items() if k.startswith("rel_gain")})
             for d in DESCRIPTORS if f"LOCAL_{d}_R1" in rank and gates[d]["pass"]]
    cands.sort(key=lambda c: c["primary_rmse_V"])
    fam = lambda d: "POD" if d.startswith("POD") else d  # noqa: E731
    first = cands[0] if cands else None
    second = next((c for c in cands[1:] if fam(c["descriptor"]) != fam(first["descriptor"])), None) if first else None
    close = None
    if first and len(cands) > 1:
        close = (cands[1]["primary_rmse_V"] - first["primary_rmse_V"]) / first["primary_rmse_V"] < heuristic
    ctr = rank.get("CENTER", {}).get("primary_rmse_V")
    lm = rank.get("LOCAL_MEAN_R1", {}).get("primary_rmse_V")
    rm = rank.get("RAND_MEAN_R1", {}).get("primary_rmse_V")
    decision = []
    if ctr and lm and rm:
        if lm < ctr and lm < rm:
            decision.append("LOCAL_MEAN_R1 < CENTER and < RAND_MEAN_R1: preliminary evidence for spatial context"
                            + (" (both >= 1 %: strong exploratory candidate)" if (ctr - lm) / ctr >= heuristic
                               and (rm - lm) / rm >= heuristic else " (gain < 1 % on at least one comparison)"))
        elif abs(lm - rm) / rm < heuristic:
            decision.append("LOCAL_MEAN_R1 ~ RAND_MEAN_R1: locality not separated from extra observations / capacity")
        else:
            decision.append("LOCAL_MEAN_R1 is not better than both CENTER and RAND_MEAN_R1")
    if first and lm:
        g = (lm - first["primary_rmse_V"]) / lm
        verdict = ("candidate" if g >= heuristic else "not separated from uniform weighting (< 1 % heuristic)") \
            if g > 0 else "not supported"
        decision.append(f"{first['arm']} vs LOCAL_MEAN_R1: relative gain {g:+.2%} -> similarity weighting {verdict}")
    for a in ([first["arm"]] if first else []) + (["LOCAL_MEAN_R1"] if lm else []):
        neg = [k for k in sorted({int(c[1:].split("_")[0]) for c in rank.get(a, {}) if c.endswith("_rel_gain_vs_CENTER")
                                  and c.startswith("K")})
               if rank[a].get(f"K{k}_rel_gain_vs_CENTER") is not None and rank[a][f"K{k}_rel_gain_vs_CENTER"] < 0]
        if neg:
            decision.append(f"{a} is worse than CENTER at K={neg} (context gain is budget dependent)")
    if not cands:
        decision.append("no descriptor passed the gates: selection deferred")
    return dict(rule="first = gated LOCAL_{descriptor}_R1 with lowest validation primary (mean K=16/32 pooled missing "
                     "RMSE, V); second = lowest of a different descriptor family; R2 arms are reference only",
                gates=gates, candidates=cands, first=first, second=second, top_two_within_1pct=close,
                references={a: rank.get(a, {}).get("primary_rmse_V") for a in
                            ("LIN", "PCHIP", "CENTER", "CENTER_DUP", "LOCAL_MEAN_R1", "RAND_MEAN_R1", "POD_RECON_3",
                             "POD_RECON_8", "POD_RECON_16")},
                decision_notes=decision, automatic_model_selection=False,
                note="Exploratory heuristic (1 %), not a significance test; no complex / phase model is evaluated in "
                     "Stage 0; the user decides the next step.")
