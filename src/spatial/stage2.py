"""Spatial Stage 2: multi-scale concatenation (Research Log 10; instruction.md).

Two arms, 16 context slots each (offsets are storage-grid (row, col) = (dy, dx), not physical XY):
    MS-CONCAT-S4-S16  : slots 0-7 = stride_offsets(16), slots 8-15 = stride_offsets(4)   (original order)
    MS-CONCAT-S16-EXT : slots 0-7 = stride_offsets(16), slots 8-15 = EXT16 (8 further points on the
                        Chebyshev-16 perimeter, lexicographic order, see EXT16_OFFSETS)
The first eight slots are identical. Both arms: one bias-free zero-initialized projection of the
slot-major flattened observed-only contexts (16N -> hidden), the unchanged center P:
    a_p = [z_p * m, m, p_lin]  (3N),   C_p = [z_q0; ...; z_q15]  (16N),   z_q = where(m, z_q, 0)
    h0  = base.inp(a_p) + W_C C_p,   x_hat = p_lin + base.out(base.out_norm(Blocks(h0, Emb(c(K)))))
(src.spatial.stage1_model.SpatialP with n_slots = 16; the Stage 1 builder keeps its 8-slot default.)
N = 612, hidden 128: center input 1836, context input 9792, W_C [128, 9792] = 1,253,376 parameters,
base P 428,356 -> 1,681,732 per arm (closed form, checked against the built model).

Context arrays: kind "S<s>" (parent Stage 1 arrays, reused read-only) and kind "EXT" (new values read
from the same NHF with the calibrated BlockReader, train / val blocks only, for the selected centers and
the union sample set U). A 16-slot input = concat of two 8-slot kinds along the slot axis.
"""
from __future__ import annotations

import hashlib

import numpy as np
import torch

from src.progressive.model import build_model, count_parameters
from src.progressive.utils import seed_everything

from .data import SPLIT_CODE, BlockReader, patch_blocks, sha256_array
from .stage1_data import stride_offsets
from .stage1_model import SpatialP, spatial_param_count, state_sha256

EXT16_OFFSETS = np.array([(-16, -8), (-16, 8), (-8, -16), (-8, 16), (8, -16), (8, 16), (16, -8), (16, 8)],
                         dtype=np.int64)
N_SLOTS = 16


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------
def kind_offsets(kind: str, ext_offsets: np.ndarray) -> np.ndarray:
    """int64 [8, 2] (dy, dx) of one 8-slot kind: 'S<s>' -> stride_offsets(s) (original order), 'EXT' -> ext."""
    if kind == "EXT":
        return np.asarray(ext_offsets, np.int64).reshape(-1, 2)
    if kind.startswith("S"):
        return stride_offsets(int(kind[1:]))
    raise ValueError(f"unknown slot kind {kind!r}")


def arm_offsets(slots: list[str], ext_offsets: np.ndarray) -> np.ndarray:
    """int64 [8 * len(slots), 2]: slot-major concatenation of the kinds (slot j of kind i -> 8 i + j)."""
    return np.concatenate([kind_offsets(k, ext_offsets) for k in slots])


def geometry_checks(arms: list[dict], ext_offsets, outer_stride: int, n_slots: int = N_SLOTS) -> dict:
    """Offsets per arm: exact count, distinct, no center, max Chebyshev = outer stride, common first eight
    slots (= the outer stride ring); EXT: on the outer perimeter, distinct from the outer ring,
    lexicographically ordered."""
    ext = np.asarray(ext_offsets, np.int64).reshape(-1, 2)
    R = int(outer_stride)
    out: dict = dict(arms={})
    firsts = []
    for a in arms:
        off = arm_offsets(a["slots"], ext)
        cheb = np.abs(off).max(1)
        uniq = len({tuple(map(int, v)) for v in off})
        firsts.append(off[:8])
        out["arms"][a["id"]] = dict(
            n_offsets=int(off.shape[0]), n_unique=uniq, has_center=bool((cheb == 0).any()), max_chebyshev=int(cheb.max()),
            first8_is_outer_ring=bool(np.array_equal(off[:8], stride_offsets(R))),
            ok=bool(off.shape[0] == n_slots and uniq == n_slots and not (cheb == 0).any() and int(cheb.max()) == R
                    and np.array_equal(off[:8], stride_offsets(R))))
    ext_cheb = np.abs(ext).max(1)
    ext_set = {tuple(map(int, v)) for v in ext}
    ring = {tuple(map(int, v)) for v in stride_offsets(R)}
    lex = [tuple(map(int, v)) for v in ext]
    out["ext"] = dict(n=int(ext.shape[0]), all_on_outer_perimeter=bool((ext_cheb == R).all()),
                      distinct=len(ext_set) == ext.shape[0], disjoint_from_outer_ring=not (ext_set & ring),
                      lexicographic=lex == sorted(lex),
                      euclid=sorted({float(np.hypot(*v)) for v in ext}),
                      note="denser sampling of the same Chebyshev-R square; not a larger stride, not a constant-"
                           "Euclidean ring")
    out["ext"]["ok"] = bool(out["ext"]["n"] == 8 and out["ext"]["all_on_outer_perimeter"] and out["ext"]["distinct"]
                            and out["ext"]["disjoint_from_outer_ring"] and out["ext"]["lexicographic"])
    out["common_first8"] = bool(all(np.array_equal(f, firsts[0]) for f in firsts))
    out["geometry_ok"] = bool(out["common_first8"] and out["ext"]["ok"] and all(v["ok"] for v in out["arms"].values()))
    return out


def offset_rows(arms: list[dict], ext_offsets) -> list[dict]:
    rows = []
    for a in arms:
        for j, k in enumerate(a["slots"]):
            for i, (dy, dx) in enumerate(kind_offsets(k, ext_offsets)):
                rows.append(dict(arm=a["id"], slot=8 * j + i, kind=k, kind_slot=i, dy=int(dy), dx=int(dx),
                                 chebyshev=int(max(abs(dy), abs(dx))), grid_euclid=float(np.hypot(dy, dx))))
    return rows


# ---------------------------------------------------------------------------
# new context positions: blocks, label / split checks, QC, gather
# ---------------------------------------------------------------------------
def kind_blocks(rows, cols, kind: str, ext_offsets, nx: int, ny: int) -> np.ndarray:
    """int64 [C, 8] storage blocks (raises if a neighbour leaves the grid: no wrap / padding)."""
    return patch_blocks(np.asarray(rows, np.int64), np.asarray(cols, np.int64), kind_offsets(kind, ext_offsets), nx, ny)


def input_position_checks(labels: np.ndarray, split: np.ndarray, center: np.ndarray, ctx: dict) -> dict:
    """Every input position (center + all context kinds) carries the center's split label (train / val,
    never test or buffer); train / val input position sets are disjoint; per-center positions distinct."""
    flat = np.asarray(labels).ravel()
    out: dict = dict(label_purity={}, n_input_positions={}, kinds=sorted(ctx))
    sets = {}
    for sp in ("train", "val"):
        i = np.flatnonzero(split == sp)
        allb = np.concatenate([center[i]] + [ctx[k][i].ravel() for k in sorted(ctx)])
        u = np.unique(allb)
        sets[sp] = u
        out["label_purity"][sp] = bool(np.all(flat[u] == SPLIT_CODE[sp]))
        out["n_input_positions"][sp] = int(u.size)
        out.setdefault("same_split_center_overlap", {})[sp] = int(np.isin(np.unique(np.concatenate(
            [ctx[k][i].ravel() for k in sorted(ctx)])), center[i]).sum())
    out["train_val_intersection"] = int(np.intersect1d(sets["train"], sets["val"]).size)
    out["test_or_buffer_positions"] = int(sum(int((flat[s] == SPLIT_CODE["test"]).sum() + (flat[s] < 0).sum())
                                              for s in sets.values()))
    allk = np.concatenate([center[:, None]] + [ctx[k] for k in sorted(ctx)], axis=1)
    out["per_center_positions_distinct"] = bool(all(np.unique(r).size == r.size for r in allk))
    out["ok"] = bool(all(out["label_purity"].values()) and out["train_val_intersection"] == 0
                     and out["test_or_buffer_positions"] == 0 and out["per_center_positions_distinct"])
    out["note"] = ("same-split overlap (a context position that is also a center, or shared between centers) is "
                   "allowed and counted; such rows are not independent samples")
    return out


def qc_new_positions(reader: BlockReader, blocks: np.ndarray, rows: np.ndarray, cols: np.ndarray,
                     center_ids: np.ndarray, max_list: int = 50) -> dict:
    """Raw-validity QC (calibration range / finite, every segment) of [C, 8] new blocks. Failures are
    reported with positions; never dropped, imputed or replaced."""
    reader.ensure(blocks)
    ok = reader.valid_xy(blocks)
    bad = np.argwhere(~ok)
    fails = [dict(center_id=int(center_ids[c]), center_row=int(rows[c]), center_col=int(cols[c]), slot=int(j),
                  q_block=int(blocks[c, j])) for c, j in bad[:max_list]]
    return dict(n_positions=int(blocks.size), n_unique=int(np.unique(blocks).size), n_failed=int(bad.shape[0]),
                n_centers_affected=int(np.unique(bad[:, 0]).size) if bad.size else 0, failures=fails,
                ok=bool(bad.shape[0] == 0))


def gather_kind(reader: BlockReader, blocks: np.ndarray, segments, u_idx: np.ndarray) -> np.ndarray:
    """float32 [S * C, 8, |U|] calibrated V at the union index set U, segment-major rows (same layout as
    the parent Stage 1 context arrays: row si * C + i)."""
    reader.ensure(blocks)
    out = np.concatenate([reader.get(seg, blocks)[..., u_idx] for seg in segments]).astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError("non-finite values in QC-passed new context inputs (QC / reader inconsistency)")
    return out


def measured_distances(xy: dict, center: np.ndarray, blocks: np.ndarray) -> dict:
    """Center -> neighbour XY distance (nm) per segment: quantiles and per-slot medians."""
    out = {}
    for sid, (x, y) in xy.items():
        xf, yf = x.ravel(), y.ravel()
        d = np.hypot(xf[blocks] - xf[center][:, None], yf[blocks] - yf[center][:, None])
        q = np.quantile(d, [0.0, 0.05, 0.5, 0.95, 1.0])
        out[sid] = dict(min=float(q[0]), p05=float(q[1]), median=float(q[2]), p95=float(q[3]), max=float(q[4]),
                        slot_median=[float(v) for v in np.median(d, axis=0)])
    return out


def footprint(split: np.ndarray, center: np.ndarray, ctx_by_arm: dict) -> dict:
    """Unique XY positions referenced per arm and split (center + its 16 neighbours), reuse across centers."""
    out = {}
    for aid, blocks in ctx_by_arm.items():
        for sp in ("train", "val"):
            i = np.flatnonzero(split == sp)
            refs = np.concatenate([center[i], blocks[i].ravel()])
            u = np.unique(refs)
            out.setdefault(aid, {})[sp] = dict(unique_xy=int(u.size), references=int(refs.size),
                                               reuse_factor=float(refs.size / max(1, u.size)),
                                               observed_samples_per_center_per_segment="17K (center + 16 neighbours)")
    return out


def combined_digest(parts: dict) -> str:
    return hashlib.sha256("|".join(f"{k}:{parts[k]}" for k in sorted(parts)).encode()).hexdigest()


def array_sha(a: np.ndarray) -> str:
    return sha256_array(a)


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------
def build_ms_model(cfg_model: dict, n: int, seed: int, ref_state: dict, n_slots: int = N_SLOTS,
                   deterministic: bool = True) -> tuple[SpatialP, dict]:
    """Concat SpatialP with `n_slots` context slots. The base is the seed-`seed` INITIAL center P state
    (ref_state = stage1_model.reference_init, i.e. SP-B0's initialization; never trained weights);
    the context projection [hidden, n_slots * N] is bias-free and zero-initialized. Mirrors
    stage1_model.build_arm_model (whose default stays 8 slots); the parameter count is checked against
    the closed form."""
    seed_everything(seed, deterministic)
    base = build_model(dict(cfg_model), n)
    base.load_state_dict(ref_state)
    model = SpatialP(base, "concat", n_slots=int(n_slots))
    expect = spatial_param_count(n, int(cfg_model["hidden"]), int(cfg_model["depth"]), int(cfg_model["cond_dim"]),
                                 int(cfg_model["n_freq"]), "concat", cfg_model.get("cond", "log_budget"),
                                 n_slots=int(n_slots))
    actual = count_parameters(model)
    if actual != expect:
        raise RuntimeError(f"parameter count {actual} != closed form {expect} (n_slots={n_slots})")
    sd = model.state_dict()
    info = dict(context="concat", n_slots=int(n_slots), hidden=int(cfg_model["hidden"]), n_params=int(actual),
                n_params_expected=int(expect), input_dim=model.input_dim, center_input_dim=3 * n,
                context_input_dim=int(model.ctx_proj.in_features), ctx_proj_shape=list(model.ctx_proj.weight.shape),
                ctx_proj_bias=model.ctx_proj.bias is not None, ctx_proj_params=int(model.ctx_proj.weight.numel()),
                init_sha256=state_sha256(sd), base_init_sha256=state_sha256(sd, "base."),
                ctx_proj_zero=bool(float(model.ctx_proj.weight.detach().abs().max()) == 0.0))
    return model, info


@torch.no_grad()
def initial_output_equals_p(model: SpatialP, x_t: torch.Tensor, m: torch.Tensor, c: torch.Tensor,
                            ctx: torch.Tensor) -> bool:
    """Untrained (zero context projection) output == the center P output, bitwise."""
    model.eval()
    return bool(torch.equal(model(x_t, m, c, ctx), model.base(x_t, m, c)))
