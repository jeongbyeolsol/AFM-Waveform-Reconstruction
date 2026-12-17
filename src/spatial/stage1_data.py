"""Spatial Stage 1 data layer: common max-stride eligible centers, stride / random contexts, QC and
the sparse batch boundary (instruction.md §2, §3).

Geometry (storage grid, verified by the Stage 0 contract / geometry_report):
    OFFSETS8 = row-major (dy, dx) of the 3x3 ring without the center:
        (-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)
    stride s: q_i = p + s * offset_i (row / col bounds checked BEFORE the block index is formed;
    no wrap, no clipping, no padding, no substitution -> exactly 8 neighbours per kind).
    Context kinds: "S<s>" for every stride s and "RAND" (8 fixed random same-split XY positions).

Common centers: eligible_center_mask(labels, R = max stride) -- the whole (2R+1)^2 window carries ONE
train / val label (conservative erosion over the maximum spatial range). Every stride and the random
arm use the SAME center list. Selection uses coordinates + raw-validity QC only (never waveform
difficulty or reconstruction error).

Rows of the training arrays are segment-major: row r = si * C_split + i (si = segment index, i =
center index within the split); the XY group of row r is r % C_split. Contexts of a row always come
from the SAME segment as the center.

Sparse boundary: contexts are stored only at the union index set U = Omega_{K_U} of the largest
budget used anywhere (training / evaluation, nested masks => every Omega_K is a subset of U). The
model receives `sparse_context` = zero-filled [B, 8, N] with values only at the row's Omega_K
(torch.where, NaN-safe). Full-rate center values are used for the loss / metrics only.
"""
from __future__ import annotations

import gzip
import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .data import SPLIT_CODE, BlockReader, assign_random_controls, eligible_center_mask, patch_blocks, sha256_array

OFFSETS8 = np.array([(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)], dtype=np.int64)
NSLOT = 8


def kind_name(stride: int) -> str:
    return f"S{int(stride)}"


def stride_offsets(stride: int) -> np.ndarray:
    if int(stride) < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    return OFFSETS8 * int(stride)


def stride_blocks(rows: np.ndarray, cols: np.ndarray, stride: int, nx: int, ny: int) -> np.ndarray:
    """int64 [C, 8] storage blocks of the stride-s ring; raises if any neighbour leaves the grid."""
    return patch_blocks(np.asarray(rows, np.int64), np.asarray(cols, np.int64), stride_offsets(stride), nx, ny)


def split_block_id(rows, cols, block_size: int, nx: int) -> np.ndarray:
    """Spatial split-block id (Stage 0 block grid) of storage positions."""
    nbx = -(-int(nx) // int(block_size))
    return (np.asarray(rows) // block_size) * nbx + (np.asarray(cols) // block_size)


def largest_remainder(counts: np.ndarray, target: int) -> np.ndarray:
    """Integer quotas proportional to counts summing to min(target, sum); ties -> lower index."""
    counts = np.asarray(counts, np.int64)
    total = int(counts.sum())
    target = min(int(target), total)
    if total == 0 or target == 0:
        return np.zeros_like(counts)
    exact = counts * target / total
    base = np.floor(exact).astype(np.int64)
    rest = target - int(base.sum())
    frac = exact - base
    order = np.argsort(-frac, kind="stable")
    base[order[:rest]] += 1
    return np.minimum(base, counts)


# ---------------------------------------------------------------------------
# selection
# ---------------------------------------------------------------------------
@dataclass
class Stage1Selection:
    """Centers (train first, then val; canonical row-major order within a split) and contexts."""
    split: np.ndarray                      # str [C]
    row: np.ndarray                        # int64 [C]
    col: np.ndarray                        # int64 [C]
    block: np.ndarray                      # int64 [C] storage block of the center
    ctx: dict                              # kind -> int64 [C, 8] storage blocks (slot order fixed)
    strides: list
    report: dict = field(default_factory=dict)

    def idx(self, split: str) -> np.ndarray:
        return np.flatnonzero(self.split == split)

    @property
    def kinds(self) -> list:
        return [kind_name(s) for s in self.strides] + ["RAND"]

    def all_blocks(self, split: str | None = None) -> np.ndarray:
        i = np.arange(len(self.block)) if split is None else self.idx(split)
        return np.unique(np.concatenate([self.block[i]] + [self.ctx[k][i].ravel() for k in self.kinds]))

    def digest(self) -> str:
        parts = [sha256_array(self.block), sha256_array(np.asarray([SPLIT_CODE[s] for s in self.split], np.int64))]
        parts += [sha256_array(self.ctx[k]) for k in self.kinds]
        return sha256_array(np.frombuffer("".join(parts).encode(), dtype=np.uint8))


def eligibility_summary(labels: np.ndarray, strides, block_size: int, old_blocks: np.ndarray | None,
                        old_split: np.ndarray | None) -> dict:
    """Pool sizes per stride radius and for the max-stride (common) window, per split and split block;
    intersection of the Stage 0 centers with the common pool."""
    ny, nx = labels.shape
    R = int(max(strides))
    out: dict = dict(max_stride=R, window=f"{2 * R + 1}x{2 * R + 1}", by_stride={}, common={}, common_by_block={},
                     rule="eligible_center_mask(labels, radius=max stride): the whole window carries one train/val label")
    flat = labels.ravel()
    for s in sorted(set(int(v) for v in strides)):
        e = eligible_center_mask(labels, s).ravel()
        out["by_stride"][kind_name(s)] = {sp: int((e & (flat == SPLIT_CODE[sp])).sum()) for sp in ("train", "val", "test")}
    elig = eligible_center_mask(labels, R).ravel()
    for sp in ("train", "val", "test"):
        pool = np.flatnonzero(elig & (flat == SPLIT_CODE[sp]))
        out["common"][sp] = int(pool.size)
        if sp == "test":
            continue                                  # geometry-only count; nothing is read
        bid = split_block_id(pool // nx, pool % nx, block_size, nx)
        ub, cnt = np.unique(bid, return_counts=True)
        out["common_by_block"][sp] = {str(int(b)): int(c) for b, c in zip(ub, cnt)}
        out.setdefault("n_blocks_with_pool", {})[sp] = int(ub.size)
    if old_blocks is not None:
        ob = np.asarray(old_blocks, np.int64)
        inter = {}
        for sp in ("train", "val"):
            m = np.asarray(old_split) == sp
            inter[sp] = dict(n_stage0=int(m.sum()), n_eligible_max_stride=int(elig[ob[m]].sum()))
        out["stage0_centers_in_common_pool"] = inter
    return out


def _qc_ok(reader: BlockReader, blocks: np.ndarray) -> np.ndarray:
    """[C, Q] blocks -> bool [C]: every position valid (raw QC) in every segment."""
    reader.ensure(blocks)
    return reader.valid_xy(blocks).all(axis=1)


def select_common_centers(labels: np.ndarray, nx: int, ny: int, strides, targets: dict, reader: BlockReader,
                          seed: int, block_size: int, old_blocks: np.ndarray | None = None,
                          old_split: np.ndarray | None = None) -> tuple[dict, dict]:
    """Common centers per split (int64 sorted storage blocks) + report.

    1. If every Stage 0 center is max-stride eligible, passes QC (center + all stride rings) and the
       counts equal the targets, the Stage 0 manifest is reused unchanged.
    2. Otherwise: block-stratified seeded selection from the max-stride pool. Quotas per split block
       = largest-remainder allocation proportional to the block's pool size (ties -> lower block id);
       within a block a seeded permutation is scanned in order, accepting candidates whose center and
       all stride neighbours are valid in every segment (QC failure -> next candidate of the SAME
       block). One numpy Generator(seed) is consumed block by block (ascending id), train then val.
    Shortfalls are reported, never filled by relaxing stride / split rules."""
    R = int(max(strides))
    elig = eligible_center_mask(labels, R).ravel()
    flat = labels.ravel()
    rep: dict = dict(targets={k: int(v) for k, v in targets.items()}, seed=int(seed), method=None, selected={},
                     rejected_qc={}, shortfall={}, block_quota={}, stage0_reuse=None)

    def ring(blocks):
        r, c = blocks // nx, blocks % nx
        return np.concatenate([blocks[:, None]] + [stride_blocks(r, c, s, nx, ny) for s in strides], axis=1)

    if old_blocks is not None:
        ob, osp = np.asarray(old_blocks, np.int64), np.asarray(old_split)
        all_elig = bool(elig[ob].all())
        counts_ok = all(int((osp == sp).sum()) == int(targets[sp]) for sp in ("train", "val"))
        reuse = dict(all_eligible=all_elig, counts_equal_targets=counts_ok, qc_ok=None)
        if all_elig and counts_ok:
            ok = _qc_ok(reader, ring(ob))
            reuse["qc_ok"] = bool(ok.all())
            if ok.all():
                rep["stage0_reuse"] = dict(reuse, reused=True)
                rep["method"] = "stage0_manifest_reused"
                chosen = {sp: np.sort(ob[osp == sp]) for sp in ("train", "val")}
                for sp in ("train", "val"):
                    rep["selected"][sp] = int(chosen[sp].size)
                    rep["shortfall"][sp] = 0
                    rep["rejected_qc"][sp] = dict(count=0)
                return chosen, rep
        rep["stage0_reuse"] = dict(reuse, reused=False)
    rep["method"] = "block_stratified_seeded"
    rng = np.random.default_rng(int(seed))
    chosen = {}
    for sp in ("train", "val"):
        pool = np.flatnonzero(elig & (flat == SPLIT_CODE[sp]))
        bid = split_block_id(pool // nx, pool % nx, block_size, nx)
        ub, cnt = np.unique(bid, return_counts=True)
        quota = largest_remainder(cnt, int(targets[sp]))
        acc, rej, qrows = [], [], []
        for b, n_b, q in zip(ub, cnt, quota):
            cand = pool[bid == b]
            order = cand[rng.permutation(cand.size)]
            got, pos = [], 0
            while len(got) < q and pos < order.size:
                batch = order[pos:pos + (int(q) - len(got))]
                pos += batch.size
                ok = _qc_ok(reader, ring(batch))
                got.extend(batch[ok].tolist())
                rej.extend(batch[~ok].tolist())
            acc.extend(got)
            qrows.append(dict(split_block=int(b), pool=int(n_b), quota=int(q), selected=len(got),
                              shortfall=int(q) - len(got)))
        chosen[sp] = np.sort(np.asarray(acc, dtype=np.int64))
        rep["selected"][sp] = int(chosen[sp].size)
        rep["shortfall"][sp] = max(0, int(targets[sp]) - int(chosen[sp].size))
        rep["rejected_qc"][sp] = dict(count=len(rej), blocks=sorted(rej)[:50],
                                      reason="invalid raw sample (out of signal_minmax / non-finite) at the center "
                                             "or a stride neighbour (any segment)")
        rep["block_quota"][sp] = qrows
        rep.setdefault("pool", {})[sp] = int(pool.size)
    return chosen, rep


def build_selection(chosen: dict, randoms: dict, nx: int, ny: int, strides, report: dict) -> Stage1Selection:
    sp, bl, rd = [], [], []
    for s in ("train", "val"):
        sp.append(np.full(len(chosen[s]), s))
        bl.append(chosen[s])
        rd.append(randoms[s])
    block = np.concatenate(bl).astype(np.int64)
    row, col = block // nx, block % nx
    ctx = {kind_name(s): stride_blocks(row, col, s, nx, ny) for s in strides}
    ctx["RAND"] = np.concatenate(rd).astype(np.int64)
    return Stage1Selection(split=np.concatenate(sp).astype(str), row=row, col=col, block=block, ctx=ctx,
                           strides=[int(s) for s in strides], report=report)


def random_contexts(chosen: dict, labels: np.ndarray, nx: int, ny: int, reader: BlockReader, seed: int,
                    n_slots: int, min_cheb: int, n_candidates: int) -> tuple[dict, dict]:
    """Reuses data.assign_random_controls (same split, distinct, valid in all segments, Chebyshev >=
    min_cheb, seeded candidate order, raises on shortfall -> no silent relaxation). min_cheb must exceed
    the max stride so the random positions never coincide with the center or a stride neighbour."""
    return assign_random_controls(chosen, labels, nx, ny, reader, int(seed), int(n_slots), int(min_cheb),
                                  int(n_candidates))


# ---------------------------------------------------------------------------
# checks / reports
# ---------------------------------------------------------------------------
def selection_checks(sel: Stage1Selection, labels: np.ndarray, nx: int, ny: int, min_cheb: int) -> dict:
    """Max-stride eligibility, exact stride rings, input-set purity / disjointness, random controls."""
    flat = labels.ravel()
    R = int(max(sel.strides))
    elig = eligible_center_mask(labels, R).ravel()
    out: dict = {}
    out["max_stride_eligible"] = bool(elig[sel.block].all())
    exact = True
    for s in sel.strides:
        exact &= bool(np.array_equal(sel.ctx[kind_name(s)], stride_blocks(sel.row, sel.col, s, nx, ny)))
        dy = sel.ctx[kind_name(s)] // nx - sel.row[:, None]
        dx = sel.ctx[kind_name(s)] % nx - sel.col[:, None]
        exact &= bool(np.array_equal(np.stack([dy, dx], -1), np.broadcast_to(stride_offsets(s), dy.shape + (2,))))
    out["stride_rings_exact"] = exact
    sets, purity = {}, {}
    for sp in ("train", "val"):
        b = sel.all_blocks(sp)
        sets[sp] = set(b.tolist())
        purity[sp] = bool(np.all(flat[b] == SPLIT_CODE[sp]))
    test_pos = set(np.flatnonzero(flat == SPLIT_CODE["test"]).tolist())
    inter = dict(train_val=len(sets["train"] & sets["val"]), train_test=len(sets["train"] & test_pos),
                 val_test=len(sets["val"] & test_pos))
    out["label_purity"] = purity
    out["intersections"] = inter
    out["n_input_positions"] = {k: len(v) for k, v in sets.items()}
    out["split_context_disjoint"] = bool(all(v == 0 for v in inter.values()) and all(purity.values()))
    rd = sel.ctx["RAND"]
    cheb = np.maximum(np.abs(rd // nx - sel.row[:, None]), np.abs(rd % nx - sel.col[:, None]))
    local = np.concatenate([sel.block[:, None]] + [sel.ctx[kind_name(s)] for s in sel.strides], axis=1)
    out["random"] = dict(
        distinct=bool(all(np.unique(r).size == r.size for r in rd)),
        min_chebyshev=int(cheb.min()) if cheb.size else None, required_min_chebyshev=int(min_cheb),
        not_center_or_stride_neighbour=bool(all(not (set(r.tolist()) & set(l.tolist())) for r, l in zip(rd, local))),
        same_split=bool(all(np.all(flat[rd[i]] == SPLIT_CODE[sel.split[i]]) for i in range(len(rd)))))
    out["random_controls_ok"] = bool(out["random"]["distinct"] and out["random"]["not_center_or_stride_neighbour"]
                                     and out["random"]["same_split"] and cheb.size > 0
                                     and int(cheb.min()) >= int(min_cheb))
    out["fb_same_group"] = "by construction: one XY list per center, used for every segment (F and B rows share it)"
    return out


def distance_report(xy: dict, sel: Stage1Selection, pitch_nm: float | None) -> dict:
    """Actual XY distances (nm) center -> context per kind and segment (quantiles; per-slot medians)."""
    out: dict = dict(nominal_pitch_nm=pitch_nm, kinds={})
    for sid, (x, y) in xy.items():
        xf, yf = x.ravel(), y.ravel()
        for k in sel.kinds:
            q = sel.ctx[k]
            d = np.hypot(xf[q] - xf[sel.block][:, None], yf[q] - yf[sel.block][:, None])
            qs = np.quantile(d, [0.0, 0.05, 0.5, 0.95, 1.0])
            ent = out["kinds"].setdefault(k, {})
            ent[sid] = dict(min=float(qs[0]), p05=float(qs[1]), median=float(qs[2]), p95=float(qs[3]),
                            max=float(qs[4]), slot_median=[float(v) for v in np.median(d, axis=0)])
    for k in sel.kinds:
        if k.startswith("S") and pitch_nm:
            s = int(k[1:])
            out["kinds"][k]["nominal_axis_nm"] = float(s * pitch_nm)
            out["kinds"][k]["nominal_diagonal_nm"] = float(s * pitch_nm * np.sqrt(2.0))
    out["note"] = ("stride = storage-grid spacing (not a sample-index spacing); diagonal slots are sqrt(2) "
                   "farther; RAND distances are not matched to any stride")
    return out


def footprint_report(sel: Stage1Selection, n_segments: int) -> dict:
    """Referenced XY positions per arm kind and their reuse across centers (observed-footprint view)."""
    out: dict = dict(kinds={}, note=(
        "An isolated center measurement needs 9K observed samples per segment (center + 8 neighbours) versus K "
        "for the center-only P. When the whole map is already observed with the same K, the context reuses "
        "existing observations (no extra acquisition). No acquisition-speed claim is made."))
    for sp in ("train", "val"):
        i = sel.idx(sp)
        base = np.unique(sel.block[i])
        out["kinds"].setdefault("center_only", {})[sp] = dict(unique_xy=int(base.size), references=int(i.size))
        for k in sel.kinds:
            refs = np.concatenate([sel.block[i], sel.ctx[k][i].ravel()])
            u = np.unique(refs)
            ctx_u = np.unique(sel.ctx[k][i].ravel())
            out["kinds"].setdefault(k, {})[sp] = dict(
                unique_xy=int(u.size), references=int(refs.size), reuse_factor=float(refs.size / max(1, u.size)),
                context_positions_that_are_also_centers=int(np.isin(ctx_u, sel.block[i]).sum()),
                observed_samples_per_center_per_segment="9K")
    out["segments"] = int(n_segments)
    return out


# ---------------------------------------------------------------------------
# manifests
# ---------------------------------------------------------------------------
def write_manifests(sel: Stage1Selection, nx: int, block_size: int, segments, data_dir: Path,
                    xy: dict | None = None) -> None:
    """center_manifest.csv + context_manifest.csv.gz. xy (optional) = read_xy_nm output {segment: (x, y)
    [ny, nx] nm}: adds the actual q XY and center->q distance (nm) per segment to every context row."""
    data_dir.mkdir(parents=True, exist_ok=True)
    segs_xy = [sid for sid in segments if xy is not None and sid in xy]
    sb = split_block_id(sel.row, sel.col, block_size, nx)
    with open(data_dir / "center_manifest.csv", "w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["center_id", "split", "row", "col", "block", "split_block", "group_id", "segments"])
        for i in range(len(sel.block)):
            w.writerow([i, sel.split[i], int(sel.row[i]), int(sel.col[i]), int(sel.block[i]), int(sb[i]),
                        f"{int(sel.row[i])}:{int(sel.col[i])}", "+".join(segments)])
    with gzip.open(data_dir / "context_manifest.csv.gz", "wt", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["center_id", "split", "kind", "stride", "slot", "dy", "dx", "q_row", "q_col", "q_block",
                    "chebyshev", "grid_euclid"]
                   + [f"{c}_{sid}" for sid in segs_xy for c in ("q_x_nm", "q_y_nm", "dist_nm")] + ["segment_rule"])
        flat_xy = {sid: (xy[sid][0].ravel(), xy[sid][1].ravel()) for sid in segs_xy}
        for k in sel.kinds:
            st = int(k[1:]) if k != "RAND" else ""
            q = sel.ctx[k]
            for i in range(len(sel.block)):
                for j in range(q.shape[1]):
                    qr, qc = int(q[i, j] // nx), int(q[i, j] % nx)
                    dy, dx = qr - int(sel.row[i]), qc - int(sel.col[i])
                    geo = []
                    for sid in segs_xy:
                        xf, yf = flat_xy[sid]
                        qb, cb = int(q[i, j]), int(sel.block[i])
                        geo += [f"{xf[qb]:.6g}", f"{yf[qb]:.6g}", f"{np.hypot(xf[qb] - xf[cb], yf[qb] - yf[cb]):.6g}"]
                    w.writerow([i, sel.split[i], k, st, j, dy, dx, qr, qc, int(q[i, j]), max(abs(dy), abs(dx)),
                                f"{np.hypot(dy, dx):.6g}"] + geo + ["same segment as the center row"])


def read_manifests(data_dir: Path, strides) -> Stage1Selection:
    with open(data_dir / "center_manifest.csv", newline="") as fp:
        rows = list(csv.DictReader(fp))
    C = len(rows)
    split = np.array([r["split"] for r in rows]).astype(str)
    row = np.array([int(r["row"]) for r in rows], np.int64)
    col = np.array([int(r["col"]) for r in rows], np.int64)
    block = np.array([int(r["block"]) for r in rows], np.int64)
    kinds = [kind_name(s) for s in strides] + ["RAND"]
    ctx = {k: np.full((C, NSLOT), -1, np.int64) for k in kinds}
    with gzip.open(data_dir / "context_manifest.csv.gz", "rt", newline="") as fp:
        for r in csv.DictReader(fp):
            ctx[r["kind"]][int(r["center_id"]), int(r["slot"])] = int(r["q_block"])
    if any((v < 0).any() for v in ctx.values()):
        raise ValueError("context manifest incomplete")
    return Stage1Selection(split=split, row=row, col=col, block=block, ctx=ctx, strides=[int(s) for s in strides])


# ---------------------------------------------------------------------------
# arrays
# ---------------------------------------------------------------------------
def gather_split(reader: BlockReader, sel: Stage1Selection, segments, split: str, u_idx: np.ndarray) -> dict:
    """x: float64 [S*C, N] full-rate center waveforms (V; loss / metrics only), segment-major rows.
    ctx[kind]: float32 [S*C, 8, |U|] context values (V) at the union observed index set U only."""
    i = sel.idx(split)
    reader.ensure(np.concatenate([sel.block[i]] + [sel.ctx[k][i].ravel() for k in sel.kinds]))
    x = np.concatenate([reader.get(seg, sel.block[i]) for seg in segments]).astype(np.float64)
    ctx = {k: np.concatenate([reader.get(seg, sel.ctx[k][i])[..., u_idx] for seg in segments]).astype(np.float32)
           for k in sel.kinds}
    if not np.isfinite(x).all() or not all(np.isfinite(v).all() for v in ctx.values()):
        raise ValueError(f"{split}: non-finite values in QC-selected inputs (QC / reader inconsistency)")
    return dict(x=x, ctx=ctx, n_groups=int(i.size), n_segments=len(segments))


def save_arrays(arrs: dict, path: Path) -> str:
    """npz (uncompressed) of one split; returns the sha256 of the array contents."""
    flat = {"x": arrs["x"]}
    flat.update({f"ctx_{k}": v for k, v in arrs["ctx"].items()})
    np.savez(path, **flat)
    return arrays_digest(flat)


def arrays_digest(flat: dict) -> str:
    return sha256_array(np.frombuffer("".join(f"{k}:{sha256_array(flat[k])}" for k in sorted(flat)).encode(),
                                      dtype=np.uint8))


def load_arrays(path: Path) -> tuple[dict, str]:
    z = np.load(path)
    flat = {k: z[k] for k in z.files}
    arrs = dict(x=flat["x"], ctx={k[4:]: v for k, v in flat.items() if k.startswith("ctx_")})
    return arrs, arrays_digest(flat)


# ---------------------------------------------------------------------------
# sparse batch boundary
# ---------------------------------------------------------------------------
def sparse_context(ctx_u: torch.Tensor, u_idx: torch.Tensor, m: torch.Tensor, n: int) -> torch.Tensor:
    """ctx_u [B, 8, |U|] (normalized values at U) -> zero-filled [B, 8, N] observed-only contexts.
    m: bool [B, N] (or [N]) shared temporal mask of each row; values outside m are exactly 0 even if
    ctx_u carries NaN there (torch.where, no multiplication)."""
    b, q, _ = ctx_u.shape
    full = torch.zeros((b, q, n), dtype=ctx_u.dtype, device=ctx_u.device)
    full[..., u_idx] = ctx_u
    mm = (m if m.dim() == 2 else m.expand(b, n)).to(torch.bool)
    return torch.where(mm[:, None, :], full, torch.zeros((), dtype=ctx_u.dtype, device=ctx_u.device))


def union_index(masks: dict) -> tuple[np.ndarray, int]:
    """U = indices of the largest-K mask; verifies every mask is a subset (nested)."""
    k_u = max(masks)
    u = masks[k_u]
    for k, m in masks.items():
        if np.any(m & ~u):
            raise ValueError(f"mask K={k} is not a subset of K={k_u}: union storage would leak / lose samples")
    return np.flatnonzero(u).astype(np.int64), int(k_u)


def example_centers(sel: Stage1Selection, n: int, seed: int) -> list[int]:
    """Fixed seeded val center indices (selected at prepare time, before any training)."""
    v = sel.idx("val")
    if v.size == 0:
        return []
    rng = np.random.default_rng(int(seed))
    return sorted(int(i) for i in rng.choice(v, size=min(int(n), v.size), replace=False))


def save_json_small(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=1, default=str))
