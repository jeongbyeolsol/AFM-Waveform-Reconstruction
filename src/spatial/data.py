"""Spatial track data layer: XY geometry, patches, split-before-selection, guarded reads.

Storage grid (verified per file by `geometry_report`, never assumed):
    block b of a segment = raw[b*N:(b+1)*N], row = b // nx, col = b % nx   (shape [ny, nx]).
    A patch member q = p + (dy, dx) is an XY neighbour only after the scalar in_position_x/y
    channels confirm: columns step along one physical axis, rows along the other, no row wrap
    between col nx-1 and col 0 is used (patches never cross the image border), F/B same-index
    offset p99 <= max_fb_offset_pitch.
Patch membership = Chebyshev radius r on the verified storage grid (no padding, no flip).
Offsets: OFFSETS24 = row-major (dy, dx) in [-2, 2]^2 without (0, 0); R1 = exact subset in the
same order (8 offsets).

Split: the full label map of `src.progressive.data.spatial_block_labels` (0 train, 1 val,
2 test, -1 buffer) is reused unchanged; eligible centers additionally require all
(2r+1)^2 positions of the max-radius patch to carry the same non-negative label
(radius-r erosion). F and B share the storage grid and therefore labels/eligibility.

Read guard: `BlockReader` refuses any block whose label is not in `allowed_labels`
(train / val). Test waveforms are never read; test is geometry-only.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np

from src.progressive.data import (SPLITS, Calibration, _scalar_channel, fb_offset_check, find_signal,  # noqa: F401
                                  inspect_nhf, read_free_wave_nm, spatial_block_labels)

SPLIT_CODE = {"train": 0, "val": 1, "test": 2}


class GeometryError(RuntimeError):
    """Storage grid <-> XY relation not verified: stop the real-data analysis (blocker)."""


class TestReadError(RuntimeError):
    """A read request touched a block outside the allowed (train / val) labels."""


def sha256_array(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    h = hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Offsets / patches
# ---------------------------------------------------------------------------
def patch_offsets(radius: int, max_radius: int = 2) -> np.ndarray:
    """int64 [Q, 2] (dy, dx), row-major over the max-radius square, center excluded,
    restricted to Chebyshev <= radius (so radius 1 is an exact ordered subset of radius 2)."""
    if not 1 <= radius <= max_radius:
        raise ValueError(f"radius {radius} outside [1, {max_radius}]")
    out = [(dy, dx) for dy in range(-max_radius, max_radius + 1) for dx in range(-max_radius, max_radius + 1)
           if (dy, dx) != (0, 0) and max(abs(dy), abs(dx)) <= radius]
    return np.asarray(out, dtype=np.int64)


def patch_blocks(rows: np.ndarray, cols: np.ndarray, offsets: np.ndarray, nx: int, ny: int) -> np.ndarray:
    """Storage blocks [C, Q] of real neighbours; raises if any leaves the grid (no wrap, no padding)."""
    rr = np.asarray(rows)[:, None] + offsets[None, :, 0]
    cc = np.asarray(cols)[:, None] + offsets[None, :, 1]
    if (rr < 0).any() or (rr >= ny).any() or (cc < 0).any() or (cc >= nx).any():
        raise ValueError("patch leaves the storage grid (centers must be eligible)")
    return rr * nx + cc


def eligible_center_mask(labels: np.ndarray, radius: int) -> np.ndarray:
    """bool [ny, nx]: the (2r+1)^2 patch is inside the grid and all labels equal and >= 0."""
    ny, nx = labels.shape
    ok = np.zeros_like(labels, dtype=bool)
    if ny <= 2 * radius or nx <= 2 * radius:
        return ok
    core = labels[radius:ny - radius, radius:nx - radius]
    same = core >= 0
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            same &= labels[radius + dy:ny - radius + dy, radius + dx:nx - radius + dx] == core
    ok[radius:ny - radius, radius:nx - radius] = same
    return ok


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
def _q(a: np.ndarray) -> dict:
    a = a[np.isfinite(a)]
    if a.size == 0:
        return dict(n=0)
    qs = np.quantile(a, [0.0, 0.01, 0.05, 0.5, 0.95, 0.99, 1.0])
    return dict(n=int(a.size), min=float(qs[0]), p01=float(qs[1]), p05=float(qs[2]), median=float(qs[3]),
                p95=float(qs[4]), p99=float(qs[5]), max=float(qs[6]))


def read_xy_nm(path: str | Path, info: dict, segments: Sequence[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Scalar in_position_x / y per segment, nm, float64 [ny, nx] (read-only)."""
    nx, ny = info["nx"], info["ny"]
    out = {}
    with h5py.File(path, "r") as f:
        for sid in segments:
            sg = f[info["segments"][sid]["group"]]
            x = _scalar_channel(sg, "in_position_x", "meter (m)", nx * ny).reshape(ny, nx) * 1e9
            y = _scalar_channel(sg, "in_position_y", "meter (m)", nx * ny).reshape(ny, nx) * 1e9
            out[sid] = (x, y)
    return out


def geometry_report(xy: dict, cfg_geom: dict, fb: dict | None) -> dict:
    """Per-segment horizontal (col +1) / vertical (row +1) step statistics in nm, axis consistency,
    row-wrap distance, outliers, F/B pairing; returns flags geometry_ok / fb_pairing_ok."""
    tol = float(cfg_geom["outlier_tolerance"])
    rep: dict = dict(segments={}, criteria=dict(cfg_geom))
    seg_ok = []
    for sid, (x, y) in xy.items():
        ny, nx = x.shape
        s: dict = {}
        steps = {}
        for name, axis in (("horizontal_col", 1), ("vertical_row", 0)):
            dx, dy = np.diff(x, axis=axis), np.diff(y, axis=axis)
            d = np.hypot(dx, dy)
            med = float(np.nanmedian(d))
            mdx, mdy = float(np.nanmedian(dx)), float(np.nanmedian(dy))
            along, cross = (abs(mdx), abs(mdy)) if abs(mdx) >= abs(mdy) else (abs(mdy), abs(mdx))
            out = np.abs(d - med) > tol * med
            steps[name] = (mdx, mdy)
            s[name] = dict(distance_nm=_q(d), dx_nm=_q(dx), dy_nm=_q(dy), median_dx_nm=mdx, median_dy_nm=mdy,
                           physical_axis="x" if abs(mdx) >= abs(mdy) else "y",
                           direction_sign=int(np.sign(mdx if abs(mdx) >= abs(mdy) else mdy)),
                           cross_ratio=cross / along if along > 0 else float("inf"),
                           spread_ratio=_q(d).get("p99", float("nan")) / med if med > 0 else float("inf"),
                           n_outliers=int(out.sum()), outlier_fraction=float(out.mean()),
                           outlier_examples=[dict(row=int(r), col=int(c), distance_nm=float(d[r, c]))
                                             for r, c in np.argwhere(out)[:5]],
                           n_nonfinite=int((~np.isfinite(d)).sum()))
        wrap = np.hypot(x[1:, 0] - x[:-1, -1], y[1:, 0] - y[:-1, -1])
        pitch = min(abs(np.hypot(*steps["horizontal_col"])), abs(np.hypot(*steps["vertical_row"])))
        s["pitch_min_nm"] = float(pitch)
        s["row_wrap_distance_nm"] = _q(wrap)
        s["row_wrap_over_pitch_min"] = float(np.nanmin(wrap) / pitch) if pitch > 0 else float("nan")
        s["corners_nm"] = {k: [float(x[r, c]), float(y[r, c])] for k, (r, c) in
                           dict(r0c0=(0, 0), r0cL=(0, nx - 1), rLc0=(ny - 1, 0), rLcL=(ny - 1, nx - 1)).items()}
        s["examples_center_256_256"] = ([[float(x[r, c]), float(y[r, c])] for r, c in
                                         ((ny // 2, nx // 2), (ny // 2, nx // 2 + 1), (ny // 2 + 1, nx // 2))]
                                        if ny > 2 and nx > 2 else [])
        h, v = s["horizontal_col"], s["vertical_row"]
        s["checks"] = dict(
            orthogonal_axes=h["physical_axis"] != v["physical_axis"],
            horizontal_consistent=h["cross_ratio"] <= cfg_geom["max_axis_cross_ratio"]
            and h["spread_ratio"] <= cfg_geom["max_spread_ratio"],
            vertical_consistent=v["cross_ratio"] <= cfg_geom["max_axis_cross_ratio"]
            and v["spread_ratio"] <= cfg_geom["max_spread_ratio"],
            outliers_small=max(h["outlier_fraction"], v["outlier_fraction"]) < cfg_geom["max_outlier_fraction"],
            no_row_wrap_adjacency=s["row_wrap_over_pitch_min"] > cfg_geom["min_wrap_ratio"],
            finite=h["n_nonfinite"] == 0 and v["n_nonfinite"] == 0)
        s["ok"] = all(s["checks"].values())
        seg_ok.append(s["ok"])
        rep["segments"][sid] = s
    sids = list(xy)
    if len(sids) > 1:
        a, b = (rep["segments"][k] for k in sids[:2])
        rep["segments_same_axes"] = all(a[k]["physical_axis"] == b[k]["physical_axis"]
                                        and a[k]["direction_sign"] == b[k]["direction_sign"]
                                        for k in ("horizontal_col", "vertical_row"))
    else:
        rep["segments_same_axes"] = True
    rep["fb_offset"] = fb
    rep["fb_pairing_ok"] = (len(sids) < 2) or bool(fb and fb.get("available")
                                                   and fb["p99_pitch"] <= cfg_geom["max_fb_offset_pitch"])
    rep["geometry_ok"] = bool(all(seg_ok) and rep["segments_same_axes"])
    return rep


def offset_distance_nm(xy: dict, offsets: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> dict:
    """Median actual XY distance (nm) per offset over the given centers, per segment."""
    out = {}
    for sid, (x, y) in xy.items():
        d = np.hypot(x[rows[:, None] + offsets[None, :, 0], cols[:, None] + offsets[None, :, 1]] - x[rows, cols][:, None],
                     y[rows[:, None] + offsets[None, :, 0], cols[:, None] + offsets[None, :, 1]] - y[rows, cols][:, None])
        out[sid] = np.median(d, axis=0)
    return out


# ---------------------------------------------------------------------------
# Guarded, bounded, deduplicated reader
# ---------------------------------------------------------------------------
class BlockReader:
    """Read calibrated waveforms (float32 V) of storage blocks for all segments of one file.

    - read-only h5py; blocks deduplicated, sorted, merged into consecutive slabs
      (<= slab_blocks per request); results cached (bounded by what is requested).
    - every requested block must carry an allowed label (else TestReadError, before any I/O).
    - raw samples outside signal_minmax / non-finite are never clipped: the block is marked
      invalid in that segment (values stored as NaN); `valid_xy` = valid in all segments.
    """

    def __init__(self, path: str | Path, info: dict, segments: Sequence[str], labels: np.ndarray,
                 allowed_labels: Sequence[int] = (0, 1), slab_blocks: int = 4096, oor_policy: str = "drop_position"):
        self.path = Path(path)
        self.info = info
        self.segments = list(segments)
        self.n = int(info["n_samples"])
        self.labels_flat = np.asarray(labels).ravel()
        self.allowed = np.asarray(sorted(set(int(a) for a in allowed_labels)))
        self.slab = int(slab_blocks)
        self.oor_policy = oor_policy
        self.lut = np.full(self.labels_flat.size, -1, dtype=np.int64)   # block -> cache row (-1: not loaded)
        self.n_rows = 0
        self._buf = {s: np.zeros((0, self.n), np.float32) for s in self.segments}   # amortised growth
        self._vbuf = {s: np.zeros(0, bool) for s in self.segments}
        self.stats = dict(requests=0, h5_reads=0, blocks_read=0, refused_requests=0)
        self._f = h5py.File(self.path, "r")
        self._ds = {s: self._f[info["segments"][s]["dataset"]] for s in self.segments}
        self._cal = {s: Calibration.from_dataset(self._ds[s]) for s in self.segments}

    def close(self) -> None:
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def check_allowed(self, blocks: np.ndarray) -> None:
        lab = self.labels_flat[np.asarray(blocks, dtype=np.int64)]
        bad = ~np.isin(lab, self.allowed)
        if bad.any():
            self.stats["refused_requests"] += 1
            raise TestReadError(f"refused read of {int(bad.sum())} block(s) with labels "
                                f"{sorted(set(lab[bad].tolist()))} (allowed {self.allowed.tolist()})")

    def ensure(self, blocks) -> None:
        blocks = np.unique(np.asarray(blocks, dtype=np.int64).ravel())
        self.stats["requests"] += 1
        self.check_allowed(blocks)
        new = blocks[self.lut[blocks] < 0]
        if new.size == 0:
            return
        runs = np.split(new, np.flatnonzero(np.diff(new) != 1) + 1)
        n = self.n
        for sid in self.segments:
            ds, cal = self._ds[sid], self._cal[sid]
            parts, vparts = [], []
            for run in runs:
                for s0 in range(0, len(run), self.slab):
                    r = run[s0:s0 + self.slab]
                    raw = ds[int(r[0]) * n:(int(r[-1]) + 1) * n].reshape(len(r), n)
                    self.stats["h5_reads"] += 1
                    ok = cal.valid(raw)
                    vrow = ok.all(axis=1)
                    if not vrow.all() and self.oor_policy == "error":
                        raise ValueError(f"{sid}: {int((~vrow).sum())} blocks with out-of-range/non-finite samples")
                    v = raw.astype(np.float64) * cal.slope + cal.offset
                    v[~vrow] = np.nan
                    parts.append(v.astype(np.float32))
                    vparts.append(vrow)
            need = self.n_rows + new.size
            if need > self._buf[sid].shape[0]:
                cap = max(need, 2 * self._buf[sid].shape[0], 1024)
                nb = np.empty((cap, n), np.float32)
                nb[:self.n_rows] = self._buf[sid][:self.n_rows]
                vb = np.zeros(cap, bool)
                vb[:self.n_rows] = self._vbuf[sid][:self.n_rows]
                self._buf[sid], self._vbuf[sid] = nb, vb
            self._buf[sid][self.n_rows:need] = np.concatenate(parts)
            self._vbuf[sid][self.n_rows:need] = np.concatenate(vparts)
        self.lut[new] = self.n_rows + np.arange(new.size)
        self.n_rows += int(new.size)
        self.stats["blocks_read"] += int(new.size)

    def _consolidate(self) -> dict:
        return {sid: (self._buf[sid][:self.n_rows], self._vbuf[sid][:self.n_rows]) for sid in self.segments}

    def _rows(self, blocks) -> np.ndarray:
        r = self.lut[np.asarray(blocks, dtype=np.int64)]
        if (r < 0).any():
            raise KeyError("block not loaded; call ensure() first")
        return r

    def get(self, sid: str, blocks) -> np.ndarray:
        """float32 [..., N] calibrated V (NaN rows = invalid)."""
        arr, _ = self._consolidate()[sid]
        b = np.asarray(blocks, dtype=np.int64)
        return arr[self._rows(b.ravel())].reshape(*b.shape, self.n)

    def valid_xy(self, blocks) -> np.ndarray:
        b = np.asarray(blocks, dtype=np.int64)
        arrs = self._consolidate()
        r = self._rows(b.ravel())
        ok = np.ones(r.shape, dtype=bool)
        for sid in self.segments:
            ok &= arrs[sid][1][r]
        return ok.reshape(b.shape)

    @property
    def cache_bytes(self) -> int:
        return int(sum(self._buf[s].nbytes + self._vbuf[s].nbytes for s in self.segments))   # allocated capacity


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------
@dataclass
class Selection:
    """Centers and contexts. Arrays indexed by center order (train first, then val; canonical (row, col))."""
    split: np.ndarray                  # str [C]
    row: np.ndarray                    # int64 [C]
    col: np.ndarray                    # int64 [C]
    block: np.ndarray                  # int64 [C]
    local_blocks: np.ndarray           # int64 [C, 24] (row-major OFFSETS24)
    random_blocks: np.ndarray          # int64 [C, 24] (slot j = random control of offset slot j)
    offsets: np.ndarray                # int64 [24, 2]
    report: dict = field(default_factory=dict)

    def idx(self, split: str) -> np.ndarray:
        return np.flatnonzero(self.split == split)

    @property
    def group_id(self) -> np.ndarray:
        return np.char.add(np.char.add(self.row.astype(str), ":"), self.col.astype(str))


def select_centers(labels: np.ndarray, nx: int, ny: int, targets: dict[str, int], reader: BlockReader,
                   center_seed: int, max_radius: int = 2) -> tuple[dict, dict]:
    """Per split: seeded permutation of the eligible pool, accept candidates in that order whose
    full max-radius patch is valid (raw QC, all segments) until the target count; canonical sort.
    QC uses only raw validity (offline dataset curation), never reconstruction errors."""
    offs = patch_offsets(max_radius, max_radius)
    elig = eligible_center_mask(labels, max_radius)
    rng = np.random.default_rng(center_seed)
    chosen, rep = {}, dict(eligible_pool={}, selected={}, rejected_qc={}, targets=dict(targets), shortfall={})
    for s in ("train", "val"):
        pool = np.flatnonzero((elig & (labels == SPLIT_CODE[s])).ravel())
        rep["eligible_pool"][s] = int(pool.size)
        order = pool[rng.permutation(pool.size)]
        acc, rej, pos = [], [], 0
        target = int(targets[s])
        while len(acc) < target and pos < order.size:
            batch = order[pos:pos + (target - len(acc))]
            pos += batch.size
            pb = np.concatenate([batch[:, None], patch_blocks(batch // nx, batch % nx, offs, nx, ny)], axis=1)
            reader.ensure(pb)
            ok = reader.valid_xy(pb).all(axis=1)
            acc.extend(batch[ok].tolist())
            rej.extend(batch[~ok].tolist())
        chosen[s] = np.sort(np.asarray(acc, dtype=np.int64))
        rep["selected"][s] = int(len(acc))
        rep["rejected_qc"][s] = dict(count=len(rej), blocks=sorted(rej)[:50],
                                     reason="invalid raw sample (out of signal_minmax / non-finite) in a patch position")
        rep["shortfall"][s] = max(0, target - len(acc))
    test_pool = np.flatnonzero((elig & (labels == SPLIT_CODE["test"])).ravel())
    rep["eligible_pool"]["test"] = int(test_pool.size)
    rep["test_geometry_only"] = dict(n_eligible=int(test_pool.size), sha256=sha256_array(test_pool),
                                     note="test centers are a geometry-only reservation; no test values are read")
    return chosen, rep


def assign_random_controls(centers: dict, labels: np.ndarray, nx: int, ny: int, reader: BlockReader, seed: int,
                           n_slots: int, min_cheb: int, n_candidates: int) -> tuple[dict, dict]:
    """For each center (canonical order, train then val): n_slots distinct same-split positions with
    Chebyshev distance >= min_cheb (so never the center or its 5x5 patch), valid in all segments,
    drawn from a seeded candidate list (first valid ones in order). Same XY list for F and B."""
    rng = np.random.default_rng(seed)
    out, rep = {}, dict(seed=seed, min_chebyshev=min_cheb, candidates_per_center=n_candidates, invalid_replaced=0,
                        relaxed_distance=0)
    flat = labels.ravel()
    for s in ("train", "val"):
        pool = np.flatnonzero(flat == SPLIT_CODE[s])
        res = np.zeros((len(centers[s]), n_slots), dtype=np.int64)
        for i, c in enumerate(centers[s]):
            cand = pool[rng.choice(pool.size, size=min(n_candidates, pool.size), replace=False)]
            cheb = np.maximum(np.abs(cand // nx - c // nx), np.abs(cand % nx - c % nx))
            far = cand[cheb >= min_cheb]
            if far.size < n_slots:
                raise ValueError(f"center {c}: only {far.size} random candidates at Chebyshev >= {min_cheb}")
            good, pos = [], 0
            while len(good) < n_slots:                    # read only what is needed, in candidate order
                take = far[pos:pos + (n_slots - len(good))]
                if take.size == 0:
                    raise ValueError(f"center {c}: fewer than {n_slots} valid random candidates")
                pos += take.size
                reader.ensure(take)
                ok = reader.valid_xy(take)
                rep["invalid_replaced"] += int((~ok).sum())
                good.extend(take[ok].tolist())
            res[i] = np.asarray(good[:n_slots], dtype=np.int64)
        out[s] = res
    return out, rep


def build_selection(labels, nx, ny, centers, randoms, max_radius: int = 2, sel_report=None) -> Selection:
    offs = patch_offsets(max_radius, max_radius)
    sp, bl, rd = [], [], []
    for s in ("train", "val"):
        sp.append(np.full(len(centers[s]), s))
        bl.append(centers[s])
        rd.append(randoms[s])
    block = np.concatenate(bl).astype(np.int64)
    row, col = block // nx, block % nx
    return Selection(split=np.concatenate(sp).astype(str), row=row, col=col, block=block,
                     local_blocks=patch_blocks(row, col, offs, nx, ny), random_blocks=np.concatenate(rd),
                     offsets=offs, report=sel_report or {})


def split_context_checks(sel: Selection, labels: np.ndarray, nx: int, max_radius: int = 2) -> dict:
    """Pairwise-disjoint XY sets (centers + local + random contexts) between splits, label purity,
    same-segment by construction (F and B use the same XY lists), test-reserved geometry disjoint."""
    flat = labels.ravel()
    sets, purity = {}, {}
    for s in ("train", "val"):
        i = sel.idx(s)
        allb = np.concatenate([sel.block[i], sel.local_blocks[i].ravel(), sel.random_blocks[i].ravel()])
        sets[s] = set(np.unique(allb).tolist())
        purity[s] = bool(np.all(flat[allb] == SPLIT_CODE[s]))
    elig = eligible_center_mask(labels, max_radius)
    test_centers = np.flatnonzero((elig & (labels == SPLIT_CODE["test"])).ravel())
    test_set = set()
    if test_centers.size:
        offs = patch_offsets(max_radius, max_radius)
        ny = labels.shape[0]
        tb = patch_blocks(test_centers // nx, test_centers % nx, offs, nx, ny)
        test_set = set(np.unique(np.concatenate([test_centers, tb.ravel()])).tolist())
    inter = dict(train_val=len(sets["train"] & sets["val"]), train_test=len(sets["train"] & test_set),
                 val_test=len(sets["val"] & test_set))
    uniq_local = all(len(set(r.tolist())) == r.size for r in sel.local_blocks)
    uniq_rand = all(len(set(r.tolist())) == r.size for r in sel.random_blocks)
    cheb = np.maximum(np.abs(sel.random_blocks // nx - sel.row[:, None]), np.abs(sel.random_blocks % nx - sel.col[:, None]))
    return dict(n_positions={s: len(v) for s, v in sets.items()}, intersections=inter, label_purity=purity,
                test_reserved_positions=len(test_set),
                split_context_disjoint=all(v == 0 for v in inter.values()) and all(purity.values()),
                local_unique=uniq_local, random_unique=uniq_rand,
                random_min_chebyshev=int(cheb.min()) if cheb.size else None,
                random_not_local=bool(all(not (set(r.tolist()) & (set(l.tolist()) | {int(c)}))
                                          for r, l, c in zip(sel.random_blocks, sel.local_blocks, sel.block))))
