"""Track-local data adapter (the shared src/data.py is an empty placeholder).

Access / calibration
--------------------
- NHF (HDF5) files are opened read-only with h5py; waveforms are read one
  storage block at a time (never the full 160M-element dataset).
- Calibration is per file and per dataset: raw integer range `signal_minmax`
  maps linearly onto [`signal_calibration_min`, `signal_calibration_max`] in
  `signal_calibration_unit`. Same definition as `mapping()` in
  datasets/scripts/07_waveform_decomposition.py.
- Raw samples outside `signal_minmax` (e.g. int16 -32768) and non-finite values
  are never clipped: the whole position (all segments) is dropped and counted
  (`out_of_range: drop_position`) or an error is raised (`error`).
- No baseline subtraction, no force conversion.

Layout assumptions (checked per file, recorded in data_inspection.json)
-----------------------------------------------------------------------
- Segment `fast_in_deflection_16bit` is 1-D with size nx*ny*N, block i =
  raw[i*N:(i+1)*N]; nx, ny from `rect_axis_size`; storage grid (ny, nx),
  row = i // nx, col = i % nx (as in step 08). This fast-block <-> scalar
  position correspondence is a structural assumption, not verified acquisition
  timing.
- Forward/backward blocks with the same storage index are treated as the same
  location ONLY after `fb_offset_check` (scalar in_position_x/y) passes.

Output convention
-----------------
WaveformSet.x : float32 [M, N] in volts (V). One row per (file, segment, block).
All waveforms of one position share `group` and therefore one split.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np

SIGNAL_ID = "fast_in_deflection_16bit"
SEGMENT_IDS = ("scan_forward", "scan_backward")
SPLITS = ("train", "val", "test")


def text(x) -> str:
    return x.decode("utf-8", errors="replace") if isinstance(x, (bytes, np.bytes_)) else str(x)


def find_signal(group: h5py.Group, key: str, value: str) -> h5py.Dataset:
    matches = [d for d in group.values() if isinstance(d, h5py.Dataset) and text(d.attrs.get(key, "")) == value]
    if len(matches) != 1:
        raise ValueError(f"{group.name}: expected exactly one dataset with {key}={value!r}, found {len(matches)}")
    return matches[0]


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Calibration:
    raw_lo: float
    raw_hi: float
    phys_lo: float
    phys_hi: float
    unit: str

    @property
    def slope(self) -> float:
        return (self.phys_hi - self.phys_lo) / (self.raw_hi - self.raw_lo)

    @property
    def offset(self) -> float:
        return self.phys_lo - self.raw_lo * self.slope

    @classmethod
    def from_dataset(cls, ds: h5py.Dataset, expected_unit: str | None = None) -> "Calibration":
        a = ds.attrs
        unit = text(a.get("signal_calibration_unit", ""))
        if expected_unit is not None and unit != expected_unit:
            raise ValueError(f"{ds.name}: calibration unit {unit!r} != expected {expected_unit!r}")
        raw = np.asarray(a["signal_minmax"], dtype=np.float64).ravel()
        phy = np.array([a["signal_calibration_min"], a["signal_calibration_max"]], dtype=np.float64).ravel()
        if raw.size != 2 or phy.size != 2 or not np.isfinite(raw).all() or not np.isfinite(phy).all() \
                or raw[1] <= raw[0] or phy[1] <= phy[0]:
            raise ValueError(f"{ds.name}: invalid calibration range raw={raw}, phys={phy}")
        return cls(float(raw[0]), float(raw[1]), float(phy[0]), float(phy[1]), unit)

    def valid(self, raw: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw, dtype=np.float64)
        return np.isfinite(raw) & (raw >= self.raw_lo) & (raw <= self.raw_hi)

    def apply(self, raw: np.ndarray) -> np.ndarray:
        """float64 physical values; raises on any out-of-range / non-finite sample."""
        raw = np.asarray(raw, dtype=np.float64)
        if not self.valid(raw).all():
            raise ValueError("non-finite or out-of-range raw sample; inspect sentinel semantics")
        return raw * self.slope + self.offset

    def to_dict(self) -> dict:
        return dict(raw_lo=self.raw_lo, raw_hi=self.raw_hi, phys_lo=self.phys_lo, phys_hi=self.phys_hi,
                    unit=self.unit, slope=self.slope, offset=self.offset)


# ---------------------------------------------------------------------------
# Inspection
# ---------------------------------------------------------------------------
def _scan_segments(g: h5py.Group, segment_ids: Sequence[str]) -> dict[str, h5py.Group]:
    out = {}
    for obj in g.values():
        if isinstance(obj, h5py.Group):
            sid = text(obj.attrs.get("segment_id", ""))
            if sid in segment_ids:
                if sid in out:
                    raise ValueError(f"duplicate segment {sid}")
                out[sid] = obj
    return out


def inspect_nhf(path: str | Path, signal_id: str = SIGNAL_ID,
                segment_ids: Sequence[str] = SEGMENT_IDS) -> dict:
    """Read-only structural / calibration inspection of one NHF file (JSON-able dict)."""
    path = Path(path)
    info: dict = dict(path=str(path.resolve()), name=path.name, stem=path.stem, signal_id=signal_id,
                      warnings=[], segments={})
    with h5py.File(path, "r") as f:
        if "group_0000" not in f:
            raise ValueError(f"{path.name}: no group_0000")
        g = f["group_0000"]
        sens = float(g.attrs["spm_probe_calibration_deflection_sensitivity"])
        if not math.isfinite(sens) or sens <= 0:
            raise ValueError(f"{path.name}: invalid deflection sensitivity {sens}")
        info["deflection_sensitivity_m_per_V"] = sens
        info["deflection_sensitivity_nm_per_V"] = sens * 1e9
        for key, name in (("spm_probe_calibration_spring_constant", "spring_constant_N_per_m"),
                          ("wavemode_frequency", "wavemode_frequency_Hz")):
            v = g.attrs.get(key)
            info[name] = None if v is None else float(np.asarray(v).ravel()[0])
        try:
            fw = find_signal(g, "signal_id", "wavemode_free_wave")
            cal = Calibration.from_dataset(fw, "meter (m)")
            info["free_wave"] = dict(dataset=fw.name, length=int(fw.size), dtype=str(fw.dtype),
                                     calibration=cal.to_dict())
        except (KeyError, ValueError) as e:
            info["free_wave"] = None
            info["warnings"].append(f"free wave unavailable: {e}")
        segs = _scan_segments(g, segment_ids)
        if not segs:
            raise ValueError(f"{path.name}: none of the segments {segment_ids} found")
        for sid, sg in segs.items():
            ds = find_signal(sg, "signal_id", signal_id)
            dims = np.asarray(sg.attrs["rect_axis_size"], dtype=np.int64).ravel()
            if dims.size != 2 or np.any(dims <= 0):
                raise ValueError(f"{sg.name}: invalid rect_axis_size {dims}")
            nx, ny = int(dims[0]), int(dims[1])
            count = nx * ny
            if ds.ndim != 1 or ds.size % count != 0:
                raise ValueError(f"{ds.name}: size {ds.size} not divisible into {count} blocks")
            n = ds.size // count
            cal = Calibration.from_dataset(ds)
            if ds.chunks != (n,):
                info["warnings"].append(f"{sid}: chunks {ds.chunks} differ from block length {n}")
            info["segments"][sid] = dict(
                group=sg.name, segment_name=text(sg.attrs.get("segment_name", "")), dataset=ds.name,
                shape=list(ds.shape), dtype=str(ds.dtype), chunks=list(ds.chunks) if ds.chunks else None,
                nx=nx, ny=ny, n_positions=count, n_samples=int(n), calibration=cal.to_dict(),
                signal_name=text(ds.attrs.get("signal_name", "")))
    ns = {s["n_samples"] for s in info["segments"].values()}
    grids = {(s["nx"], s["ny"]) for s in info["segments"].values()}
    if len(ns) != 1 or len(grids) != 1:
        raise ValueError(f"{path.name}: segments disagree on N {ns} or grid {grids}")
    info["n_samples"] = ns.pop()
    info["nx"], info["ny"] = grids.pop()
    if info["free_wave"] is not None and info["free_wave"]["length"] != info["n_samples"]:
        info["warnings"].append("free wave length differs from waveform length; feature metrics N/A")
    return info


def read_free_wave_nm(path: str | Path, info: dict) -> np.ndarray | None:
    """Free Wave reference in (deflection-equivalent) nm, float64 [N]; None if unusable."""
    fwi = info.get("free_wave")
    if fwi is None or fwi["length"] != info["n_samples"]:
        return None
    with h5py.File(path, "r") as f:
        ds = f[fwi["dataset"]]
        cal = Calibration.from_dataset(ds, "meter (m)")
        return cal.apply(ds[()]) * 1e9


def _scalar_channel(sg: h5py.Group, signal_id: str, unit: str, count: int) -> np.ndarray:
    ds = find_signal(sg, "signal_id", signal_id)
    if ds.shape != (count,):
        raise ValueError(f"{ds.name}: shape {ds.shape} != ({count},)")
    raw = ds[:]
    if np.issubdtype(ds.dtype, np.integer):
        cal = Calibration.from_dataset(ds, unit)
        out = raw.astype(np.float64) * cal.slope + cal.offset
        out[~cal.valid(raw)] = np.nan
        return out
    if text(ds.attrs.get("signal_unit", "")) != unit:
        raise ValueError(f"{ds.name}: float signal unit is not {unit}")
    return raw.astype(np.float64)


def fb_offset_check(path: str | Path, info: dict) -> dict:
    """Distance between forward and backward scalar XY positions at the SAME storage index.

    Returns stats in um and in units of the grid pitch (min of median row/column
    neighbor distance of the forward scan). Descriptive check, no registration.
    """
    segs = info["segments"]
    if not all(s in segs for s in SEGMENT_IDS):
        return dict(available=False, reason="forward/backward pair not both present")
    nx, ny = info["nx"], info["ny"]
    count = nx * ny
    try:
        with h5py.File(path, "r") as f:
            xy = {}
            for sid in SEGMENT_IDS:
                sg = f[segs[sid]["group"]]
                xy[sid] = (_scalar_channel(sg, "in_position_x", "meter (m)", count) * 1e6,
                           _scalar_channel(sg, "in_position_y", "meter (m)", count) * 1e6)
    except (KeyError, ValueError) as e:
        return dict(available=False, reason=str(e))
    xf, yf = (a.reshape(ny, nx) for a in xy["scan_forward"])
    xb, yb = (a.reshape(ny, nx) for a in xy["scan_backward"])
    pitches = []
    for axis in (0, 1):
        d = np.hypot(np.diff(xf, axis=axis), np.diff(yf, axis=axis))
        d = d[np.isfinite(d) & (d > 0)]
        if d.size:
            pitches.append(float(np.median(d)))
    if not pitches:
        return dict(available=False, reason="could not determine grid pitch")
    pitch = min(pitches)
    dist = np.hypot(xf - xb, yf - yb)
    dist = dist[np.isfinite(dist)]
    return dict(available=True, pitch_um=pitch, n=int(dist.size),
                median_um=float(np.median(dist)), p99_um=float(np.quantile(dist, 0.99)),
                max_um=float(dist.max()), p99_pitch=float(np.quantile(dist, 0.99) / pitch),
                fraction_within_one_pitch=float(np.mean(dist <= pitch)))


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------
def spatial_block_labels(ny: int, nx: int, block: int, fractions: Sequence[float], buffer: int,
                         seed: int) -> tuple[np.ndarray, list[dict]]:
    """Label map int8 [ny, nx]: 0 train, 1 val, 2 test, -1 buffer (excluded).

    Blocks of block x block storage positions are randomly (seeded) assigned to
    splits by count = round(fraction * n_blocks) (train, val; test = rest). A
    position is a buffer position if any position within Chebyshev distance
    `buffer` (storage-grid units) belongs to a different split.
    """
    fr = np.asarray(fractions, dtype=np.float64)
    if fr.shape != (3,) or np.any(fr < 0) or not np.isclose(fr.sum(), 1.0):
        raise ValueError(f"fractions must be 3 non-negative values summing to 1, got {fractions}")
    by, bx = math.ceil(ny / block), math.ceil(nx / block)
    nb = by * bx
    n_train = int(round(fr[0] * nb))
    n_val = int(round(fr[1] * nb))
    if fr[1] > 0:
        n_val = max(n_val, 1)
    if fr[2] > 0:
        n_train = min(n_train, nb - n_val - 1)
    if n_train < 1 or n_train + n_val > nb:
        raise ValueError(f"cannot split {nb} blocks with fractions {fractions}")
    perm = np.random.default_rng(seed).permutation(nb)
    block_split = np.empty(nb, dtype=np.int8)
    block_split[perm[:n_train]] = 0
    block_split[perm[n_train:n_train + n_val]] = 1
    block_split[perm[n_train + n_val:]] = 2
    rows = np.arange(ny) // block
    cols = np.arange(nx) // block
    labels = block_split[(rows[:, None] * bx + cols[None, :])].astype(np.int8)
    out = labels.copy()
    if buffer > 0:
        pad = np.pad(labels, buffer, mode="edge")
        for dy in range(-buffer, buffer + 1):
            for dx in range(-buffer, buffer + 1):
                nb_lab = pad[buffer + dy: buffer + dy + ny, buffer + dx: buffer + dx + nx]
                out[nb_lab != labels] = -1
    blocks = [dict(block_row=int(b // bx), block_col=int(b % bx), split=SPLITS[int(block_split[b])])
              for b in range(nb)]
    return out, blocks


# ---------------------------------------------------------------------------
# Waveform container
# ---------------------------------------------------------------------------
@dataclass
class WaveformSet:
    x: np.ndarray                 # float32 [M, N], unit `unit`
    split: np.ndarray             # str [M]
    file: np.ndarray              # str [M] file stem
    segment: np.ndarray           # str [M]
    block: np.ndarray             # int64 [M] storage block index
    row: np.ndarray               # int64 [M]
    col: np.ndarray               # int64 [M]
    file_meta: dict = field(default_factory=dict)   # stem -> {sensitivity_m_per_V, free_wave_nm, ...}
    unit: str = "V"
    report: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.x.shape[1])

    @property
    def group(self) -> np.ndarray:
        return np.char.add(np.char.add(self.file.astype(str), ":"),
                           np.char.add(np.char.add(self.row.astype(str), ":"), self.col.astype(str)))

    def idx(self, split: str) -> np.ndarray:
        return np.flatnonzero(self.split == split)

    def counts(self) -> dict:
        g = self.group
        return {s: dict(waveforms=int((self.split == s).sum()), positions=int(np.unique(g[self.split == s]).size))
                for s in SPLITS}

    def manifest_rows(self) -> list[dict]:
        g = self.group
        return [dict(index=i, split=str(self.split[i]), file=str(self.file[i]), segment=str(self.segment[i]),
                     block=int(self.block[i]), row=int(self.row[i]), col=int(self.col[i]), group=str(g[i]))
                for i in range(len(self.split))]


def check_split_integrity(ws: WaveformSet) -> dict:
    """Leakage checks: every group in exactly one split; F/B of a position together."""
    g = ws.group
    per_group: dict[str, set] = {}
    for gi, s in zip(g, ws.split):
        per_group.setdefault(gi, set()).add(str(s))
    multi = [k for k, v in per_group.items() if len(v) > 1]
    if multi:
        raise AssertionError(f"{len(multi)} position groups appear in more than one split, e.g. {multi[:3]}")
    return dict(groups=len(per_group), groups_in_multiple_splits=0, counts=ws.counts())


# ---------------------------------------------------------------------------
# NHF loading
# ---------------------------------------------------------------------------
def _read_blocks(ds: h5py.Dataset, blocks: np.ndarray, n: int, desc: str = "read") -> np.ndarray:
    from .utils import progress

    out = np.empty((len(blocks), n), dtype=ds.dtype)
    for j, b in enumerate(progress(blocks, desc=desc, unit="wf", leave=False)):
        out[j] = ds[int(b) * n:(int(b) + 1) * n]
    return out


def _alloc(max_waveforms: int, fractions: Sequence[float], n_segments: int) -> dict[str, int]:
    return {s: int(math.floor(max_waveforms * float(f) / n_segments)) for s, f in zip(SPLITS, fractions)}


def load_nhf_waveforms(cfg_data: dict, seed: int, logger=None) -> WaveformSet:
    """Inspect files, decide split (before any statistics), read the selected subset."""
    log = logger.info if logger else (lambda *a, **k: None)
    root = Path(cfg_data["root"])
    split_cfg = cfg_data["split"]
    mode = split_cfg.get("mode", "spatial_block")
    segments = list(cfg_data.get("segments", SEGMENT_IDS))
    signal_id = cfg_data.get("signal_id", SIGNAL_ID)
    fractions = split_cfg.get("fractions", [0.7, 0.15, 0.15])
    oor_policy = cfg_data.get("out_of_range", "drop_position")

    if mode == "spatial_block":
        files = list(cfg_data["files"])
        file_split = None
    elif mode == "file":
        fs = split_cfg["files"]
        file_split = {}
        for s in SPLITS:
            for name in fs.get(s, []) or []:
                if name in file_split:
                    raise ValueError(f"file {name} assigned to more than one split")
                file_split[name] = s
        files = list(file_split)
        if not all(fs.get(s) for s in SPLITS):
            raise ValueError("file split requires non-empty train/val/test file lists")
    else:
        raise ValueError(f"unknown split mode {mode!r}")
    if not files:
        raise ValueError("no input files configured")

    infos, fb = {}, {}
    for name in files:
        p = root / name
        if not p.is_file():
            raise FileNotFoundError(f"NHF file not found: {p}")
        info = inspect_nhf(p, signal_id, segments)
        missing = [s for s in segments if s not in info["segments"]]
        if missing:
            raise ValueError(f"{name}: missing segments {missing}")
        infos[name] = info
        if len(segments) > 1:
            fb[name] = fb_offset_check(p, info)
            lim = float(split_cfg.get("max_fb_offset_pitch", 2.0))
            if not fb[name].get("available") or fb[name]["p99_pitch"] > lim:
                raise ValueError(
                    f"{name}: forward/backward same-index correspondence not verified ({fb[name]}); "
                    f"use segments: [scan_forward] or adjust split.max_fb_offset_pitch")
        log(f"inspected {name}: N={info['n_samples']} grid={info['ny']}x{info['nx']} "
            f"sens={info['deflection_sensitivity_nm_per_V']:.5g} nm/V fb={fb.get(name)}")
    ns = {i["n_samples"] for i in infos.values()}
    if len(ns) != 1:
        raise ValueError(f"files have different waveform lengths {ns}; not supported in v0.1")

    # ---- split decided before reading any waveform values ----
    rng = np.random.default_rng(seed)
    cap = _alloc(int(cfg_data["max_waveforms"]), fractions, len(segments))
    pools: dict[str, list[tuple[int, np.ndarray]]] = {s: [] for s in SPLITS}
    label_maps = {}
    for fi, name in enumerate(files):
        info = infos[name]
        if mode == "spatial_block":
            labels, blocks = spatial_block_labels(info["ny"], info["nx"], int(split_cfg["block_size"]), fractions,
                                                  int(split_cfg.get("buffer", 0)), seed)
            label_maps[name] = dict(blocks=blocks,
                                    positions={s: int((labels == j).sum()) for j, s in enumerate(SPLITS)},
                                    buffer_positions=int((labels == -1).sum()))
            flat = labels.ravel()
            for j, s in enumerate(SPLITS):
                pools[s].append((fi, np.flatnonzero(flat == j)))
        else:
            pools[file_split[name]].append((fi, np.arange(info["nx"] * info["ny"])))
    chosen: dict[int, dict[str, np.ndarray]] = {fi: {} for fi in range(len(files))}
    for s in SPLITS:
        cand = np.concatenate([np.stack([np.full(len(p), fi), p], 1) for fi, p in pools[s]]) \
            if pools[s] else np.zeros((0, 2), dtype=np.int64)
        k = min(cap[s], len(cand))
        pick = cand[np.sort(rng.choice(len(cand), size=k, replace=False))] if k > 0 else cand[:0]
        for fi in range(len(files)):
            chosen[fi][s] = np.sort(pick[pick[:, 0] == fi, 1]).astype(np.int64)

    xs, sp, fl, sg, bl, rw, cl = [], [], [], [], [], [], []
    dropped = {}
    file_meta = {}
    for fi, name in enumerate(files):
        info = infos[name]
        n, nx = info["n_samples"], info["nx"]
        p = root / name
        all_blocks = np.concatenate([chosen[fi][s] for s in SPLITS])
        all_split = np.concatenate([np.full(len(chosen[fi][s]), s) for s in SPLITS])
        order = np.argsort(all_blocks)
        all_blocks, all_split = all_blocks[order], all_split[order]
        per_seg = {}
        valid = np.ones(len(all_blocks), dtype=bool)
        with h5py.File(p, "r") as f:
            for sid in segments:
                ds = f[info["segments"][sid]["dataset"]]
                cal = Calibration.from_dataset(ds)
                raw = _read_blocks(ds, all_blocks, n, desc=f"read {info['stem'][:24]}.. {sid}")
                ok = cal.valid(raw).all(axis=1)
                if not ok.all() and oor_policy == "error":
                    raise ValueError(f"{name}/{sid}: {int((~ok).sum())} blocks contain out-of-range samples")
                valid &= ok
                per_seg[sid] = (raw, cal)
        dropped[name] = dict(positions=int((~valid).sum()),
                             blocks=all_blocks[~valid].tolist()[:50], policy=oor_policy)
        for sid in segments:
            raw, cal = per_seg[sid]
            v = (raw[valid].astype(np.float64) * cal.slope + cal.offset).astype(np.float32)
            xs.append(v)
            m = int(valid.sum())
            sp.append(all_split[valid])
            fl.append(np.full(m, info["stem"]))
            sg.append(np.full(m, sid))
            bl.append(all_blocks[valid])
            rw.append(all_blocks[valid] // nx)
            cl.append(all_blocks[valid] % nx)
        file_meta[info["stem"]] = dict(
            name=name, sensitivity_m_per_V=info["deflection_sensitivity_m_per_V"],
            free_wave_nm=read_free_wave_nm(p, info), unit=info["segments"][segments[0]]["calibration"]["unit"])
    units = {m["unit"] for m in file_meta.values()}
    if units != {"volt (V)"}:
        raise ValueError(f"expected calibration unit 'volt (V)', got {units}")
    ws = WaveformSet(x=np.concatenate(xs), split=np.concatenate(sp).astype(str), file=np.concatenate(fl).astype(str),
                     segment=np.concatenate(sg).astype(str), block=np.concatenate(bl).astype(np.int64),
                     row=np.concatenate(rw).astype(np.int64), col=np.concatenate(cl).astype(np.int64),
                     file_meta=file_meta, unit="V")
    if not np.isfinite(ws.x).all():
        raise ValueError("non-finite calibrated waveform values")
    ws.report = dict(source="nhf", split_mode=mode, segments=segments, files=files, caps_positions=cap,
                     inspection=infos, fb_offset=fb, spatial_labels=label_maps, dropped_out_of_range=dropped,
                     file_split=file_split, integrity=check_split_integrity(ws))
    return ws


# ---------------------------------------------------------------------------
# Synthetic data (tests / smoke without real data)
# ---------------------------------------------------------------------------
def synthetic_template(n: int) -> np.ndarray:
    """Smooth reference shape (arbitrary units), used as synthetic 'free wave'."""
    i = np.arange(n)
    return np.cos(2 * np.pi * i / n) + 0.25 * np.cos(4 * np.pi * i / n + 0.6)


def synthetic_waveforms(params: dict, n: int) -> np.ndarray:
    """x[i] = a*f(i - tau) clipped by a contact level + b + noise (float64 [B, N], 'V')."""
    f = synthetic_template(n)
    i = np.arange(n)
    tau = params["tau"][:, None]
    idx = np.clip(np.rint(i[None, :] - tau).astype(int), 0, n - 1)
    w = params["a"][:, None] * f[idx]
    w = np.minimum(w, params["contact"][:, None])  # kink: tip-sample contact-like flattening
    return w + params["b"][:, None] + params["noise"][:, None] * params["eps"]


def synthetic_waveform_set(cfg_data: dict, seed: int) -> WaveformSet:
    """Synthetic grid with spatially smooth parameters; F/B nearly identical. Unit 'V' (synthetic)."""
    syn = cfg_data.get("synthetic", {})
    grid = int(syn.get("grid", 48))
    n = int(syn.get("n", 612))
    rng = np.random.default_rng(int(syn.get("seed", 0)))
    yy, xx = np.mgrid[0:grid, 0:grid] / grid
    field_tau = 6 + 5 * np.sin(2 * np.pi * xx) * np.cos(2 * np.pi * yy)
    field_a = 0.4 + 0.15 * (xx > 0.5)
    segments = list(cfg_data.get("segments", SEGMENT_IDS))
    split_cfg = cfg_data["split"]
    # synthetic grid has its own block geometry (data.synthetic.block_size / buffer)
    labels, blocks = spatial_block_labels(grid, grid, int(syn.get("block_size", 8)),
                                          split_cfg.get("fractions", [0.7, 0.15, 0.15]),
                                          int(syn.get("buffer", 1)), seed)
    cap = _alloc(int(cfg_data["max_waveforms"]), split_cfg.get("fractions", [0.7, 0.15, 0.15]), len(segments))
    srng = np.random.default_rng(seed)
    flat = labels.ravel()
    picks = []
    for j, s in enumerate(SPLITS):
        cand = np.flatnonzero(flat == j)
        picks.append((s, np.sort(srng.choice(cand, size=min(cap[s], len(cand)), replace=False))))
    xs, sp, sg, bl = [], [], [], []
    for s, pos in picks:
        for k, sid in enumerate(segments):
            m = len(pos)
            par = dict(tau=field_tau.ravel()[pos] + (0.5 if k else 0.0), a=field_a.ravel()[pos],
                       contact=0.25 + 0.05 * rng.standard_normal(m), b=0.1 * rng.standard_normal(m),
                       noise=np.full(m, 0.003), eps=rng.standard_normal((m, n)))
            xs.append(synthetic_waveforms(par, n).astype(np.float32))
            sp.append(np.full(m, s))
            sg.append(np.full(m, sid))
            bl.append(pos)
    block = np.concatenate(bl).astype(np.int64)
    ws = WaveformSet(x=np.concatenate(xs), split=np.concatenate(sp).astype(str),
                     file=np.full(len(block), "synthetic").astype(str), segment=np.concatenate(sg).astype(str),
                     block=block, row=block // grid, col=block % grid, unit="V",
                     file_meta={"synthetic": dict(name="synthetic", sensitivity_m_per_V=1e-7,
                                                  free_wave_nm=100.0 * synthetic_template(n), unit="volt (V)")})
    ws.report = dict(source="synthetic", note="synthetic waveforms; NOT real NHF results", grid=grid, n=n,
                     caps_positions=cap, spatial_labels={"synthetic": dict(blocks=blocks)},
                     integrity=check_split_integrity(ws))
    return ws


def write_synthetic_nhf(path: str | Path, nx: int = 8, ny: int = 6, n: int = 64, seed: int = 0,
                        sentinel_blocks: Sequence[int] = (), fb_offset_um: float = 0.0) -> dict:
    """Write a tiny NHF-like HDF5 file mimicking the inspected layout (tests only).

    Returns ground-truth dict (raw blocks per segment, calibration) for checks.
    `sentinel_blocks` get one int16 -32768 sample (outside signal_minmax).
    """
    rng = np.random.default_rng(seed)
    count = nx * ny
    raw = {sid: rng.integers(-30000, 30000, size=(count, n), dtype=np.int16) for sid in SEGMENT_IDS}
    for b in sentinel_blocks:
        raw["scan_forward"][b, n // 2] = -32768
    with h5py.File(path, "w") as f:
        g = f.create_group("group_0000")
        g.attrs["spm_probe_calibration_deflection_sensitivity"] = 1.25e-7
        g.attrs["spm_probe_calibration_spring_constant"] = 0.3
        g.attrs["wavemode_frequency"] = 4900.0
        fw = g.create_dataset("dataset_0000", data=(synthetic_template(n) * 20000).astype(np.int16), chunks=(n,))
        fw.attrs.update(dict(signal_id="wavemode_free_wave", signal_name="WaveMode Free Wave",
                             signal_minmax=np.array([-32767.0, 32767.0]), signal_calibration_min=-6.8e-7,
                             signal_calibration_max=6.8e-7, signal_calibration_unit="meter (m)"))
        pitch = 0.04e-6
        yy, xx = np.mgrid[0:ny, 0:nx]
        for j, sid in enumerate(SEGMENT_IDS):
            sgp = g.create_group(f"subgroup_000{j}")
            sgp.attrs.update(dict(segment_id=sid, segment_name=["Forward", "Backward"][j],
                                  rect_axis_size=np.array([nx, ny], dtype=np.int64)))
            ds = sgp.create_dataset("dataset_0018", data=raw[sid].ravel(), chunks=(n,))
            ds.attrs.update(dict(signal_id=SIGNAL_ID, signal_name="Fast In Deflection",
                                 signal_minmax=np.array([-32767.0, 32767.0]), signal_calibration_min=-5.0,
                                 signal_calibration_max=5.0, signal_calibration_unit="volt (V)"))
            for k, (sigid, coord) in enumerate((("in_position_x", xx), ("in_position_y", yy))):
                phys = coord.ravel() * pitch + (fb_offset_um * 1e-6 if (j == 1 and k == 0) else 0.0)
                lo, hi = -1e-5, 1e-5
                r = np.rint((phys - lo) / (hi - lo) * (2 * 2**30) - 2**30).astype(np.int32)
                d = sgp.create_dataset(f"dataset_000{2 + 2 * k}", data=r)
                d.attrs.update(dict(signal_id=sigid, signal_minmax=np.array([-2.0**30, 2.0**30]),
                                    signal_calibration_min=lo, signal_calibration_max=hi,
                                    signal_calibration_unit="meter (m)"))
    return dict(raw=raw, n=n, nx=nx, ny=ny)


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------
@dataclass
class AffineNorm:
    """Global scalar affine normalization z = (x - mean) / std, fitted on TRAIN only."""

    mean: float
    std: float
    n_values: int = 0
    source: str = "train"

    @classmethod
    def fit(cls, x_train: np.ndarray) -> "AffineNorm":
        x = np.asarray(x_train, dtype=np.float64)
        if x.size == 0:
            raise ValueError("cannot fit normalization on empty train set")
        std = float(x.std())
        if not np.isfinite(std) or std <= 0:
            raise ValueError(f"invalid train std {std}")
        return cls(mean=float(x.mean()), std=std, n_values=int(x.size))

    def apply(self, x):
        return (x - self.mean) / self.std

    def invert(self, z):
        return z * self.std + self.mean

    def to_dict(self) -> dict:
        return dict(mean=self.mean, std=self.std, n_values=self.n_values, source=self.source, unit="V")


# ---------------------------------------------------------------------------
# Group-wise evaluation / validation / diagnostic subsets (v0.2)
# ---------------------------------------------------------------------------
class SubsetError(ValueError):
    """Requested subset cannot be formed from complete position groups."""


def select_group_subset(ws: WaveformSet, candidates: np.ndarray, cap: int | None, seed: int,
                        segments: Sequence[str], name: str = "subset") -> tuple[np.ndarray, dict]:
    """Seeded, storage-order-invariant selection of COMPLETE position groups.

    candidates : waveform indices to choose from (e.g. ws.idx("test")).
    cap        : maximum number of WAVEFORMS (None -> all complete groups).
                 n_groups = floor(cap / n_segments). Remainder is dropped and recorded
                 ("rounded_down"); cap < n_segments raises SubsetError.
    Groups are canonically ordered by (file, block) and waveforms inside a group by
    the `segments` order, so the result depends only on (candidate set, cap, seed),
    not on how the loader stored the rows. Incomplete groups (a segment missing)
    are excluded and counted.
    Returns (indices in canonical order, info dict incl. manifest rows and hash).
    """
    segments = list(segments)
    nseg = len(segments)
    cand = np.asarray(candidates, dtype=np.int64)
    groups: dict[tuple[str, int], dict[str, int]] = {}
    for i in cand:
        key = (str(ws.file[i]), int(ws.block[i]))
        seg = str(ws.segment[i])
        if seg not in segments:
            continue
        if seg in groups.setdefault(key, {}):
            raise SubsetError(f"{name}: duplicate segment {seg} for group {key}")
        groups[key][seg] = int(i)
    keys = sorted(groups)
    complete = [k for k in keys if len(groups[k]) == nseg]
    incomplete = len(keys) - len(complete)
    if cap is None:
        n_groups, rounded = len(complete), False
    else:
        cap = int(cap)
        if cap < nseg:
            raise SubsetError(f"{name}: cap={cap} smaller than one complete group ({nseg} segments)")
        n_groups, rounded = cap // nseg, cap % nseg != 0
    n_groups = min(n_groups, len(complete))
    if n_groups == 0:
        raise SubsetError(f"{name}: no complete groups available")
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(len(complete), size=n_groups, replace=False)) if cap is not None \
        else np.arange(len(complete))
    chosen = [complete[p] for p in pick]
    idx = np.array([groups[k][s] for k in chosen for s in segments], dtype=np.int64)
    rows = [dict(index=int(i), split=str(ws.split[i]), file=str(ws.file[i]), segment=str(ws.segment[i]),
                 block=int(ws.block[i]), row=int(ws.row[i]), col=int(ws.col[i])) for i in idx]
    h = hashlib.sha256("".join(f"{r['file']}|{r['segment']}|{r['block']}\n" for r in rows).encode()).hexdigest()
    seg_counts = {s: int(sum(r["segment"] == s for r in rows)) for s in segments}
    file_counts: dict[str, int] = {}
    for r in rows:
        file_counts[r["file"]] = file_counts.get(r["file"], 0) + 1
    info = dict(name=name, seed=int(seed), requested_cap=cap, rounded_down=rounded, n_groups=len(chosen),
                n_waveforms=int(len(idx)), available_complete_groups=len(complete),
                incomplete_groups_excluded=incomplete, segment_counts=seg_counts, file_counts=file_counts,
                hash=h, rows=rows)
    return idx, info


def load_subset_manifest(ws: WaveformSet, path: str | Path) -> tuple[np.ndarray, dict]:
    """Re-use a saved subset manifest (CSV with file, segment, block). Fails if any row is absent."""
    import csv

    lut = {(str(f), str(s), int(b)): i for i, (f, s, b) in enumerate(zip(ws.file, ws.segment, ws.block))}
    idx, rows = [], []
    with open(path, newline="", encoding="utf-8") as fp:
        for r in csv.DictReader(fp):
            key = (r["file"], r["segment"], int(r["block"]))
            if key not in lut:
                raise SubsetError(f"manifest row {key} not present in the loaded data/split")
            i = lut[key]
            idx.append(i)
            rows.append(dict(index=int(i), split=str(ws.split[i]), file=key[0], segment=key[1], block=key[2],
                             row=int(ws.row[i]), col=int(ws.col[i])))
    h = hashlib.sha256("".join(f"{r['file']}|{r['segment']}|{r['block']}\n" for r in rows).encode()).hexdigest()
    return np.asarray(idx, dtype=np.int64), dict(name=str(path), loaded_manifest=str(path), n_waveforms=len(idx),
                                                 hash=h, rows=rows)
