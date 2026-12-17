"""Synthetic NHF-like fixture for the spatial track (tests / `--source synthetic` only; NOT a result).

Mimics the inspected layout of the real file (group_0000, Free Wave in m, two segments with
rect_axis_size, int16 deflection with signal_minmax +/-32767 -> +/-5 V, int32 in_position_x/y).
Waveforms are spatially smooth: X_p[i] = a_p f[i - tau_p] + b_p + c_p g[i] + noise, with
(a, tau, b, c) smooth random fields, so the true conditional mean of the center depends on
its neighbours. Selected blocks receive one int16 -32768 sentinel sample.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from src.progressive.data import SIGNAL_ID


def _smooth_field(rng, ny, nx, scale):
    k = rng.standard_normal((4, 3))
    yy, xx = np.mgrid[0:ny, 0:nx] / max(ny, nx)
    out = np.zeros((ny, nx))
    for j in range(4):
        out += k[j, 0] * np.sin(2 * np.pi * (j + 1) * xx * scale + k[j, 1]) * np.cos(2 * np.pi * (j + 1) * yy * scale + k[j, 2])
    return out / 4


def fixture_template(n: int) -> np.ndarray:
    i = np.arange(n)
    return np.cos(2 * np.pi * i / n) + 0.3 * np.cos(4 * np.pi * i / n + 0.6)


def write_spatial_fixture(path: str | Path, nx: int = 96, ny: int = 96, n: int = 160, seed: int = 0,
                          sentinel_blocks=(), pitch_x_nm: float = 42.7, pitch_y_nm: float = 39.1,
                          fb_offset_nm: float = 2.0, noise_v: float = 0.01) -> dict:
    rng = np.random.default_rng(seed)
    f = fixture_template(n)
    g = np.sin(2 * np.pi * 3 * np.arange(n) / n)
    a = 1.5 + 0.4 * _smooth_field(rng, ny, nx, 2.0)
    tau = 6 + 6 * _smooth_field(rng, ny, nx, 1.5)
    b = 0.3 * _smooth_field(rng, ny, nx, 3.0)
    c = 0.4 * _smooth_field(rng, ny, nx, 4.0)
    i = np.arange(n)
    raw = {}
    for sid in ("scan_forward", "scan_backward"):
        src = np.clip(np.rint(i[None, :] - tau.ravel()[:, None]).astype(int), 0, n - 1)
        x = a.ravel()[:, None] * f[src] + b.ravel()[:, None] + c.ravel()[:, None] * g[None, :]
        x = x + noise_v * rng.standard_normal(x.shape)
        r = np.clip(np.rint(x / 5.0 * 32767), -32767, 32767).astype(np.int16)
        raw[sid] = r
    for blk in sentinel_blocks:
        raw["scan_forward"][int(blk), n // 3] = -32768
    sens = 1.3e-7
    with h5py.File(path, "w") as fh:
        grp = fh.create_group("group_0000")
        grp.attrs["spm_probe_calibration_deflection_sensitivity"] = sens
        grp.attrs["spm_probe_calibration_spring_constant"] = 0.3
        grp.attrs["wavemode_frequency"] = 4900.0
        fw_m = f * 1.2 * sens            # free wave in m: ~1.2 V-equivalent amplitude
        lo = float(np.abs(fw_m).max() * 1.05)
        fw = grp.create_dataset("dataset_0000", data=np.rint(fw_m / lo * 32767).astype(np.int16), chunks=(n,))
        fw.attrs.update(dict(signal_id="wavemode_free_wave", signal_name="WaveMode Free Wave",
                             signal_minmax=np.array([-32767.0, 32767.0]), signal_calibration_min=-lo,
                             signal_calibration_max=lo, signal_calibration_unit="meter (m)"))
        yy, xx = np.mgrid[0:ny, 0:nx]
        for j, sid in enumerate(("scan_forward", "scan_backward")):
            sg = grp.create_group(f"subgroup_000{j}")
            sg.attrs.update(dict(segment_id=sid, segment_name=["Forward", "Backward"][j],
                                 rect_axis_size=np.array([nx, ny], dtype=np.int64)))
            ds = sg.create_dataset("dataset_0018", data=raw[sid].ravel(), chunks=(n,))
            ds.attrs.update(dict(signal_id=SIGNAL_ID, signal_name="Fast In Deflection",
                                 signal_minmax=np.array([-32767.0, 32767.0]), signal_calibration_min=-5.0,
                                 signal_calibration_max=5.0, signal_calibration_unit="volt (V)"))
            for k, (sigid, coord, pitch) in enumerate((("in_position_x", xx, pitch_x_nm), ("in_position_y", yy, pitch_y_nm))):
                phys = (coord.ravel() * pitch + 1000.0 + (fb_offset_nm if (j == 1 and k == 0) else 0.0)) * 1e-9
                rlo, rhi = -1e-5, 1e-5
                r = np.rint((phys - rlo) / (rhi - rlo) * (2 * 2 ** 30) - 2 ** 30).astype(np.int32)
                d = sg.create_dataset(f"dataset_000{2 + 2 * k}", data=r)
                d.attrs.update(dict(signal_id=sigid, signal_minmax=np.array([-2.0 ** 30, 2.0 ** 30]),
                                    signal_calibration_min=rlo, signal_calibration_max=rhi,
                                    signal_calibration_unit="meter (m)"))
    return dict(raw=raw, n=n, nx=nx, ny=ny, sentinel_blocks=list(sentinel_blocks))
