"""Inspect NHF calibration and plot calibrated waveforms (sample-index axis).

Place in datasets/scripts/. Linear endpoint mapping is a working assumption.
No time, absolute measured displacement, or interaction-force reconstruction.
"""
from pathlib import Path
import argparse
import math
import json

import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATASETS = Path(__file__).resolve().parents[1]
SIGNAL_ID = 'fast_in_deflection_16bit'


def text(value):
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode('utf-8', errors='replace')
    return str(value)


def find_signal(group, key, value):
    matches = [d for d in group.values() if isinstance(d, h5py.Dataset)
               and text(d.attrs.get(key, '')) == value]
    if len(matches) != 1:
        raise ValueError(f'{group.name}: expected one {key}={value}, got {len(matches)}')
    return matches[0]


def mapping(ds, expected_unit):
    a = ds.attrs
    unit = text(a['signal_calibration_unit'])
    if unit != expected_unit:
        raise ValueError(f'{ds.name}: unexpected unit {unit!r}')
    raw = np.asarray(a['signal_minmax'], dtype=float).ravel()
    physical = np.array([a['signal_calibration_min'], a['signal_calibration_max']], dtype=float)
    if raw.size != 2 or physical.shape != (2,) or not np.all(np.isfinite(raw)) or not np.all(np.isfinite(physical)) or raw[1] <= raw[0] or physical[1] <= physical[0]:
        raise ValueError(f'{ds.name}: invalid calibration endpoints')
    slope = (physical[1] - physical[0]) / (raw[1] - raw[0])
    offset = physical[0] - slope * raw[0]
    print(f'{ds.name}: {raw.tolist()} -> {physical.tolist()} {unit}; slope={slope:.12g}, offset={offset:.12g}')
    return dict(raw_min=float(raw[0]), raw_max=float(raw[1]), physical_min=float(physical[0]), physical_max=float(physical[1]), slope=float(slope), offset=float(offset), unit=unit)


def calibrate(raw, m):
    raw = np.asarray(raw, dtype=np.float64)
    outside = int(np.count_nonzero((raw < m['raw_min']) | (raw > m['raw_max'])))
    if outside:
        raise ValueError(f'{outside} samples outside declared signal_minmax; inspect sentinel/clipping semantics')
    return raw * m['slope'] + m['offset']


def stats(y):
    return dict(min=float(y.min()), max=float(y.max()), mean=float(y.mean()), std=float(y.std()), peak_to_peak=float(np.ptp(y)))


def calibration_inventory(f, signals, out):
    # Inventory all calibration subtrees, not just objects whose names match.
    roots = []
    def find_group(name, obj):
        if isinstance(obj, h5py.Group) and text(obj.attrs.get('group_type', '')).lower() == 'calibration':
            roots.append(obj)
    f.visititems(find_group)
    uuid_index = {}
    def index(name, obj):
        for key, val in obj.attrs.items():
            if 'uuid' in key.lower() and isinstance(val, (str, bytes, np.bytes_)):
                uuid_index.setdefault(text(val).lower(), []).append(f'{obj.name} @{key}')
    f.visititems(index)
    with (out / 'calibration_inventory.txt').open('w', encoding='utf-8') as log:
        def dump(name, obj):
            print(f'\n{obj.name} ({type(obj).__name__})', file=log)
            for key, val in sorted(obj.attrs.items()):
                if isinstance(val, np.ndarray) and val.size > 128:
                    val = f'array(shape={val.shape}, dtype={val.dtype})'
                print(f'  {key}: {val}', file=log)
            if isinstance(obj, h5py.Dataset):
                print(f'  shape={obj.shape}, dtype={obj.dtype}', file=log)
                if obj.shape is not None and obj.size <= 128 and obj.dtype.kind in 'biufcS':
                    print(f'  values={obj[()]}', file=log)
        print(f'Calibration groups: {len(roots)}', file=log)
        for root in roots:
            dump('', root)
            root.visititems(dump)
        print('\n=== Source UUID matches (attribute identity candidates only) ===', file=log)
        for ds in signals:
            print(ds.name, file=log)
            for key, val in sorted(ds.attrs.items()):
                if key.startswith('signal_calibration_source_'):
                    matches = uuid_index.get(text(val).lower(), [])
                    print(f'  {key}: {text(val)} -> {matches or "unresolved"}', file=log)
    print(f'Calibration inventory: {out / "calibration_inventory.txt"}')


def save(fig, path):
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f'Saved: {path}')


def inspect_file(path, args):
    out = args.output_dir / path.stem
    out.mkdir(parents=True, exist_ok=True)
    print(f'\nFile: {path.resolve()}')
    print('Linear endpoint mapping assumed; no time or force conversion.')
    report = {'file': str(path.resolve()), 'mapping_assumption': 'linear endpoint mapping', 'segments': {}}
    with h5py.File(path, 'r') as f:
        group = f['group_0000']
        sensitivity = float(group.attrs['spm_probe_calibration_deflection_sensitivity'])
        if not np.isfinite(sensitivity) or sensitivity <= 0:
            raise ValueError('Invalid deflection sensitivity')
        report['sensitivity_assumed_m_per_V'] = sensitivity
        ref = find_signal(group, 'signal_name', 'WaveMode Free Wave')
        baseline = find_signal(group, 'signal_name', 'WaveMode Free Wave Baseline')
        if ref.ndim != 1 or not 0 < ref.size <= 100000 or baseline.size != 1:
            raise ValueError('Unexpected reference/baseline shape')
        rm = mapping(ref, 'meter (m)')
        bm = mapping(baseline, 'volt (V)')
        free_nm = calibrate(ref[()], rm) * 1e9
        baseline_v = float(calibrate(baseline[()], bm).item())
        amp = float(np.ptp(free_nm) / 2)
        report['free_wave'] = {'mapping': rm, 'statistics_nm': stats(free_nm), 'half_peak_to_peak_nm': amp}
        report['baseline'] = {'mapping': bm, 'voltage_V': baseline_v, 'applied': False}
        print(f'Free wave: {stats(free_nm)} nm; half P-P={amp:.8g} nm')
        print(f'Free wave baseline: {baseline_v:.8g} V (NOT subtracted)')
        if text(group.attrs.get('wavemode_amplitude_unit', '')) == 'volt (V)':
            expected = float(group.attrs['wavemode_amplitude_value']) * sensitivity * 1e9
            if np.isfinite(expected) and expected > 0:
                error = abs(amp - expected) / expected * 100
                report['amplitude_check'] = {'metadata_nm': expected, 'waveform_nm': amp, 'relative_difference_percent': error}
                print(f'Amplitude consistency: metadata={expected:.8g} nm, difference={error:.6g}% (not independent validation)')
        x = np.arange(ref.size)
        fig, ax = plt.subplots(figsize=(9, 4), layout='constrained')
        ax.plot(x, free_nm, lw=1.2)
        ax.set(title='WaveMode Free Wave — calibrated reference', xlabel='Sample index', ylabel='Reference position (nm)')
        ax.grid(alpha=.25)
        save(fig, out / 'free_wave_nm.png')
        signals = [ref, baseline]
        segments = [g for g in group.values() if isinstance(g, h5py.Group) and text(g.attrs.get('segment_id', '')) in ('scan_forward', 'scan_backward')]
        if not segments:
            raise ValueError('No scan segments found')
        for g in segments:
            ds = find_signal(g, 'signal_id', SIGNAL_ID)
            signals.append(ds)
            name = text(g.attrs['segment_name'])
            prefix = g.name.rsplit('/', 1)[-1] + '_' + name.lower()
            m = mapping(ds, 'volt (V)')
            dims = np.asarray(g.attrs['rect_axis_size'], dtype=np.int64).ravel()
            if dims.size != 2 or np.any(dims <= 0):
                raise ValueError(f'{g.name}: invalid rect_axis_size')
            n = math.prod(map(int, dims))
            if ds.ndim != 1 or ds.size != n * ref.size:
                raise ValueError(f'{ds.name}: incompatible waveform structure')
            if ds.chunks != (ref.size,):
                print(f'WARNING: {ds.name}: chunk length differs from reference length')
            indices = args.indices if args.indices is not None else sorted(np.random.default_rng(args.seed).choice(n, size=min(n, args.n_curves), replace=False).tolist())
            if any(i < 0 or i >= n for i in indices):
                raise ValueError(f'{g.name}: block index out of range')
            print(f'\n{name}: {n:,} blocks, {ref.size} samples/block; selected {indices}')
            cols = min(2, len(indices)); rows = math.ceil(len(indices) / cols)
            fv, av = plt.subplots(rows, cols, squeeze=False, sharex=True, sharey=True, figsize=(6*cols, 2.8*rows+0.7), layout='constrained')
            fc, ac = plt.subplots(rows, cols, squeeze=False, sharex=True, sharey=True, figsize=(6*cols, 2.8*rows+0.7), layout='constrained')
            centered_ref = free_nm - free_nm.mean()
            block_stats = []
            for j, i in enumerate(indices):
                raw = ds[i*ref.size:(i+1)*ref.size]
                v = calibrate(raw, m)
                relative_nm = (v - v.mean()) * sensitivity * 1e9
                av.flat[j].plot(x, v, lw=1)
                ac.flat[j].plot(x, centered_ref, lw=1, label='Free wave (centered)')
                ac.flat[j].plot(x, relative_nm, lw=1, label='Measured (centered equivalent)')
                for ax in (av.flat[j], ac.flat[j]):
                    ax.set_title(f'Block {i:,}')
                    ax.grid(alpha=.25)
                s = {'block': int(i), 'voltage_V': stats(v), 'centered_equivalent_nm': stats(relative_nm), 'endpoint_samples': int(np.count_nonzero((raw == m['raw_min']) | (raw == m['raw_max'])))}
                block_stats.append(s)
                print(f'  block={i:6d} mean={v.mean():.6g} V, P-P={np.ptp(v):.6g} V, endpoint samples={s["endpoint_samples"]}')
            for axes in (av, ac):
                for ax in list(axes.flat)[len(indices):]:
                    ax.set_visible(False)
            fv.suptitle(f'{name} — calibrated deflection voltage')
            fv.supxlabel('Sample index within inferred waveform'); fv.supylabel('Voltage (V)')
            fc.suptitle(f'{name} — mean-centered comparison (no phase alignment)')
            fc.supxlabel('Sample index within inferred waveform'); fc.supylabel('Relative displacement equivalent (nm)')
            ac.flat[0].legend(fontsize=8, loc='best')
            save(fv, out / f'{prefix}_voltage.png')
            save(fc, out / f'{prefix}_centered_comparison_nm.png')
            report['segments'][g.name] = {'mapping': m, 'positions': n, 'samples_per_block': int(ref.size), 'blocks': block_stats}
        calibration_inventory(f, signals, out)
    report['limitations'] = ['Sensitivity assumed in m/V', 'Baseline not applied', 'Mean centering removes DC information in comparison only', 'No phase alignment or verified time axis', 'No spatial correspondence or interaction force inferred']
    with (out / 'calibration_summary.json').open('w', encoding='utf-8') as fp:
        json.dump(report, fp, indent=2, allow_nan=False)
    print(f'Completed: {path.name}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=DATASETS/'Polzmer_WMNMA')
    p.add_argument('--output-dir', type=Path, default=DATASETS/'figures'/'06_calibrated_waveforms')
    select = p.add_mutually_exclusive_group()
    select.add_argument('--file', type=Path)
    select.add_argument('--all', action='store_true')
    p.add_argument('--n-curves', type=int, default=6)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--indices', type=int, nargs='+')
    args = p.parse_args()
    if not 1 <= args.n_curves <= 30 or args.seed < 0 or (args.indices is not None and len(args.indices) > 30):
        p.error('Select 1–30 curves and a nonnegative seed')
    files = [args.file] if args.file else sorted(args.data_dir.glob('*.nhf'))
    if not files:
        p.error(f'No NHF files in {args.data_dir}')
    for path in files if args.all else files[:1]:
        inspect_file(path, args)


if __name__ == '__main__':
    main()
