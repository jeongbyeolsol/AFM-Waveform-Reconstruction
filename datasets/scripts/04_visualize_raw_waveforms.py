"""Inspect selected raw NHF deflection waveforms without loading entire arrays.

Place in datasets/scripts/. Run from any working directory. No calibration,
normalization, denoising, or force/distance conversion is performed.
"""
from pathlib import Path
import argparse
import math

import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Save figures without a GUI (including WSL).
import matplotlib.pyplot as plt

DATASETS = Path(__file__).resolve().parents[1]
SIGNAL_ID = 'fast_in_deflection_16bit'


def text(value):
    if isinstance(value, bytes):
        return value.decode('utf-8', errors='replace')
    return str(value)


def find_signal(group, key, value):
    matches = [obj for obj in group.values()
               if isinstance(obj, h5py.Dataset)
               and text(obj.attrs.get(key, '')) == value]
    if len(matches) != 1:
        raise ValueError(f'{group.name}: expected one {key}={value!r}, found {len(matches)}')
    return matches[0]


def plot_reference(group, out):
    ref = find_signal(group, 'signal_name', 'WaveMode Free Wave')
    if ref.ndim != 1 or not 0 < ref.size <= 100_000:
        raise ValueError(f'Unexpected reference waveform shape: {ref.shape}')
    raw = ref[:]
    fig, ax = plt.subplots(figsize=(9, 3.7), layout='constrained')
    ax.plot(np.arange(raw.size), raw, linewidth=1)
    ax.set(title='WaveMode Free Wave — raw reference', xlabel='Sample index',
           ylabel='Raw stored value (counts)')
    ax.grid(alpha=.25)
    path = out / 'free_wave_raw.png'
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f'Reference: {ref.name}, shape={ref.shape}, dtype={ref.dtype}')
    print(f'  min={raw.min()}, max={raw.max()}, saved={path}')
    return raw.size


def plot_segment(group, ref_length, args, out):
    segment = text(group.attrs['segment_name'])
    ds = find_signal(group, 'signal_id', SIGNAL_ID)
    dims = np.asarray(group.attrs['rect_axis_size'], dtype=np.int64).ravel()
    if dims.size != 2 or np.any(dims <= 0):
        raise ValueError(f'{group.name}: unexpected rect_axis_size={dims}')
    n_positions = math.prod(map(int, dims))
    if ds.ndim != 1 or ds.size % n_positions != 0:
        raise ValueError(f'{ds.name}: cannot divide shape {ds.shape} into {n_positions} positions')
    length = ds.size // n_positions
    if length <= 0 or length != ref_length:
        raise ValueError(f'{ds.name}: inferred block length {length} differs from reference length {ref_length}')
    print(f'\n=== {segment} ({group.name}) ===')
    print(f'Signal: {ds.name} | {text(ds.attrs.get("signal_name", ""))}')
    print(f'Shape: {ds.shape}, dtype={ds.dtype}, chunks={ds.chunks}')
    print(f'Rect axis size: {dims.tolist()}')
    print(f'Inferred block count: {n_positions:,}; samples/block: {length}')
    print('Assumption: consecutive samples form one waveform; no spatial coordinate mapping yet.')
    if ds.chunks != (length,):
        print('Warning: HDF5 chunk size does not equal inferred waveform length.')

    if args.indices is not None:
        indices = args.indices
    else:
        rng = np.random.default_rng(args.seed)
        indices = sorted(rng.choice(n_positions, size=min(args.n_curves, n_positions), replace=False).tolist())
    if any(i < 0 or i >= n_positions for i in indices):
        raise ValueError(f'Waveform indices must be in [0, {n_positions-1}]')
    print('Selected block indices:', indices)
    ncols = min(2, len(indices))
    nrows = math.ceil(len(indices) / ncols)
    fig, axes = plt.subplots(nrows, ncols, squeeze=False, sharex=True, sharey=True,
                             figsize=(6*ncols, 2.8*nrows+0.5), layout='constrained')
    for ax, i in zip(axes.flat, indices):
        # Read only the selected contiguous block, not ds[:].
        raw = ds[i*length:(i+1)*length]
        ax.plot(np.arange(length), raw, linewidth=1)
        ax.set_title(f'Block {i:,}')
        ax.grid(alpha=.25)
        print(f'  block={i:6d} min={raw.min():6d} max={raw.max():6d} '
              f'mean={raw.mean():.3f} std={raw.std():.3f}')
    for ax in list(axes.flat)[len(indices):]:
        ax.set_visible(False)
    fig.suptitle(f'{segment} — Fast In Deflection (raw)')
    fig.supxlabel('Sample index within inferred waveform')
    fig.supylabel('Raw stored value (counts)')
    path = out / f'{group.name.rsplit("/", 1)[-1]}_{segment.lower()}_raw.png'
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print('Saved:', path)


def inspect_file(path, args):
    out = args.output_dir / path.stem
    out.mkdir(parents=True, exist_ok=True)
    print(f'\nFile: {path.resolve()}')
    print(f'Output: {out.resolve()}')
    with h5py.File(path, 'r') as f:
        group = f['group_0000']
        print('WaveMode frequency (metadata):', group.attrs.get('wavemode_frequency'))
        print('No conversion to time, displacement, voltage, or force is applied.')
        ref_length = plot_reference(group, out)
        segments = [g for g in group.values() if isinstance(g, h5py.Group)
                    and text(g.attrs.get('segment_id', '')) in ('scan_forward', 'scan_backward')]
        if not segments:
            raise ValueError('No forward/backward scan segments found')
        for segment in segments:
            plot_segment(segment, ref_length, args, out)
    print('Completed:', path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DATASETS/'Polzmer_WMNMA')
    parser.add_argument('--output-dir', type=Path, default=DATASETS/'figures'/'04_raw_waveforms')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--file', type=Path, help='Explicit NHF path')
    selection.add_argument('--all', action='store_true', help='Process all NHF files')
    parser.add_argument('--n-curves', type=int, default=6, help='Random blocks per segment (default: 6)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--indices', nargs='+', type=int, help='Explicit zero-based waveform block indices')
    args = parser.parse_args()
    if not 1 <= args.n_curves <= 30 or (args.indices is not None and len(args.indices)>30):
        parser.error('Select between 1 and 30 curves per segment')
    if args.seed < 0:
        parser.error('--seed must be nonnegative')
    files = [args.file] if args.file else sorted(args.data_dir.glob('*.nhf'))
    if not files:
        parser.error(f'No NHF files found in {args.data_dir}')
    for path in files if args.all else files[:1]:
        inspect_file(path, args)


if __name__ == '__main__':
    main()
