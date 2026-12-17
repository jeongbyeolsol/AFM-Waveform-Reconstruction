"""Inspect all NHF file types without loading measurement arrays."""
from pathlib import Path
import argparse
import subprocess
import h5py

DATASETS = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DATASETS / 'Polzmer_WMNMA')
    args = parser.parse_args()
    files = sorted(args.data_dir.glob('*.nhf'))
    if not files:
        parser.error(f'No NHF files found in {args.data_dir}')
    for path in files:
        print(f'{path.name}: {path.stat().st_size / 1024**2:.2f} MiB', flush=True)
        try:
            subprocess.run(['file', '-b', '--', str(path)], check=True)
        except FileNotFoundError:
            print('System file command not installed; using h5py only.')
        print(f'Is HDF5: {h5py.is_hdf5(str(path))}', flush=True)
    print(f'Total files: {len(files)}')
    print(f'Total logical size: {sum(p.stat().st_size for p in files) / 1024**3:.3f} GiB')


if __name__ == '__main__':
    main()
