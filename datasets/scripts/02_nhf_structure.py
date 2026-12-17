"""List NHF groups, datasets and attribute names without reading arrays."""
from pathlib import Path
import argparse
import h5py

DATASETS = Path(__file__).resolve().parents[1]


def inspect_file(path):
    print('File:', path.name)
    print('Is HDF5:', h5py.is_hdf5(str(path)))
    if not h5py.is_hdf5(str(path)):
        raise ValueError(f'Not an HDF5 file: {path}')

    def inspect(name, obj):
        if isinstance(obj, h5py.Group):
            print(f'\n[Group] {name}')
        elif isinstance(obj, h5py.Dataset):
            print(f'\n[Dataset] {name}')
            print('  Shape:', obj.shape)
            print('  Dtype:', obj.dtype)
            print('  Chunks:', obj.chunks)
            print('  Compression:', obj.compression)
        if len(obj.attrs):
            print('  Attributes:', list(obj.attrs.keys()))

    with h5py.File(path, 'r') as f:
        print('Root keys:', list(f.keys()))
        print('Root attributes:', list(f.attrs.keys()))
        f.visititems(inspect)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DATASETS / 'Polzmer_WMNMA')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--file', type=Path, help='Explicit NHF path')
    selection.add_argument('--all', action='store_true', help='Inspect all NHF files')
    args = parser.parse_args()
    files = [args.file] if args.file else sorted(args.data_dir.glob('*.nhf'))
    if not files:
        parser.error(f'No NHF files found in {args.data_dir}')
    for path in files if args.all else files[:1]:
        inspect_file(path)
        print()


if __name__ == '__main__':
    main()
