"""Print measurement metadata and signal attributes without reading signal arrays."""
from pathlib import Path
import argparse
import h5py

DATASETS = Path(__file__).resolve().parents[1]
PREFIXES = ('measurement_', 'rect_', 'scan_', 'wavemode_',
            'spm_probe_calibration_', 'spm_probe_model_')
GROUP_SIGNAL_KEYS = ('signal_name', 'signal_unit', 'signal_data_pattern',
                     'signal_calibration_unit')
SIGNAL_KEYS = ('signal_name', 'signal_unit', 'signal_id', 'signal_data_pattern',
               'signal_data_source', 'signal_calibration_unit',
               'signal_calibration_min', 'signal_calibration_max',
               'dataset_block_size_source')


def inspect_file(path):
    print('File:', path.name)
    with h5py.File(path, 'r') as f:
        group = f['group_0000']
        print('\n=== Measurement Metadata ===')
        for key, value in group.attrs.items():
            if key.startswith(PREFIXES):
                print(f'{key}: {value}')
        print('\n=== Group-level Signals ===')
        for name, obj in group.items():
            if isinstance(obj, h5py.Dataset) and 'signal_name' in obj.attrs:
                print(f'\n{name}')
                print('  Shape:', obj.shape)
                for key in GROUP_SIGNAL_KEYS:
                    print(f'  {key}: {obj.attrs.get(key)}')
        for name, subgroup in group.items():
            if not isinstance(subgroup, h5py.Group):
                continue
            print(f'\n=== {name} ===')
            for key, value in subgroup.attrs.items():
                print(f'{key}: {value}')
            for ds_name, ds in subgroup.items():
                if not isinstance(ds, h5py.Dataset) or 'signal_name' not in ds.attrs:
                    continue
                print(f'\n[Dataset] {ds_name}')
                print('  Shape:', ds.shape)
                print('  Dtype:', ds.dtype)
                for key in SIGNAL_KEYS:
                    if key in ds.attrs:
                        print(f'  {key}: {ds.attrs[key]}')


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
