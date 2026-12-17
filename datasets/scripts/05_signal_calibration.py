"""Inspect NHF signal calibration metadata and raw waveform statistics.

Place in datasets/scripts/.

No unverified count-to-physical-unit conversion is applied.
"""

from pathlib import Path
import argparse
import math

import h5py
import numpy as np


DATASETS = Path(__file__).resolve().parents[1]

SIGNAL_ID = "fast_in_deflection_16bit"

PROBE_KEYS = (
    "spm_probe_calibration_deflection_sensitivity",
    "spm_probe_calibration_spring_constant",
    "spm_probe_calibration_resonance_frequency",
    "spm_probe_calibration_q_factor",
    "wavemode_frequency",
    "wavemode_amplitude_value",
    "wavemode_amplitude_unit",
    "wavemode_free_wave_amplitude_correction",
    "wavemode_free_wave_phase_delay",
)


def text(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def format_value(value):
    if isinstance(value, np.ndarray):
        if value.size > 64:
            return (
                f"array(shape={value.shape}, "
                f"dtype={value.dtype})"
            )
        return np.array2string(value)

    return text(value)


def print_attributes(obj):
    for key, value in sorted(obj.attrs.items()):
        print(f"  {key}: {format_value(value)}")


def print_statistics(raw):
    raw = np.asarray(raw, dtype=np.float64)

    if raw.size == 0:
        print("  Empty signal")
        return

    print(f"  min: {raw.min():.8g}")
    print(f"  max: {raw.max():.8g}")
    print(f"  mean: {raw.mean():.8g}")
    print(f"  std: {raw.std():.8g}")
    print(f"  peak-to-peak: {np.ptp(raw):.8g}")


def inspect_signal(ds):
    print(f"\n[Signal] {ds.name}")
    print(f"  shape: {ds.shape}")
    print(f"  dtype: {ds.dtype}")
    print(f"  chunks: {ds.chunks}")

    print("\n  Attributes:")
    print_attributes(ds)

    if np.issubdtype(ds.dtype, np.integer):
        limits = np.iinfo(ds.dtype)

        print("\n  Integer storage range:")
        print(f"  dtype_min: {limits.min}")
        print(f"  dtype_max: {limits.max}")

    print("\n  Calibration attributes:")

    found = False

    for key, value in sorted(ds.attrs.items()):
        if any(
            term in key.lower()
            for term in (
                "calibration",
                "mapping",
                "scale",
                "offset",
                "unit",
                "range",
                "factor",
            )
        ):
            print(f"  {key}: {format_value(value)}")
            found = True

    if not found:
        print("  No calibration attributes found.")


def inspect_calibration_objects(file):
    print("\n=== Calibration-related HDF5 objects ===")

    keywords = (
        "calibration",
        "mapping",
        "conversion",
        "sensitivity",
    )

    def visitor(name, obj):
        labels = [name]

        for key, value in obj.attrs.items():
            if isinstance(value, (str, bytes, np.bytes_)):
                labels.append(text(value))

        if not any(
            term in label.lower()
            for label in labels
            for term in keywords
        ):
            return

        print(f"\n[Object] /{name}")
        print(f"  type: {type(obj).__name__}")

        print_attributes(obj)

        if isinstance(obj, h5py.Dataset):
            print(f"  shape: {obj.shape}")
            print(f"  dtype: {obj.dtype}")

            # Read only small calibration datasets.
            if obj.size <= 64:
                print(f"  values: {format_value(obj[()])}")

    file.visititems(visitor)


def inspect_probe(group):
    print("\n=== Probe and WaveMode calibration ===")

    for key in PROBE_KEYS:
        value = group.attrs.get(key)

        if value is not None:
            print(f"{key}: {format_value(value)}")

    sensitivity = group.attrs.get(
        "spm_probe_calibration_deflection_sensitivity"
    )

    spring_constant = group.attrs.get(
        "spm_probe_calibration_spring_constant"
    )

    if sensitivity is not None:
        sensitivity = float(sensitivity)

        print(
            "\nDeflection sensitivity "
            "(assuming metadata unit is m/V):"
        )
        print(f"  {sensitivity:.10g} m/V")
        print(f"  {sensitivity * 1e9:.8g} nm/V")

    if sensitivity is not None and spring_constant is not None:
        spring_constant = float(spring_constant)

        print("\nConditional static force conversion:")
        print(f"  spring constant: {spring_constant:.8g} N/m")
        print(
            f"  k * sensitivity: "
            f"{spring_constant * sensitivity * 1e9:.8g} nN/V"
        )
        print("  This is not a reconstructed interaction force.")


def inspect_reference(group):
    print("\n=== Reference signals ===")

    reference_length = None

    for obj in group.values():
        if not isinstance(obj, h5py.Dataset):
            continue

        name = text(obj.attrs.get("signal_name", ""))

        if "free wave" not in name.lower():
            continue

        inspect_signal(obj)

        if obj.size <= 100_000:
            print("\n  Raw statistics:")
            print_statistics(obj[()])

        if name == "WaveMode Free Wave":
            if obj.ndim != 1:
                raise ValueError(
                    f"Unexpected reference shape: {obj.shape}"
                )

            reference_length = obj.size

    return reference_length


def inspect_segment(group, reference_length, args):
    segment = text(group.attrs.get("segment_name", ""))

    print(f"\n=== Segment: {segment} ({group.name}) ===")

    matches = [
        obj
        for obj in group.values()
        if isinstance(obj, h5py.Dataset)
        and text(obj.attrs.get("signal_id", "")) == SIGNAL_ID
    ]

    if len(matches) != 1:
        raise ValueError(
            f"{group.name}: expected one {SIGNAL_ID}, "
            f"found {len(matches)}"
        )

    ds = matches[0]

    inspect_signal(ds)

    dims = np.asarray(
        group.attrs["rect_axis_size"],
        dtype=np.int64,
    ).ravel()

    if dims.size != 2 or np.any(dims <= 0):
        raise ValueError(f"Invalid rect_axis_size: {dims}")

    n_positions = math.prod(map(int, dims))

    if ds.ndim != 1 or ds.size % n_positions != 0:
        raise ValueError(
            f"Cannot divide {ds.shape} into "
            f"{n_positions} waveform blocks"
        )

    length = ds.size // n_positions

    print("\n  Waveform structure:")
    print(f"  positions: {n_positions:,}")
    print(f"  samples per waveform: {length}")

    if length <= 0:
        raise ValueError("Empty waveform block")

    if reference_length is not None:
        if length != reference_length:
            print("  WARNING: reference length mismatch")

    if ds.chunks != (length,):
        print("  WARNING: chunk size differs from waveform length")

    if args.indices is not None:
        indices = args.indices
    else:
        rng = np.random.default_rng(args.seed)

        indices = sorted(
            rng.choice(
                n_positions,
                size=min(args.n_curves, n_positions),
                replace=False,
            ).tolist()
        )

    for i in indices:
        if not 0 <= i < n_positions:
            raise ValueError(f"Invalid waveform index: {i}")

        # Read one waveform only.
        raw = ds[i * length:(i + 1) * length]

        print(f"\n  [Waveform block {i}]")
        print_statistics(raw)


def inspect_file(path, args):
    print(f"\nFile: {path.resolve()}")

    with h5py.File(path, "r") as file:
        group = file["group_0000"]

        print("\n=== Root attributes ===")
        print_attributes(file)

        inspect_probe(group)

        reference_length = inspect_reference(group)

        segments = [
            obj
            for obj in group.values()
            if isinstance(obj, h5py.Group)
            and text(obj.attrs.get("segment_id", ""))
            in ("scan_forward", "scan_backward")
        ]

        if not segments:
            raise ValueError("No scan segments found")

        for segment in segments:
            inspect_segment(segment, reference_length, args)

        inspect_calibration_objects(file)

    print("\n=== Calibration status ===")
    print("Raw waveform structure inspected.")
    print("Calibration metadata extracted.")
    print("Count-to-physical-unit mapping is not yet verified.")
    print("No calibrated waveform was generated.")

    print(f"\nCompleted: {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATASETS / "Polzmer_WMNMA",
    )

    selection = parser.add_mutually_exclusive_group()

    selection.add_argument("--file", type=Path)
    selection.add_argument("--all", action="store_true")

    parser.add_argument("--n-curves", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--indices", nargs="+", type=int)

    args = parser.parse_args()

    if not 1 <= args.n_curves <= 30:
        parser.error("--n-curves must be between 1 and 30")

    if args.indices is not None and len(args.indices) > 30:
        parser.error("Select at most 30 waveform blocks")

    if args.seed < 0:
        parser.error("--seed must be nonnegative")

    files = (
        [args.file]
        if args.file
        else sorted(args.data_dir.glob("*.nhf"))
    )

    if not files:
        parser.error(f"No NHF files found in {args.data_dir}")

    for path in files if args.all else files[:1]:
        inspect_file(path, args)


if __name__ == "__main__":
    main()