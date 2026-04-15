from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np


DEFAULT_DATASETS = {
    "pusht_expert_train.h5": "pusht/pusht_expert_train.h5",
    "tworoom.h5": "tworoom/tworoom.h5",
    "cube_single_expert.h5": "ogbench/cube_single_expert.h5",
    "reacher.h5": "dmc/reacher.h5",
}


def format_attrs(attrs: h5py.AttributeManager) -> str:
    keys = list(attrs.keys())
    if not keys:
        return ""
    return " attrs=" + repr({key: attrs[key] for key in keys})


def normalize_scalar(value: object) -> object:
    if isinstance(value, np.generic):
        return normalize_scalar(value.item())
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def format_sample_value(value: object) -> str:
    value = normalize_scalar(value)
    if isinstance(value, np.ndarray):
        with np.printoptions(edgeitems=2, threshold=12, linewidth=120, suppress=True):
            values = np.array2string(value, separator=", ")
        return f"array(shape={value.shape}, dtype={value.dtype}, values={values})"
    return repr(value)


def format_dataset_sample(dataset: h5py.Dataset) -> str:
    if dataset.size == 0:
        return " sample=<empty dataset>"

    try:
        if dataset.ndim == 0:
            return f" sample={format_sample_value(dataset[()])}"
        return f" sample[0]={format_sample_value(dataset[0])}"
    except Exception as exc:
        error = " ".join(str(exc).split())
        return f" sample=<unavailable: {type(exc).__name__}: {error}>"


def walk_group(group: h5py.Group, indent: int = 0) -> Iterable[str]:
    prefix = "  " * indent
    for name, item in group.items():
        if isinstance(item, h5py.Group):
            yield f"{prefix}{name}/ [group]{format_attrs(item.attrs)}"
            yield from walk_group(item, indent + 1)
            continue

        if isinstance(item, h5py.Dataset):
            yield (
                f"{prefix}{name} [dataset] "
                f"shape={item.shape} dtype={item.dtype}"
                f"{format_dataset_sample(item)}{format_attrs(item.attrs)}"
            )


def inspect_file(path: Path) -> str:
    lines = [f"# {path}"]
    with h5py.File(path, "r") as handle:
        file_attrs = format_attrs(handle.attrs)
        lines.append(f"/ [file]{file_attrs}")
        lines.extend(walk_group(handle, indent=1))
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Print the HDF5 layout of the default STABLEWM_HOME datasets."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(os.environ.get("STABLEWM_HOME", "/workspace/data/STABLEWM_HOME")),
        help="Root directory containing the pusht/tworoom/ogbench/dmc dataset folders.",
    )
    parser.add_argument(
        "--dataset",
        action="append",
        choices=sorted(DEFAULT_DATASETS),
        help="Only inspect specific dataset file names. Can be passed multiple times.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    selected = args.dataset or list(DEFAULT_DATASETS.keys())

    missing = []
    outputs = []
    for dataset_name in selected:
        path = args.root / DEFAULT_DATASETS[dataset_name]
        if not path.exists():
            missing.append(path)
            continue
        outputs.append(inspect_file(path))

    if outputs:
        print("\n\n".join(outputs))

    if missing:
        print("\nMissing files:", *[str(path) for path in missing], sep="\n")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
