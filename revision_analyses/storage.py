"""Check local private inputs against the public field definitions."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def external(path):
    resolved = Path(path).expanduser().resolve()
    if resolved.is_relative_to(ROOT):
        raise ValueError("Use a directory outside the repository.")
    return resolved


def private_file(folder, name):
    directory = external(folder)
    path = external(directory / name)
    if not path.is_file() or path.parent != directory:
        raise ValueError("A required file is missing or points outside its directory.")
    return path


def locations(inputs, outputs, items=None):
    data, dest = external(inputs), external(outputs)
    scales = external(items) if items is not None else None
    for folder in (data, scales):
        if folder is None:
            continue
        if not folder.is_dir():
            raise ValueError("The private input directory is unavailable.")
        if dest.is_relative_to(folder) or folder.is_relative_to(dest):
            raise ValueError("Use separate input and output directories.")
    if dest.exists():
        raise ValueError("Choose a new output directory.")
    return data, dest, scales


def read_matrix(directory, key):
    schema = json.loads((ROOT / "docs" / "input_schema.json").read_text(encoding="utf-8"))
    types = schema[key]["dtypes"]
    path = private_file(directory, key + ".csv")
    try:
        frame = pd.read_csv(path, float_precision="round_trip", index_col=False)
        if list(frame.columns) != list(types) + ["target_label"]:
            raise ValueError
        label = frame.pop("target_label")
        if not label.isin([0, 1]).all() or frame.shape != (135, 25):
            raise ValueError
        if not np.isfinite(frame.to_numpy(dtype=float)).all():
            raise ValueError
        typed = frame.astype(types)
        if not np.array_equal(frame.to_numpy(), typed.to_numpy()):
            raise ValueError
        return typed, label.to_numpy(dtype=int)
    except Exception:
        raise ValueError("Invalid columns or values in a private matrix.") from None


def read_items(directory, total, count):
    names = {"Vanderbilt_Toplam": "vanderbilt_items.csv", "BCDO_Toplam": "bcdo_items.csv"}
    columns = [f"Soru{i}" for i in range(1, count + 1)]
    try:
        data = pd.read_csv(private_file(directory, names[total]), index_col=False)
        if list(data.columns) != columns or data.shape != (135, count):
            raise ValueError
        values = data.to_numpy(dtype=float)
        if not np.isfinite(values).all() or not np.array_equal(values, np.floor(values)):
            raise ValueError
        return values.astype(int)
    except Exception:
        raise ValueError("Invalid item file. Supply only the scored item columns.") from None
