"""Load, validate and clean the Hillstrom email experiment data (FR-01)."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

from . import config

EXPECTED_SCHEMA: dict[str, str] = {
    "recency": "int",
    "history_segment": "str",
    "history": "float",
    "mens": "int",
    "womens": "int",
    "zip_code": "str",
    "newbie": "int",
    "channel": "str",
    "segment": "str",
    "visit": "int",
    "conversion": "int",
    "spend": "float",
}

ALLOWED_VALUES: dict[str, set] = {
    "mens": {0, 1},
    "womens": {0, 1},
    "newbie": {0, 1},
    "visit": {0, 1},
    "conversion": {0, 1},
    "zip_code": {"Urban", "Suburban", "Surburban", "Rural"},
    "channel": {"Phone", "Web", "Multichannel"},
    "segment": set(config.ARMS),
}


class DataValidationError(ValueError):
    """Raised when the input data does not match the expected Hillstrom schema."""


def download_hillstrom(path: Path = config.HILLSTROM_CSV, url: str = config.HILLSTROM_URL) -> Path:
    """Download the Hillstrom CSV to ``path`` if it is not already there."""
    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        urllib.request.urlretrieve(url, path)
    except Exception:  # fall back to the scikit-uplift mirror
        from sklift.datasets import fetch_hillstrom

        bunch = fetch_hillstrom(return_X_y_t=False)
        df = pd.concat([bunch.data, bunch.treatment, bunch.target], axis=1)
        df.to_csv(path, index=False)
    return path


def validate(df: pd.DataFrame) -> None:
    """Check columns, types, nulls, value ranges and outcome consistency.

    Raises:
        DataValidationError: with a message listing every problem found.
    """
    problems: list[str] = []

    missing = [c for c in EXPECTED_SCHEMA if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing columns: {missing}")

    nulls = df[list(EXPECTED_SCHEMA)].isna().sum()
    if nulls.any():
        problems.append(f"Null values found: {nulls[nulls > 0].to_dict()}")

    for col, kind in EXPECTED_SCHEMA.items():
        s = df[col].dropna()
        if kind in ("int", "float") and not pd.api.types.is_numeric_dtype(s):
            problems.append(f"Column '{col}' should be numeric, got {df[col].dtype}")
        if kind == "int" and pd.api.types.is_numeric_dtype(s) and not (s % 1 == 0).all():
            problems.append(f"Column '{col}' should hold whole numbers")

    for col, allowed in ALLOWED_VALUES.items():
        bad = set(df[col].dropna().unique()) - allowed
        if bad:
            problems.append(f"Column '{col}' has unexpected values: {sorted(map(str, bad))}")

    for col in ("recency", "history", "spend"):
        if pd.api.types.is_numeric_dtype(df[col]) and (df[col] < 0).any():
            problems.append(f"Column '{col}' has negative values")

    if not problems:
        if ((df["conversion"] == 1) & (df["visit"] == 0)).any():
            problems.append("Some rows convert without visiting")
        if ((df["spend"] > 0) & (df["conversion"] == 0)).any():
            problems.append("Some rows have spend > 0 without a conversion")

    if problems:
        raise DataValidationError("Data validation failed:\n  - " + "\n  - ".join(problems))


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix known issues and add a stable customer id.

    * The raw file spells 'Suburban' as 'Surburban'.
    * ``history_segment`` labels such as '1) $0 - $100' are kept as ordered categories.
    """
    out = df.copy()
    out["zip_code"] = out["zip_code"].replace({"Surburban": "Suburban"})
    out["history_segment"] = out["history_segment"].str.strip()
    out.insert(0, "customer_id", [f"C{i:05d}" for i in range(1, len(out) + 1)])
    for col in ("recency", "mens", "womens", "newbie", "visit", "conversion"):
        out[col] = out[col].astype(int)
    for col in ("history", "spend"):
        out[col] = out[col].astype(float)
    return out


def load_hillstrom(path: Path | str | None = None, download: bool = True) -> pd.DataFrame:
    """Load, validate and clean the Hillstrom dataset in one call."""
    path = Path(path) if path is not None else config.HILLSTROM_CSV
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"{path} not found. Run `make data` to download it.")
        download_hillstrom(path)
    df = pd.read_csv(path)
    validate(df)
    return clean(df)
