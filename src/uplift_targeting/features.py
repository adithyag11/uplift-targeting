"""Feature encoding, train/test split and per-campaign subsets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config

CATEGORY_LEVELS: dict[str, list[str]] = {
    "zip_code": ["Urban", "Suburban", "Rural"],
    "channel": ["Phone", "Web", "Multichannel"],
    "history_segment": [
        "1) $0 - $100",
        "2) $100 - $200",
        "3) $200 - $350",
        "4) $350 - $500",
        "5) $500 - $750",
        "6) $750 - $1,000",
        "7) $1,000 +",
    ],
}


def _dummy_name(col: str, level: str) -> str:
    """Model-safe column name (LightGBM rejects '$', ',' and similar in feature names)."""
    if col == "history_segment":
        return f"history_segment_{level.split(')')[0]}"
    return f"{col}_{level.lower()}"


FEATURE_LABELS: dict[str, str] = {
    "recency": "Months since last purchase",
    "history": "Spend in past year ($)",
    "mens": "Bought men's items",
    "womens": "Bought women's items",
    "newbie": "New customer",
    **{
        _dummy_name(col, lvl): f"{col.replace('_', ' ').capitalize()}: {lvl}"
        for col, levels in CATEGORY_LEVELS.items()
        for lvl in levels
    },
}


def feature_names() -> list[str]:
    """Column names produced by :func:`encode`, in a fixed order."""
    names = list(config.NUMERIC_FEATURES)
    for col, levels in CATEGORY_LEVELS.items():
        names += [_dummy_name(col, lvl) for lvl in levels]
    return names


def encode(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode categorical columns with a fixed set of levels.

    Using fixed levels (not ``pd.get_dummies`` on whatever is present) means a single
    customer typed into the app gets exactly the same columns as the training data.
    """
    out = df[config.NUMERIC_FEATURES].astype(float).copy()
    for col, levels in CATEGORY_LEVELS.items():
        unknown = set(df[col].unique()) - set(levels)
        if unknown:
            raise ValueError(f"Unknown levels in '{col}': {sorted(unknown)}")
        for lvl in levels:
            out[_dummy_name(col, lvl)] = (df[col] == lvl).astype(float)
    return out[feature_names()]


def split(
    df: pd.DataFrame, test_size: float = config.TEST_SIZE, seed: int = config.SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """70/30 split stratified on campaign arm and conversion.

    This is the only place the test set is created; nothing downstream tunes on it.
    """
    strata = df[config.TREATMENT_COL].astype(str) + "|" + df["conversion"].astype(str)
    train, test = train_test_split(df, test_size=test_size, random_state=seed, stratify=strata)
    return train.reset_index(drop=True), test.reset_index(drop=True)


@dataclass
class CampaignData:
    """One campaign against the no-email group: features, treatment flag and outcomes."""

    campaign: str
    X: pd.DataFrame
    t: np.ndarray
    y: dict[str, np.ndarray]
    frame: pd.DataFrame


def campaign_data(df: pd.DataFrame, campaign: str) -> CampaignData:
    """Rows from ``campaign`` ('mens' or 'womens') plus the control arm."""
    arm = config.CAMPAIGNS[campaign]
    sub = df[df[config.TREATMENT_COL].isin([arm, config.CONTROL])].reset_index(drop=True)
    t = (sub[config.TREATMENT_COL] == arm).astype(int).to_numpy()
    y = {o: sub[o].to_numpy() for o in config.OUTCOMES}
    return CampaignData(campaign=campaign, X=encode(sub), t=t, y=y, frame=sub)
