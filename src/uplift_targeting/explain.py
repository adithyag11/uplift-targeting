"""Explainability (FR-11): which customer traits drive predicted uplift, and plain-language
profiles of the most persuadable customers and the 'sleeping dogs' (negative predicted uplift).

Uplift models are built from several sub-models, so SHAP is run on a *surrogate*: a LightGBM
regressor trained to reproduce the chosen model's predicted uplift. The surrogate's R^2 says how
faithfully it mimics the real model; SHAP values are only trustworthy when that is high.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import r2_score

from . import config
from .features import FEATURE_LABELS


def fit_surrogate(X: pd.DataFrame, uplift: np.ndarray, seed: int = config.SEED):
    """Fit a surrogate model of predicted uplift; returns (model, in-sample R^2)."""
    m = LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=50,
        random_state=seed,
        verbose=-1,
    )
    m.fit(X, uplift)
    return m, float(r2_score(uplift, m.predict(X)))


def shap_values(surrogate, X: pd.DataFrame) -> pd.DataFrame:
    """SHAP values of the surrogate, one column per feature (units: uplift)."""
    import shap

    sv = shap.TreeExplainer(surrogate).shap_values(X)
    return pd.DataFrame(sv, columns=X.columns, index=X.index)


def shap_importance(sv: pd.DataFrame) -> pd.DataFrame:
    """Mean |SHAP| per feature, largest first, with readable labels."""
    imp = sv.abs().mean().sort_values(ascending=False)
    return pd.DataFrame(
        {
            "feature": imp.index,
            "label": [FEATURE_LABELS.get(f, f) for f in imp.index],
            "mean_abs_shap": imp.to_numpy(),
        }
    )


def shap_direction(sv: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    """Correlation between each feature and its SHAP value: + means 'more of this raises uplift'."""
    rows = []
    for f in X.columns:
        x, s = X[f].to_numpy(float), sv[f].to_numpy(float)
        r = np.corrcoef(x, s)[0, 1] if x.std() > 0 and s.std() > 0 else 0.0
        rows.append({"feature": f, "direction": r})
    return pd.DataFrame(rows)


def segment_profile(frame: pd.DataFrame, mask: np.ndarray) -> pd.DataFrame:
    """Compare a group of customers with everyone on the raw traits."""
    g, all_ = frame[mask], frame
    rows = []
    for col, label in [
        ("recency", "Months since last purchase"),
        ("history", "Spend in past year ($)"),
    ]:
        rows.append(
            {"trait": label, "group": g[col].mean(), "everyone": all_[col].mean(), "kind": "mean"}
        )
    for col, label in [
        ("mens", "Bought men's items"),
        ("womens", "Bought women's items"),
        ("newbie", "New customer"),
    ]:
        rows.append(
            {"trait": label, "group": g[col].mean(), "everyone": all_[col].mean(), "kind": "share"}
        )
    for col in ("zip_code", "channel"):
        for lvl in sorted(all_[col].unique()):
            rows.append(
                {
                    "trait": f"{col.replace('_', ' ').capitalize()}: {lvl}",
                    "group": (g[col] == lvl).mean(),
                    "everyone": (all_[col] == lvl).mean(),
                    "kind": "share",
                }
            )
    out = pd.DataFrame(rows)
    out["ratio"] = out["group"] / out["everyone"].replace(0, np.nan)
    return out


def describe_profile(profile: pd.DataFrame, name: str, n_traits: int = 4) -> str:
    """Turn a :func:`segment_profile` table into one or two plain-English sentences."""
    p = profile.copy()
    p["gap"] = (p["ratio"] - 1).abs()
    p = p.sort_values("gap", ascending=False).head(n_traits)
    parts = []
    for _, r in p.iterrows():
        if r["kind"] == "mean":
            unit = "$" if "$" in r["trait"] else ""
            parts.append(
                f"{r['trait'].lower()} averages {unit}{r['group']:,.0f} vs {unit}{r['everyone']:,.0f} overall"
            )
        else:
            parts.append(f"{r['group']:.0%} are '{r['trait']}' (vs {r['everyone']:.0%} overall)")
    return f"{name}: " + "; ".join(parts) + "."
