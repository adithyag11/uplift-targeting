"""Randomisation checks (FR-03) and the average-treatment-effect readout (FR-04)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import config


def standardized_mean_difference(a: np.ndarray, b: np.ndarray) -> float:
    """Standardised mean difference with pooled SD. |SMD| < 0.1 is the usual 'balanced' bar."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    if pooled == 0:
        return 0.0
    return float((a.mean() - b.mean()) / pooled)


def balance_table(df: pd.DataFrame) -> pd.DataFrame:
    """SMD of every numeric feature and one-hot level, each campaign arm vs control.

    Also an ANOVA (numeric) or chi-square (categorical) p-value across all three arms.
    """
    rows = []
    arm = df[config.TREATMENT_COL]
    ctrl = df[arm == config.CONTROL]
    for col in config.NUMERIC_FEATURES:
        groups = [df.loc[arm == a, col] for a in config.ARMS]
        p = stats.f_oneway(*groups).pvalue
        rows.append(
            {
                "feature": col,
                "type": "numeric",
                "mean_control": ctrl[col].mean(),
                "mean_mens": df.loc[arm == config.MENS, col].mean(),
                "mean_womens": df.loc[arm == config.WOMENS, col].mean(),
                "smd_mens": standardized_mean_difference(
                    df.loc[arm == config.MENS, col], ctrl[col]
                ),
                "smd_womens": standardized_mean_difference(
                    df.loc[arm == config.WOMENS, col], ctrl[col]
                ),
                "p_value": p,
            }
        )
    for col in config.CATEGORICAL_FEATURES:
        p = stats.chi2_contingency(pd.crosstab(df[col], arm)).pvalue
        for lvl in sorted(df[col].unique()):
            ind = (df[col] == lvl).astype(float)
            rows.append(
                {
                    "feature": f"{col}={lvl}",
                    "type": "categorical",
                    "mean_control": ind[arm == config.CONTROL].mean(),
                    "mean_mens": ind[arm == config.MENS].mean(),
                    "mean_womens": ind[arm == config.WOMENS].mean(),
                    "smd_mens": standardized_mean_difference(
                        ind[arm == config.MENS], ind[arm == config.CONTROL]
                    ),
                    "smd_womens": standardized_mean_difference(
                        ind[arm == config.WOMENS], ind[arm == config.CONTROL]
                    ),
                    "p_value": p,
                }
            )
    out = pd.DataFrame(rows)
    out["balanced"] = (out[["smd_mens", "smd_womens"]].abs() < 0.1).all(axis=1)
    return out


def arm_sizes(df: pd.DataFrame) -> pd.DataFrame:
    """Count per arm and a chi-square goodness-of-fit test against an equal 1/3 split."""
    counts = df[config.TREATMENT_COL].value_counts().reindex(config.ARMS)
    p = stats.chisquare(counts.to_numpy()).pvalue
    return (
        pd.DataFrame({"arm": counts.index, "n": counts.to_numpy(), "share": counts / counts.sum()})
        .assign(equal_split_p_value=p)
        .reset_index(drop=True)
    )


def diff_in_means(y_t: np.ndarray, y_c: np.ndarray, alpha: float = 0.05) -> dict[str, float]:
    """Difference in means with a Welch (unequal-variance) confidence interval.

    For a binary outcome this is the usual two-proportion z-interval to within rounding.
    """
    y_t, y_c = np.asarray(y_t, float), np.asarray(y_c, float)
    diff = y_t.mean() - y_c.mean()
    v_t, v_c = y_t.var(ddof=1) / len(y_t), y_c.var(ddof=1) / len(y_c)
    se = np.sqrt(v_t + v_c)
    if se > 0:
        dof = (v_t + v_c) ** 2 / (v_t**2 / (len(y_t) - 1) + v_c**2 / (len(y_c) - 1))
        q = stats.t.ppf(1 - alpha / 2, dof)
        p = 2 * stats.t.sf(abs(diff / se), dof)
    else:  # e.g. a small segment where nobody bought in either group
        q, p = 0.0, float("nan")
    return {
        "mean_treated": y_t.mean(),
        "mean_control": y_c.mean(),
        "ate": diff,
        "ci_low": diff - q * se,
        "ci_high": diff + q * se,
        "relative_lift": diff / y_c.mean() if y_c.mean() else float("nan"),
        "p_value": p,
        "n_treated": len(y_t),
        "n_control": len(y_c),
    }


def ate_table(df: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """ATE of each campaign vs no email, and Men's vs Women's, on every outcome."""
    arm = df[config.TREATMENT_COL]
    comparisons = [
        ("Men's vs No email", config.MENS, config.CONTROL),
        ("Women's vs No email", config.WOMENS, config.CONTROL),
        ("Men's vs Women's", config.MENS, config.WOMENS),
    ]
    rows = []
    for name, a, b in comparisons:
        for outcome in config.OUTCOMES:
            r = diff_in_means(df.loc[arm == a, outcome], df.loc[arm == b, outcome], alpha)
            rows.append({"comparison": name, "outcome": outcome, **r})
    return pd.DataFrame(rows)


def segment_ate(df: pd.DataFrame, by: str, outcome: str = "conversion") -> pd.DataFrame:
    """ATE of each campaign within each level of ``by`` (e.g. 'mens', 'channel')."""
    rows = []
    for lvl, g in df.groupby(by):
        arm = g[config.TREATMENT_COL]
        for key, a in config.CAMPAIGNS.items():
            r = diff_in_means(g.loc[arm == a, outcome], g.loc[arm == config.CONTROL, outcome])
            rows.append({by: lvl, "campaign": key, **r})
    return pd.DataFrame(rows)
