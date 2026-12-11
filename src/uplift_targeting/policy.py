"""Two-treatment targeting policy (FR-08): for each customer pick Men's email, Women's email or
no email, whichever has the highest expected incremental profit.

Expected incremental profit of emailing customer i with campaign c:

    profit_ic = uplift_ic x AOV x margin  -  discount x AOV x P(buy | emailed with c)_i  -  send cost

The middle term is the coupon cost: a discount in the email is paid to *every* emailed customer
who buys, including those who would have bought anyway. With ``discount = 0`` this reduces to the
proposal's formula ``uplift x AOV x margin - cost``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def average_order_value(df: pd.DataFrame) -> float:
    """Mean spend among customers who bought (computed on the training data)."""
    buyers = df[df["conversion"] == 1]
    return float(buyers["spend"].mean())


def expected_profit(
    uplift: np.ndarray,
    aov: float,
    margin: float,
    cost: float,
    discount: float = 0.0,
    p_buy: np.ndarray | float = 0.0,
) -> np.ndarray:
    """Expected incremental profit per customer of sending one email (see module docstring)."""
    uplift = np.asarray(uplift, float)
    return uplift * aov * margin - discount * aov * np.asarray(p_buy, float) - cost


def recommend(
    uplift_mens: np.ndarray,
    uplift_womens: np.ndarray,
    aov: float,
    margin: float = config.DEFAULT_MARGIN,
    cost: float = config.DEFAULT_COST_PER_EMAIL,
    max_contacts: int | None = None,
    discount: float = 0.0,
    p_buy_mens: np.ndarray | float = 0.0,
    p_buy_womens: np.ndarray | float = 0.0,
) -> pd.DataFrame:
    """Recommend a campaign per customer.

    The best campaign is the one with higher expected profit. A customer is contacted only if that
    profit is positive and they rank within ``max_contacts`` (if given) by expected profit.

    Returns a frame with: uplift_mens, uplift_womens, best_campaign, best_uplift,
    expected_profit, rank (1 = most profitable), contact (bool) and recommendation
    ('mens', 'womens' or 'none').
    """
    um, uw = np.asarray(uplift_mens, float), np.asarray(uplift_womens, float)
    pm = expected_profit(um, aov, margin, cost, discount, p_buy_mens)
    pw = expected_profit(uw, aov, margin, cost, discount, p_buy_womens)
    best = np.where(pm >= pw, "mens", "womens")
    best_uplift = np.where(pm >= pw, um, uw)
    profit = np.maximum(pm, pw)
    order = np.argsort(-profit, kind="mergesort")
    rank = np.empty(len(profit), dtype=int)
    rank[order] = np.arange(1, len(profit) + 1)
    contact = profit > 0
    if max_contacts is not None:
        contact &= rank <= max_contacts
    return pd.DataFrame(
        {
            "uplift_mens": um,
            "uplift_womens": uw,
            "best_campaign": best,
            "best_uplift": best_uplift,
            "expected_profit": profit,
            "rank": rank,
            "contact": contact,
            "recommendation": np.where(contact, best, "none"),
        }
    )


def deciles(score: np.ndarray) -> np.ndarray:
    """Decile 1 = top 10% by score."""
    score = np.asarray(score, float)
    order = np.argsort(-score, kind="mergesort")
    d = np.empty(len(score), dtype=int)
    d[order] = np.arange(len(score)) * 10 // len(score) + 1
    return d
