"""Profit simulator (FR-10).

Each strategy is a ranking of customers plus the campaign each would get if contacted. For every
contact share from 0% to 100% the simulator estimates, from the *observed* outcomes of the
randomised test set, how many extra conversions and how much extra revenue that targeting would
have produced:

    incremental_c = n_c x (mean outcome of emailed-with-c customers in the contacted group
                           - mean outcome of no-email customers in the same group)

summed over campaigns c. Because assignment was random, the no-email customers inside any group
picked by a model are a fair stand-in for what the emailed ones would have done anyway.

A discount in the email costs ``discount x revenue of emailed buyers`` (paid to everyone who buys,
including those who would have bought anyway), so each curve also tracks the full-price revenue
the contacted group generates when emailed:

    profit(share) = incremental revenue x margin
                    - discount x revenue of the emailed group
                    - contacts x send cost per email

Curves depend on the economics only through the ranking (discount / margin), so the app computes
them once per ratio and re-prices them instantly when sliders move.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config

SHARES = np.round(np.linspace(0, 1, 101), 2)


@dataclass
class Strategy:
    name: str
    score: np.ndarray  # higher = contact first
    campaign: np.ndarray  # 'mens' or 'womens' for each customer


def _arm_codes(arm: pd.Series | np.ndarray) -> np.ndarray:
    """0 = no email, 1 = Men's, 2 = Women's."""
    a = np.asarray(arm)
    return np.select([a == config.MENS, a == config.WOMENS], [1, 2], 0)


def incremental_curve(
    strategy: Strategy,
    arm,
    conversion,
    spend,
    shares=SHARES,
    min_cell: int = 1,
    w: np.ndarray | None = None,
) -> pd.DataFrame:
    """Incremental conversions and revenue of the contacted group, at each contact share.

    Values are totals for the evaluation sample; use :func:`price` to scale and add profit.
    ``w`` holds optional per-row bootstrap counts (the ranking and cut-offs are unchanged).
    """
    codes = _arm_codes(arm)
    conv, spend = np.asarray(conversion, float), np.asarray(spend, float)
    n = len(codes)
    w = np.ones(n) if w is None else np.asarray(w, float)
    order = np.argsort(-np.asarray(strategy.score, float), kind="mergesort")
    camp = np.where(np.asarray(strategy.campaign)[order] == "mens", 1, 2)
    codes, conv, spend, w = codes[order], conv[order], spend[order], w[order]

    cut = np.ceil(np.asarray(shares) * n).astype(int)
    totals = {
        "conv": np.zeros(len(cut)),
        "rev": np.zeros(len(cut)),
        "emailed_rev": np.zeros(len(cut)),
    }
    contacts_by_campaign = {}
    for c in (1, 2):
        assigned = camp == c
        n_assigned = np.r_[0, np.cumsum(assigned)][cut]
        treated = (assigned & (codes == c)) * w
        control = (assigned & (codes == 0)) * w
        n_t, n_c = np.r_[0, np.cumsum(treated)][cut], np.r_[0, np.cumsum(control)][cut]
        ok = (n_t >= min_cell) & (n_c >= min_cell)
        for key, y in (("conv", conv), ("rev", spend)):
            s_t = np.r_[0, np.cumsum(y * treated)][cut]
            s_c = np.r_[0, np.cumsum(y * control)][cut]
            diff = np.divide(s_t, n_t, out=np.zeros(len(cut)), where=n_t > 0) - np.divide(
                s_c, n_c, out=np.zeros(len(cut)), where=n_c > 0
            )
            totals[key] += np.where(ok, n_assigned * diff, 0.0)
            if key == "rev":
                mean_t = np.divide(s_t, n_t, out=np.zeros(len(cut)), where=n_t > 0)
                totals["emailed_rev"] += np.where(ok, n_assigned * mean_t, 0.0)
        contacts_by_campaign[c] = n_assigned
    return pd.DataFrame(
        {
            "strategy": strategy.name,
            "share": shares,
            "contacts": cut,
            "contacts_mens": contacts_by_campaign[1],
            "contacts_womens": contacts_by_campaign[2],
            "incr_conversions": totals["conv"],
            "incr_revenue": totals["rev"],
            "emailed_revenue": totals["emailed_rev"],
            "n_eval": n,
        }
    )


def random_line(everyone: pd.DataFrame, name: str = "Random / email everyone") -> pd.DataFrame:
    """Expected curve of random targeting: a straight line to the 'email everyone' point."""
    end = everyone.iloc[-1]
    out = everyone.copy()
    out["strategy"] = name
    for col in (
        "incr_conversions",
        "incr_revenue",
        "emailed_revenue",
        "contacts_mens",
        "contacts_womens",
    ):
        out[col] = out["share"] * end[col]
    return out


def price(
    curves: pd.DataFrame,
    margin: float,
    cost: float,
    population: int | None = None,
    discount: float = 0.0,
) -> pd.DataFrame:
    """Add costs and profit, scaled from the evaluation sample to ``population`` customers."""
    out = curves.copy()
    scale = 1.0 if population is None else population / out["n_eval"]
    for col in (
        "contacts",
        "contacts_mens",
        "contacts_womens",
        "incr_conversions",
        "incr_revenue",
        "emailed_revenue",
    ):
        out[col] = out[col] * scale
    out["send_cost"] = out["contacts"] * cost
    out["discount_cost"] = out["emailed_revenue"] * discount
    out["email_cost"] = out["send_cost"] + out["discount_cost"]
    out["incr_gross_profit"] = out["incr_revenue"] * margin
    out["incr_profit"] = out["incr_gross_profit"] - out["email_cost"]
    return out


def best_share(priced: pd.DataFrame, strategy: str, max_share: float = 1.0) -> pd.Series:
    """Row of the profit-maximising contact share for one strategy, within a contact limit."""
    s = priced[(priced["strategy"] == strategy) & (priced["share"] <= max_share + 1e-9)]
    return s.loc[s["incr_profit"].idxmax()]


def _best(score_m: np.ndarray, score_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.maximum(score_m, score_w), np.where(score_m >= score_w, "mens", "womens")


def build_strategies(
    preds: pd.DataFrame,
    best_average_campaign: str,
    seed: int = config.SEED,
    discount_ratio: float = 0.0,
    aov: float = 1.0,
) -> list[Strategy]:
    """Standard strategies from a frame with columns uplift_mens, uplift_womens,
    response_mens, response_womens (and optionally spend_uplift_mens/_womens).

    The uplift strategies rank by expected profit, which (dividing by AOV x margin and dropping the
    constant send cost) is ``uplift - (discount / margin) x P(buy | emailed)``. ``discount_ratio`` is
    discount / margin; at 0 this is plain uplift.
    """
    um, uw = preds["uplift_mens"].to_numpy(), preds["uplift_womens"].to_numpy()
    rm, rw = preds["response_mens"].to_numpy(), preds["response_womens"].to_numpy()
    r = discount_ratio
    rng = np.random.default_rng(seed)
    strategies = [
        Strategy("Email by uplift", *_best(um - r * rm, uw - r * rw)),
        Strategy("Email likely buyers", np.maximum(rm, rw), np.where(rm >= rw, "mens", "womens")),
        Strategy(
            "Email everyone", rng.random(len(preds)), np.full(len(preds), best_average_campaign)
        ),
    ]
    if {"spend_uplift_mens", "spend_uplift_womens"} <= set(preds.columns):
        sm, sw = preds["spend_uplift_mens"].to_numpy(), preds["spend_uplift_womens"].to_numpy()
        strategies.append(
            Strategy("Email by spend uplift", *_best(sm - r * aov * rm, sw - r * aov * rw))
        )
    return strategies


def all_curves(
    preds: pd.DataFrame,
    best_average_campaign: str,
    discount_ratio: float = 0.0,
    aov: float = 1.0,
) -> pd.DataFrame:
    """Curves for every strategy; 'Email everyone' is replaced by its expected straight line."""
    frames = []
    for s in build_strategies(preds, best_average_campaign, discount_ratio=discount_ratio, aov=aov):
        c = incremental_curve(s, preds["segment"], preds["conversion"], preds["spend"])
        frames.append(
            random_line(c, "Email everyone (random order)") if s.name == "Email everyone" else c
        )
    return pd.concat(frames, ignore_index=True)


def summary_table(priced: pd.DataFrame, max_share: float = 1.0) -> pd.DataFrame:
    """One row per strategy at its own best share (within the limit), plus 'email nobody'."""
    rows = [
        {
            "strategy": "Email nobody",
            "share": 0.0,
            "contacts": 0.0,
            "incr_conversions": 0.0,
            "incr_revenue": 0.0,
            "send_cost": 0.0,
            "discount_cost": 0.0,
            "email_cost": 0.0,
            "incr_profit": 0.0,
        }
    ]
    for name in priced["strategy"].unique():
        if name.startswith("Email everyone"):
            r = priced[(priced["strategy"] == name)].iloc[-1]
            if max_share < 1:
                r = priced[
                    (priced["strategy"] == name) & (priced["share"] <= max_share + 1e-9)
                ].iloc[-1]
        else:
            r = best_share(priced, name, max_share)
        rows.append({k: r[k] for k in rows[0]} | {"strategy": name})
    return pd.DataFrame(rows)
