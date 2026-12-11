"""Shared loaders and sidebar settings for the Streamlit app."""

from __future__ import annotations

import json

import joblib
import pandas as pd
import streamlit as st

from uplift_targeting import config, simulator


def artifacts_ready() -> bool:
    needed = [
        config.ARTIFACTS / "summary.json",
        config.MODELS_DIR / "final_models.joblib",
        config.ARTIFACTS / "policy_test.parquet",
    ]
    return all(p.exists() for p in needed)


def require_artifacts() -> None:
    if not artifacts_ready():
        st.error(
            "Results not found. Run `python run_pipeline.py` (or `make all`) first, "
            "then reload this page."
        )
        st.stop()


@st.cache_data
def summary() -> dict:
    return json.loads((config.ARTIFACTS / "summary.json").read_text())


@st.cache_data
def table(name: str) -> pd.DataFrame:
    return pd.read_csv(config.TABLES_DIR / f"{name}.csv")


@st.cache_data
def policy_test() -> pd.DataFrame:
    return pd.read_parquet(config.ARTIFACTS / "policy_test.parquet")


@st.cache_data
def strategy_curves(discount_ratio: float) -> pd.DataFrame:
    """Incremental conversions/revenue by share for every strategy on the test set.
    Rankings depend only on discount / margin, so curves are cached per ratio and re-priced
    instantly for any send cost."""
    s = summary()
    return simulator.all_curves(
        policy_test(), s["best_average_campaign"], discount_ratio, s["aov_train"]
    )


@st.cache_data
def qini_curves() -> dict:
    return joblib.load(config.ARTIFACTS / "qini_curves.joblib")


@st.cache_data
def target_list() -> pd.DataFrame:
    return pd.read_csv(config.ARTIFACTS / "target_list.csv")


@st.cache_resource
def final_models() -> dict:
    return joblib.load(config.MODELS_DIR / "final_models.joblib")


def currency_settings() -> tuple[str, float]:
    """Sidebar currency choice. Returns (symbol, USD->display rate)."""
    with st.sidebar:
        st.markdown("### Display currency")
        cur = st.radio(
            "Currency",
            ["USD ($)", "INR (₹)"],
            horizontal=True,
            key="currency",
            label_visibility="collapsed",
        )
        if cur.startswith("INR"):
            rate = st.number_input(
                "USD → INR rate",
                min_value=1.0,
                max_value=500.0,
                value=config.DEFAULT_USD_TO_INR,
                step=0.5,
                key="fx",
            )
            return "₹", float(rate)
    return "$", 1.0


def economics(symbol: str, fx: float) -> tuple[float, float, float]:
    """Sidebar business inputs (money in display currency).
    Returns (margin, send cost per email in USD, discount)."""
    with st.sidebar:
        st.markdown("### Business inputs")
        margin = st.slider(
            "Gross margin",
            0.05,
            0.80,
            config.DEFAULT_MARGIN,
            0.05,
            format="%.2f",
            key="margin",
            help="Share of each extra sale's revenue kept as profit, after returns, "
            "shipping and payment fees.",
        )
        discount = st.slider(
            "Discount in the email",
            0.0,
            0.50,
            config.DEFAULT_DISCOUNT,
            0.01,
            format="%.2f",
            key="discount",
            help="Coupon value as a share of the order. It is paid on every emailed customer's "
            "purchase, including people who would have bought anyway.",
        )
        cost_disp = st.number_input(
            f"Send cost per email ({symbol})",
            min_value=0.0,
            max_value=float(5 * fx),
            # exact default (Rs 0.25 converted); rounding it would shift the target list
            value=float(config.DEFAULT_COST_PER_EMAIL * fx),
            step=float(0.0005 * fx),
            format="%.4f",
            key=f"cost_{symbol}",
            help="What it costs to send one email (email service, design, list upkeep).",
        )
    return float(margin), float(cost_disp / fx), float(discount)


def money(x: float, symbol: str, fx: float, decimals: int = 0) -> str:
    v = x * fx
    sign = "-" if v < 0 else ""
    return f"{sign}{symbol}{abs(v):,.{decimals}f}"
