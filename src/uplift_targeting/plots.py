"""Plotly figures shared by the notebooks, the saved PNGs and the Streamlit app."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .models import MODEL_LABELS

# Validated categorical palette (fixed order, never cycled); neutral grey for references.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NEUTRAL = "#8a8a8a"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"

MODEL_COLORS = {
    "response": SERIES[1],
    "s_learner": SERIES[2],
    "t_learner": SERIES[0],
    "class_transformation": SERIES[3],
    "uplift_rf": SERIES[4],
    "x_learner": SERIES[5],
    "dr_learner": SERIES[6],
    "ensemble": SERIES[7],
    "random": NEUTRAL,
}
STRATEGY_COLORS = {
    "Email by uplift": SERIES[0],
    "Email likely buyers": SERIES[1],
    "Email by spend uplift": SERIES[2],
    "Email everyone (random order)": NEUTRAL,
}
ARM_COLORS = {"No E-Mail": NEUTRAL, "Mens E-Mail": SERIES[0], "Womens E-Mail": SERIES[1]}


def style(fig: go.Figure, title: str | None = None, height: int = 480) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        title=(
            dict(text=title, x=0, xanchor="left", font=dict(size=16, color=TEXT)) if title else None
        ),
        font=dict(family="Inter, Helvetica, Arial, sans-serif", size=13, color=TEXT),
        height=height,
        margin=dict(l=60, r=30, t=60 if title else 30, b=50),
        # legend below the plot so it never collides with the title or annotations
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.2,
            xanchor="left",
            x=0,
            font=dict(color=TEXT_2),
        ),
        hovermode="x unified",
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor="#bdbdbd",
        ticks="outside",
        tickcolor="#bdbdbd",
        title_font=dict(color=TEXT_2),
    )
    fig.update_yaxes(
        gridcolor=GRID, zeroline=True, zerolinecolor="#bdbdbd", title_font=dict(color=TEXT_2)
    )
    return fig


def _downsample(x: np.ndarray, y: np.ndarray, n: int = 400):
    if len(x) <= n:
        return x, y
    idx = np.unique(np.linspace(0, len(x) - 1, n).astype(int))
    return x[idx], y[idx]


def qini_figure(
    curves: dict[str, tuple[np.ndarray, np.ndarray]],
    title: str | None = None,
    y_title: str = "Incremental conversions",
) -> go.Figure:
    """Qini curves for several models on one chart, with the random-targeting diagonal."""
    fig = go.Figure()
    end = None
    for name, (x, v) in curves.items():
        share = x / x[-1]
        xs, vs = _downsample(share, v)
        dash = "dash" if name == "random" else "solid"
        fig.add_trace(
            go.Scatter(
                x=xs * 100,
                y=vs,
                mode="lines",
                name=MODEL_LABELS.get(name, name),
                line=dict(color=MODEL_COLORS.get(name, SERIES[0]), width=2, dash=dash),
                hovertemplate="%{y:.1f}",
            )
        )
        end = v[-1]
    if end is not None:
        fig.add_trace(
            go.Scatter(
                x=[0, 100],
                y=[0, end],
                mode="lines",
                name="Random (expected)",
                line=dict(color=NEUTRAL, width=1.5, dash="dot"),
                hoverinfo="skip",
            )
        )
    fig.update_xaxes(title="Customers targeted, ranked by model score (%)", ticksuffix="%")
    fig.update_yaxes(title=y_title)
    return style(fig, title)


def metric_bar_figure(
    table: pd.DataFrame, metric: str = "qini_coef", title: str | None = None
) -> go.Figure:
    """Point estimate with bootstrap 95% interval per model (horizontal dot-and-whisker)."""
    t = table.sort_values("estimate")
    fig = go.Figure(
        go.Scatter(
            x=t["estimate"],
            y=[MODEL_LABELS.get(m, m) for m in t["model"]],
            mode="markers",
            marker=dict(size=10, color=[MODEL_COLORS.get(m, SERIES[0]) for m in t["model"]]),
            error_x=dict(
                type="data",
                symmetric=False,
                array=t["ci_high"] - t["estimate"],
                arrayminus=t["estimate"] - t["ci_low"],
                color="#9a9a9a",
                thickness=1.5,
                width=4,
            ),
            hovertemplate="%{y}: %{x:.3f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line=dict(color="#bdbdbd", width=1))
    fig.update_xaxes(title=f"{metric} (bootstrap 95% interval)")
    fig = style(fig, title, height=60 + 42 * len(t))
    fig.update_layout(hovermode="closest", showlegend=False)
    return fig


def decile_figure(dec: pd.DataFrame, title: str | None = None, pct: bool = True) -> go.Figure:
    """Observed uplift per predicted-uplift decile."""
    scale = 100 if pct else 1
    fig = go.Figure(
        go.Bar(
            x=dec["decile"],
            y=dec["observed_uplift"] * scale,
            marker_color=SERIES[0],
            marker_line_width=0,
            name="Observed uplift",
            hovertemplate="Decile %{x}: %{y:.2f}" + ("pp" if pct else "") + "<extra></extra>",
        )
    )
    fig.update_xaxes(title="Predicted-uplift decile (1 = highest)", dtick=1)
    fig.update_yaxes(title="Observed uplift" + (" (percentage points)" if pct else " ($)"))
    fig = style(fig, title, height=360)
    fig.update_layout(hovermode="closest", bargap=0.25, showlegend=False)
    return fig


def profit_figure(
    priced: pd.DataFrame,
    value: str = "incr_profit",
    title: str | None = None,
    marker_share: float | None = None,
    currency: str = "$",
    fx: float = 1.0,
) -> go.Figure:
    """Profit (or conversions/revenue) by contact share, one line per strategy."""
    fig = go.Figure()
    for name, g in priced.groupby("strategy", sort=False):
        dash = "dash" if name.startswith("Email everyone") else "solid"
        y = g[value] * (fx if value != "incr_conversions" else 1)
        fig.add_trace(
            go.Scatter(
                x=g["share"] * 100,
                y=y,
                mode="lines",
                name=name,
                line=dict(color=STRATEGY_COLORS.get(name, SERIES[3]), width=2, dash=dash),
                hovertemplate=(currency if value != "incr_conversions" else "") + "%{y:,.0f}",
            )
        )
    if marker_share is not None:
        fig.add_vline(
            x=marker_share * 100,
            line=dict(color="#9a9a9a", width=1, dash="dot"),
            annotation_text=f"recommended {marker_share:.0%}",
            annotation_position="top",
        )
    labels = {
        "incr_profit": f"Incremental profit ({currency})",
        "incr_revenue": f"Incremental revenue ({currency})",
        "incr_conversions": "Incremental conversions",
    }
    fig.update_xaxes(title="Share of customers emailed (%)", ticksuffix="%")
    fig.update_yaxes(title=labels.get(value, value))
    return style(fig, title)


def ate_figure(ate: pd.DataFrame, outcome: str, title: str | None = None) -> go.Figure:
    """ATE with 95% CI per comparison for one outcome."""
    t = ate[ate["outcome"] == outcome]
    pct = outcome != "spend"
    k = 100 if pct else 1
    fig = go.Figure(
        go.Scatter(
            x=t["ate"] * k,
            y=t["comparison"],
            mode="markers",
            marker=dict(size=10, color=SERIES[0]),
            error_x=dict(
                type="data",
                symmetric=False,
                array=(t["ci_high"] - t["ate"]) * k,
                arrayminus=(t["ate"] - t["ci_low"]) * k,
                color="#9a9a9a",
                thickness=1.5,
                width=4,
            ),
            hovertemplate="%{y}: %{x:.2f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line=dict(color="#bdbdbd", width=1))
    fig.update_xaxes(
        title="Average effect " + ("(percentage points)" if pct else "($ per customer)")
    )
    fig = style(fig, title, height=260)
    fig.update_layout(hovermode="closest", showlegend=False)
    return fig


def importance_figure(imp: pd.DataFrame, top: int = 10, title: str | None = None) -> go.Figure:
    t = imp.head(top).iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=t["mean_abs_shap"] * 100,
            y=t["label"],
            orientation="h",
            marker_color=SERIES[0],
            marker_line_width=0,
            hovertemplate="%{y}: %{x:.3f}pp<extra></extra>",
        )
    )
    fig.update_xaxes(title="Mean |SHAP| (percentage points of uplift)")
    fig = style(fig, title, height=80 + 32 * len(t))
    fig.update_layout(hovermode="closest", showlegend=False, bargap=0.3)
    return fig


def save(fig: go.Figure, path, width: int = 900, scale: int = 2) -> None:
    """Write a PNG (and keep going if static export is unavailable)."""
    try:
        fig.write_image(str(path), width=width, scale=scale)
    except Exception as exc:  # pragma: no cover - depends on local Chrome/kaleido
        print(f"[plots] could not write {path}: {exc}")
