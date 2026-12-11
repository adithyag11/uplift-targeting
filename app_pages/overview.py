import plotly.graph_objects as go
import streamlit as st

from app_pages import common
from uplift_targeting import config, plots

common.require_artifacts()
symbol, fx = common.currency_settings()
s = common.summary()
ate = common.table("ate")
sizes = common.table("arm_sizes")
balance = common.table("balance")

st.title("Did the emails work? The A/B test readout")
st.caption(
    f"Kevin Hillstrom's MineThatData experiment: {s['n_rows']:,} customers randomly split into "
    "three equal groups that got a Men's email, a Women's email or no email. Outcomes were tracked "
    "for two weeks."
)

# --- headline tiles -------------------------------------------------------------------------
conv = ate[ate.outcome == "conversion"].set_index("comparison")
spend = ate[ate.outcome == "spend"].set_index("comparison")
c1, c2, c3, c4 = st.columns(4)
ctrl_rate = conv.loc["Men's vs No email", "mean_control"]
c1.metric("Conversion with no email", f"{ctrl_rate:.2%}")
men, women = conv.loc["Men's vs No email"], conv.loc["Women's vs No email"]
c2.metric(
    "Men's email: extra conversions",
    f"+{men['ate'] * 100:.2f} pp",
    f"{men['relative_lift']:.0%} relative",
    delta_color="off",
)
c3.metric(
    "Women's email: extra conversions",
    f"+{women['ate'] * 100:.2f} pp",
    f"{women['relative_lift']:.0%} relative",
    delta_color="off",
)
c4.metric(
    "Men's email: extra spend per customer",
    common.money(spend.loc["Men's vs No email", "ate"], symbol, fx, 2),
)

st.markdown(
    "**Both campaigns raised visits, purchases and spend, and Men's beat Women's on all three.** "
    "Every interval below excludes zero. These are *average* effects; whether some customers "
    "respond much more than others is what the uplift models look for."
)

# --- ATE charts -----------------------------------------------------------------------------
st.subheader("Average effect of each campaign (95% confidence intervals)")
tabs = st.tabs(["Conversion", "Visit", "Spend"])
for tab, outcome in zip(tabs, ["conversion", "visit", "spend"], strict=True):
    with tab:
        fig = plots.ate_figure(ate, outcome)
        if outcome == "spend" and fx != 1:
            for tr in fig.data:
                tr.x = tuple(v * fx for v in tr.x)
                tr.error_x.array = tuple(v * fx for v in tr.error_x.array)
                tr.error_x.arrayminus = tuple(v * fx for v in tr.error_x.arrayminus)
            fig.update_xaxes(title=f"Average effect ({symbol} per customer)")
        st.plotly_chart(fig, use_container_width=True)
        t = ate[ate.outcome == outcome][
            [
                "comparison",
                "mean_treated",
                "mean_control",
                "ate",
                "ci_low",
                "ci_high",
                "relative_lift",
                "p_value",
            ]
        ].copy()
        if outcome == "spend":
            for col in ("mean_treated", "mean_control", "ate", "ci_low", "ci_high"):
                t[col] = t[col] * fx
            fmt = {
                c: symbol + "{:,.3f}"
                for c in ("mean_treated", "mean_control", "ate", "ci_low", "ci_high")
            }
        else:
            fmt = {
                c: "{:.3%}" for c in ("mean_treated", "mean_control", "ate", "ci_low", "ci_high")
            }
        fmt |= {"relative_lift": "{:.0%}", "p_value": "{:.1e}"}
        st.dataframe(t.style.format(fmt), hide_index=True, use_container_width=True)

# --- Randomisation check ----------------------------------------------------------------------
st.subheader("Was the split really random?")
max_smd = balance[["smd_mens", "smd_womens"]].abs().max().max()
c1, c2 = st.columns([1, 2])
with c1:
    st.metric(
        "Largest standardised difference",
        f"{max_smd:.3f}",
        "below 0.1 = balanced",
        delta_color="off",
    )
    st.metric("Equal-split test (p-value)", f"{sizes['equal_split_p_value'].iloc[0]:.2f}")
    st.dataframe(
        sizes[["arm", "n", "share"]].style.format({"n": "{:,}", "share": "{:.1%}"}), hide_index=True
    )
with c2:
    b = balance.copy()
    fig = go.Figure()
    for col, name, color in (
        ("smd_mens", "Men's vs none", plots.SERIES[0]),
        ("smd_womens", "Women's vs none", plots.SERIES[1]),
    ):
        fig.add_trace(
            go.Scatter(
                x=b[col],
                y=b["feature"],
                mode="markers",
                name=name,
                marker=dict(size=9, color=color),
                hovertemplate="%{y}: %{x:.3f}<extra>" + name + "</extra>",
            )
        )
    for x in (-0.1, 0.1):
        fig.add_vline(x=x, line=dict(color="#bdbdbd", width=1, dash="dot"))
    fig.update_xaxes(title="Standardised mean difference", range=[-0.15, 0.15])
    fig = plots.style(fig, height=520)
    fig.update_layout(hovermode="closest")
    st.plotly_chart(fig, use_container_width=True)
st.caption(
    "Every customer trait is within ±0.1 across the three groups, so differences in "
    "outcomes can be credited to the emails."
)

# --- Segment view ---------------------------------------------------------------------------
st.subheader("Who responded? Conversion effect by customer group")
seg = common.table("segment_ate")
by = st.selectbox(
    "Split customers by",
    ["mens", "womens", "newbie", "channel", "zip_code", "history_segment"],
    format_func=lambda x: {
        "mens": "Bought men's items last year",
        "womens": "Bought women's items last year",
        "newbie": "New customer",
        "channel": "Purchase channel",
        "zip_code": "Area",
        "history_segment": "Past-year spend band",
    }[x],
)
g = seg[seg.by == by]
fig = go.Figure()
for i, camp in enumerate(["mens", "womens"]):
    d = g[g.campaign == camp]
    fig.add_trace(
        go.Bar(
            x=d["level"].astype(str),
            y=d["ate"] * 100,
            name=config.CAMPAIGN_LABELS[camp],
            marker_color=plots.SERIES[i],
            marker_line_width=0,
            error_y=dict(
                type="data",
                symmetric=False,
                array=(d["ci_high"] - d["ate"]) * 100,
                arrayminus=(d["ate"] - d["ci_low"]) * 100,
                color="#9a9a9a",
                thickness=1.2,
            ),
            hovertemplate="%{x}: %{y:.2f}pp<extra>" + config.CAMPAIGN_LABELS[camp] + "</extra>",
        )
    )
fig.update_yaxes(title="Extra conversions (percentage points)")
fig = plots.style(fig, height=400)
fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08, hovermode="closest")
st.plotly_chart(fig, use_container_width=True)
st.caption(
    "Bars show the observed effect within each group, with 95% intervals. Wide intervals "
    "are expected: about 1% of customers buy, so small groups give noisy estimates."
)
