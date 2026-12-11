import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_pages import common
from uplift_targeting import config, features, plots, policy
from uplift_targeting.models import MODEL_LABELS

common.require_artifacts()
symbol, fx = common.currency_settings()
margin, cost, discount = common.economics(symbol, fx)
s = common.summary()
bundle = common.final_models()
models = bundle["models"]

st.title("Customer lookup")
st.caption(
    "Enter a customer's traits to see how much each campaign is expected to change their "
    f"chance of buying, and what to send them. Models: {MODEL_LABELS[bundle['best']['mens']]} (Men's), "
    f"{MODEL_LABELS[bundle['best']['womens']]} (Women's), "
    "trained on all 64,000 customers."
)


def history_band(h: float) -> str:
    edges = [100, 200, 350, 500, 750, 1000]
    return features.CATEGORY_LEVELS["history_segment"][int(np.digitize([h], edges)[0])]


with st.form("customer"):
    c1, c2, c3 = st.columns(3)
    recency = c1.slider("Months since last purchase", 1, 12, 6)
    history = (
        c1.number_input(
            f"Spend in the past year ({symbol})",
            0.0,
            5000.0 * fx,
            round(150.0 * fx, 0),
            step=10.0 * fx,
        )
        / fx
    )
    bought = c2.multiselect(
        "Bought in the past year", ["Men's items", "Women's items"], default=["Women's items"]
    )
    newbie = c2.toggle("New customer (first purchase in last 12 months)", value=False)
    zip_code = c3.selectbox("Area", features.CATEGORY_LEVELS["zip_code"], index=1)
    channel = c3.selectbox(
        "Purchase channel last year", features.CATEGORY_LEVELS["channel"], index=1
    )
    st.form_submit_button("Score customer", type="primary")

row = pd.DataFrame(
    [
        {
            "recency": recency,
            "history": history,
            "mens": int("Men's items" in bought),
            "womens": int("Women's items" in bought),
            "newbie": int(newbie),
            "zip_code": zip_code,
            "channel": channel,
            "history_segment": history_band(history),
        }
    ]
)
X = features.encode(row)
u = {c: float(models[f"uplift_{c}"].predict(X)[0]) for c in config.CAMPAIGNS}
r = {c: float(models[f"response_{c}"].predict(X)[0]) for c in config.CAMPAIGNS}
su = {c: float(models[f"spend_uplift_{c}"].predict(X)[0]) for c in config.CAMPAIGNS}
aov = s["aov_train"]
econ = dict(aov=aov, margin=margin, cost=cost, discount=discount)
rec = policy.recommend(
    np.array([u["mens"]]),
    np.array([u["womens"]]),
    **econ,
    p_buy_mens=r["mens"],
    p_buy_womens=r["womens"],
).iloc[0]

# where this customer sits among all 64,000, at the current economics
tl = common.target_list()
all_profit = policy.recommend(
    tl["uplift_mens"].to_numpy(),
    tl["uplift_womens"].to_numpy(),
    **econ,
    p_buy_mens=tl["p_buy_mens"].to_numpy(),
    p_buy_womens=tl["p_buy_womens"].to_numpy(),
)["expected_profit"]
pctile = (all_profit < rec["expected_profit"]).mean()
decile = int(min(10, max(1, 10 - int(pctile * 10))))

choice = config.CAMPAIGN_LABELS[rec["recommendation"]]
if rec["recommendation"] == "none":
    st.warning(
        f"**Recommendation: {choice}.** The best campaign's expected extra profit is "
        f"{common.money(rec['expected_profit'], symbol, fx, 3)} per customer, which does not "
        "cover the discount and send cost."
    )
else:
    st.success(
        f"**Recommendation: send the {choice}.** Expected extra profit "
        f"{common.money(rec['expected_profit'], symbol, fx, 3)} per customer after discount and "
        "send cost."
    )

c1, c2, c3, c4 = st.columns(4)
c1.metric("Uplift from Men's email", f"{u['mens'] * 100:+.2f} pp")
c2.metric("Uplift from Women's email", f"{u['womens'] * 100:+.2f} pp")
c3.metric(
    "Rank among all customers",
    f"top {100 - pctile * 100:.0f}%",
    f"decile {decile}",
    delta_color="off",
)
best = rec["best_campaign"]
c4.metric(
    f"Break-even uplift ({config.CAMPAIGN_LABELS[best]})",
    f"{(cost / aov + discount * r[best]) / margin * 100:.2f} pp",
    help="Lift needed to cover the send cost and the coupons paid to this customer if they buy.",
)

fig = go.Figure()
for i, c in enumerate(config.CAMPAIGNS):
    prof = policy.expected_profit(np.array([u[c]]), aov, margin, cost, discount, r[c])[0]
    fig.add_trace(
        go.Bar(
            x=[prof * fx],
            y=[config.CAMPAIGN_LABELS[c]],
            orientation="h",
            marker_color=plots.SERIES[i],
            marker_line_width=0,
            name=config.CAMPAIGN_LABELS[c],
            hovertemplate=f"{symbol}%{{x:.3f}}<extra></extra>",
        )
    )
fig.add_vline(x=0, line=dict(color="#9a9a9a", width=1))
fig.update_xaxes(title=f"Expected extra profit per customer ({symbol})")
fig = plots.style(fig, "Expected extra profit if emailed", height=230)
fig.update_layout(showlegend=False, hovermode="closest", bargap=0.4)
st.plotly_chart(fig, width="stretch")

with st.expander("Details"):
    st.dataframe(
        pd.DataFrame(
            {
                "Campaign": [config.CAMPAIGN_LABELS[c] for c in config.CAMPAIGNS],
                "Predicted purchase uplift": [f"{u[c] * 100:+.3f} pp" for c in config.CAMPAIGNS],
                "Purchase chance if emailed (response model)": [
                    f"{r[c]:.2%}" for c in config.CAMPAIGNS
                ],
                f"Predicted spend uplift ({symbol})": [
                    f"{su[c] * fx:+.2f}" for c in config.CAMPAIGNS
                ],
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        f"Expected profit = uplift × average order ({common.money(aov, symbol, fx, 2)}) "
        f"× margin ({margin:.0%}) − discount ({discount:.0%}) × chance of buying if emailed "
        f"× average order − send cost ({common.money(cost, symbol, fx, 3)}). "
        "Individual uplift predictions are noisy: purchases are rare, so use them to rank customers, "
        "not as exact probabilities."
    )
