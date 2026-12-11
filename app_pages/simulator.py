import pandas as pd
import streamlit as st

from app_pages import common
from uplift_targeting import config, plots, policy, simulator

common.require_artifacts()
symbol, fx = common.currency_settings()
margin, cost, discount = common.economics(symbol, fx)
s = common.summary()

with st.sidebar:
    st.markdown("### Campaign size")
    population = st.number_input("Customers on the list", 1000, 10_000_000, s["n_rows"], 1000)
    limit_kind = st.radio(
        "Limit contacts by", ["No limit", "Send budget", "Share of list"], horizontal=False
    )
    max_share = 1.0
    if limit_kind == "Send budget":
        budget = st.number_input(
            f"Send budget ({symbol})",
            0.0,
            1e9,
            float(round(0.5 * population * cost * fx, 0)),
            step=float(max(1.0, round(10 * fx))),
        )
        max_share = min(1.0, (budget / fx) / (cost * population)) if cost > 0 else 1.0
        st.caption(f"Pays for sending to {max_share:.0%} of the list.")
    elif limit_kind == "Share of list":
        max_share = st.slider("Max share emailed", 0.0, 1.0, 0.5, 0.01, format="%.2f")

st.title("Targeting simulator: who should get an email?")
st.caption(
    "Each strategy ranks customers and emails the top share. Extra conversions and revenue are "
    "measured on the held-out test customers (emailed vs not emailed within the targeted group) "
    f"and scaled to a list of {population:,}. Profit = extra revenue × margin − discount on every "
    "emailed customer's purchase − send cost."
)

curves = common.strategy_curves(round(discount / margin, 4))
priced = simulator.price(curves, margin, cost, population, discount=discount)
tbl = simulator.summary_table(priced, max_share).set_index("strategy")
up = tbl.loc["Email by uplift"]
ev = tbl.loc["Email everyone (random order)"]
lb = tbl.loc["Email likely buyers"]

# --- Headline tiles ---------------------------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
c1.metric(
    "Best share to email (by uplift)",
    f"{up['share']:.0%}",
    f"{up['contacts']:,.0f} customers",
    delta_color="off",
)
c2.metric("Extra profit, email by uplift", common.money(up["incr_profit"], symbol, fx))
c3.metric(
    "vs email everyone" + (" (within limit)" if max_share < 1 else ""),
    common.money(up["incr_profit"] - ev["incr_profit"], symbol, fx),
    f"everyone: {common.money(ev['incr_profit'], symbol, fx)}",
    delta_color="off",
)
c4.metric(
    "vs email likely buyers",
    common.money(up["incr_profit"] - lb["incr_profit"], symbol, fx),
    f"likely buyers: {common.money(lb['incr_profit'], symbol, fx)}",
    delta_color="off",
)

# --- Why: break-even per campaign ------------------------------------------------------------
ate = common.table("ate").query("outcome == 'conversion'").set_index("comparison")
aov = s["aov_train"]
lines = []
for label, key in (("Men's", "Men's vs No email"), ("Women's", "Women's vs No email")):
    p1 = ate.loc[key, "mean_treated"]
    be = (cost / aov + discount * p1) / margin
    lift = ate.loc[key, "ate"]
    verdict = "pays on average" if lift > be else "**loses money on average**"
    lines.append(
        f"- **{label} email:** needs a lift of {be:.2%} to pay "
        f"(coupons go to the {p1:.2%} of emailed customers who buy); its average lift is "
        f"{lift:.2%}, so emailing everyone {verdict}."
    )
st.markdown(
    f"**Break-even.** With an average order of {common.money(aov, symbol, fx, 2)}, "
    f"a {margin:.0%} margin and a {discount:.0%} discount:\n" + "\n".join(lines) + "\n\n"
    "Targeting earns its keep by emailing the customers whose lift clears the break-even and "
    "skipping the 'sure things', who would buy anyway and only collect the coupon."
)

# --- Curves ---------------------------------------------------------------------------------
value = st.radio(
    "Show",
    ["incr_profit", "incr_revenue", "incr_conversions"],
    horizontal=True,
    format_func={
        "incr_profit": "Extra profit",
        "incr_revenue": "Extra revenue",
        "incr_conversions": "Extra conversions",
    }.get,
)
fig = plots.profit_figure(priced, value, marker_share=up["share"], currency=symbol, fx=fx)
if max_share < 1:
    fig.add_vrect(
        x0=max_share * 100,
        x1=100,
        fillcolor="#f2f2f2",
        opacity=0.6,
        line_width=0,
        annotation_text="over limit",
        annotation_position="top right",
    )
st.plotly_chart(fig, use_container_width=True)

# --- Strategy table -------------------------------------------------------------------------
st.subheader(
    "Strategies compared, each at its most profitable share"
    + (" within the limit" if max_share < 1 else "")
)
cols = {
    "strategy": "Strategy",
    "share": "Share emailed",
    "contacts": "Emails",
    "incr_conversions": "Extra conversions",
    "incr_revenue": f"Extra revenue ({symbol})",
    "discount_cost": f"Discounts given ({symbol})",
    "send_cost": f"Send cost ({symbol})",
    "incr_profit": f"Extra profit ({symbol})",
}
show = tbl.reset_index()[list(cols)].copy()
for c in ("incr_revenue", "discount_cost", "send_cost", "incr_profit"):
    show[c] = show[c] * fx
show = show.rename(columns=cols)
money_fmt = {v: "{:,.0f}" for k, v in cols.items() if symbol in v}
st.dataframe(
    show.style.format(
        {"Share emailed": "{:.0%}", "Emails": "{:,.0f}", "Extra conversions": "{:,.0f}"} | money_fmt
    ),
    hide_index=True,
    use_container_width=True,
)
st.caption(
    "Shares here are picked on the test data, so they are slightly optimistic; use them to "
    "explore. The business report picks the share on the training data and checks it on test. "
    "'Email everyone' sends the Men's email (the better campaign on average) in random order."
)

# --- Sensitivity -----------------------------------------------------------------------------
with st.expander("Sensitivity: how the answer changes with discount and margin"):
    rows = []
    for d in (0.0, 0.10, 0.15, 0.20, 0.30):
        for mg in (0.2, 0.3, 0.5):
            cv_ = common.strategy_curves(round(d / mg, 4))
            p = simulator.summary_table(
                simulator.price(cv_, mg, cost, population, discount=d), max_share
            ).set_index("strategy")
            rows.append(
                {
                    "Discount": d,
                    "Margin": mg,
                    "Uplift: share": p.loc["Email by uplift", "share"],
                    "Uplift: profit": p.loc["Email by uplift", "incr_profit"] * fx,
                    "Likely buyers: profit": p.loc["Email likely buyers", "incr_profit"] * fx,
                    "Everyone: profit": p.loc["Email everyone (random order)", "incr_profit"] * fx,
                }
            )
    st.dataframe(
        pd.DataFrame(rows).style.format(
            {
                "Discount": "{:.0%}",
                "Margin": "{:.0%}",
                "Uplift: share": "{:.0%}",
                "Uplift: profit": "{:,.0f}",
                "Likely buyers: profit": "{:,.0f}",
                "Everyone: profit": "{:,.0f}",
            }
        ),
        hide_index=True,
        use_container_width=True,
    )
    st.caption(f"Profit in {symbol} for {population:,} customers, at the current send cost.")

# --- Export (FR-13) --------------------------------------------------------------------------
st.subheader("Download the target list")
tl = common.target_list()
max_contacts = int(round(max_share * len(tl))) if max_share < 1 else None
rec = policy.recommend(
    tl["uplift_mens"].to_numpy(),
    tl["uplift_womens"].to_numpy(),
    aov,
    margin,
    cost,
    max_contacts,
    discount=discount,
    p_buy_mens=tl["p_buy_mens"].to_numpy(),
    p_buy_womens=tl["p_buy_womens"].to_numpy(),
)
profit_col = "expected_profit_" + ("inr" if symbol == "₹" else "usd")
export = pd.DataFrame(
    {
        "customer_id": tl["customer_id"],
        "campaign": rec["recommendation"].map(config.CAMPAIGN_LABELS),
        "predicted_uplift": rec["best_uplift"].round(5),
        profit_col: (rec["expected_profit"] * fx).round(4),
        "decile": policy.deciles(rec["expected_profit"].to_numpy()),
    }
).sort_values(profit_col, ascending=False)
counts = export["campaign"].value_counts()
c1, c2, c3 = st.columns(3)
c1.metric("Men's email", f"{counts.get(config.CAMPAIGN_LABELS['mens'], 0):,}")
c2.metric("Women's email", f"{counts.get(config.CAMPAIGN_LABELS['womens'], 0):,}")
c3.metric("No email", f"{counts.get(config.CAMPAIGN_LABELS['none'], 0):,}")
st.caption(
    f"All {len(tl):,} Hillstrom customers scored by the final models (refitted on all data). "
    "A customer gets the campaign with the higher expected profit (uplift × average order × "
    "margin − discount × chance of buying if emailed × average order − send cost), if it is "
    "positive"
    + (", ranked by expected profit until the limit is reached." if max_contacts else ".")
    + " Deciles rank customers by expected profit (1 = best)."
)
st.download_button(
    "Download CSV",
    export.to_csv(index=False).encode(),
    "target_list.csv",
    "text/csv",
    type="primary",
)
st.dataframe(export.head(20), hide_index=True, use_container_width=True)
