import numpy as np
import pandas as pd
import streamlit as st

from app_pages import common
from uplift_targeting import config, plots
from uplift_targeting.models import MODEL_LABELS

common.require_artifacts()
common.currency_settings()
s = common.summary()
metrics = common.table("test_metrics")
cv = common.table("cv_results")
diffs = common.table("paired_differences")

st.title("Which model finds the persuadable customers?")
st.caption(
    "Every model was tuned with cross-validation on the 70% training set (3×5 folds for purchases, "
    "5 folds for visits and spend), and each campaign uses the candidate with the best CV score. "
    "The charts use the 30% test set, which no model saw during training, tuning or selection "
    "(it was evaluated once for the v1 and once for the v2 selection; see the README)."
)

c1, c2 = st.columns(2)
outcome = c1.radio(
    "Outcome",
    ["conversion", "visit", "spend"],
    horizontal=True,
    format_func=lambda x: {"conversion": "Purchase", "visit": "Site visit", "spend": "Spend ($)"}[
        x
    ],
)
campaign = c2.radio(
    "Campaign",
    list(config.CAMPAIGNS),
    horizontal=True,
    format_func=lambda x: config.CAMPAIGN_LABELS[x],
)
best = s[f"best_model_{outcome}"][campaign]

# --- Qini curves ----------------------------------------------------------------------------
curves = common.qini_curves()[f"{outcome}|{campaign}"]
all_models = list(curves)
shown = st.multiselect(
    "Models on the chart", all_models, default=all_models, format_func=lambda m: MODEL_LABELS[m]
)
fig = plots.qini_figure(
    {m: (np.array(curves[m][0]), np.array(curves[m][1])) for m in shown},
    y_title="Incremental " + ("spend ($)" if outcome == "spend" else outcome + "s"),
)
st.plotly_chart(fig, width="stretch")
st.caption(
    "How to read it: customers are sorted by each model's score from left to right. The height "
    "is the extra outcomes the email produced among the customers targeted so far, estimated from "
    "the test set. A good model climbs steeply at the left; the dotted line is random targeting."
)

# --- Metric table ---------------------------------------------------------------------------
st.subheader("Test-set metrics with bootstrap 95% intervals")
m = metrics[(metrics.outcome == outcome) & (metrics.campaign == campaign)].copy()
m["label"] = m["model"].map(MODEL_LABELS)
pct = outcome != "spend"


def cell(r):
    if r["metric"].startswith("uplift@"):
        f = (lambda v: f"{v * 100:.2f}pp") if pct else (lambda v: f"${v:.2f}")
    else:
        f = lambda v: f"{v:.3f}"  # noqa: E731
    return f"{f(r['estimate'])}  [{f(r['ci_low'])}, {f(r['ci_high'])}]"


m["value"] = m.apply(cell, axis=1)
wide = m.pivot(index="label", columns="metric", values="value")
order = m[m.metric == "qini_coef"].sort_values("estimate", ascending=False)["label"]
wide = wide.loc[order, ["qini_coef", "auuc", "uplift@10%", "uplift@20%", "uplift@30%"]]
wide.columns = ["Qini coefficient", "AUUC", "Uplift @10%", "Uplift @20%", "Uplift @30%"]
st.dataframe(wide, width="stretch")
st.caption(
    "Qini coefficient and AUUC: 0 = random targeting, 1 = a perfect ranking (scikit-uplift "
    "definitions). Uplift @k = observed difference in the outcome rate, emailed minus not emailed, "
    "among the top k% by score."
)

c1, c2 = st.columns([3, 2])
with c1:
    q = m[m.metric == "qini_coef"]
    st.plotly_chart(plots.metric_bar_figure(q, "Qini coefficient"), width="stretch")
with c2:
    st.markdown(f"**Model chosen by cross-validation:** {MODEL_LABELS[best]}")
    d = diffs[(diffs.outcome == outcome) & (diffs.campaign == campaign)]
    for _, r in d.iterrows():
        st.markdown(
            f"- vs **{MODEL_LABELS[r['vs']]}**: Qini difference {r['diff_mean']:+.3f} "
            f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]; better in "
            f"{r['p_best_better']:.0%} of bootstrap resamples"
        )
    st.info(
        "Purchases are rare (about 1 in 100 customers), so these intervals are wide and "
        "rankings between models change from sample to sample. Treat small gaps as ties."
    )

# --- Deciles --------------------------------------------------------------------------------
st.subheader(f"Does predicted uplift match what happened? ({MODEL_LABELS[best]})")
dec = pd.read_csv(config.TABLES_DIR / f"deciles_{outcome}_{campaign}.csv")
st.plotly_chart(plots.decile_figure(dec, pct=pct), width="stretch")
st.caption("If the model works, bars should be tallest on the left and fall to the right.")

# --- CV table -------------------------------------------------------------------------------
with st.expander("Cross-validation results (training set only)"):
    t = cv[(cv.outcome == outcome) & (cv.campaign == campaign)].copy()
    t["model"] = t["model"].map(MODEL_LABELS)
    st.dataframe(
        t[["model", "cv_qini", "cv_qini_sd", "params", "tuning_seconds"]]
        .sort_values("cv_qini", ascending=False)
        .style.format({"cv_qini": "{:.3f}", "cv_qini_sd": "{:.3f}", "tuning_seconds": "{:.1f}"}),
        hide_index=True,
        width="stretch",
    )

# --- Explainability -------------------------------------------------------------------------
st.header("What drives uplift?")
st.caption(
    f"SHAP values of the chosen purchase-uplift model ({MODEL_LABELS[s['best_model_conversion'][campaign]]}), "
    "explained through a surrogate tree model that reproduces its predictions "
    f"(R² = {s['explain'][campaign]['surrogate_r2']:.3f})."
)
imp = pd.read_csv(config.TABLES_DIR / f"shap_importance_{campaign}.csv")
c1, c2 = st.columns([3, 2])
with c1:
    st.plotly_chart(plots.importance_figure(imp, 10), width="stretch")
with c2:
    st.markdown("**Direction of the top drivers**")
    for _, r in imp.head(6).iterrows():
        arrow = (
            "raises"
            if r["direction"] > 0.1
            else ("lowers" if r["direction"] < -0.1 else "has a mixed effect on")
        )
        st.markdown(f"- More *{r['label'].lower()}* {arrow} predicted uplift")
prof = s["explain"]["profiles"]
st.markdown("**Customer profiles (test set, best campaign per customer)**")
st.markdown(f"- {prof['persuadables']}")
st.markdown(f"- {prof['bottom_decile']}")
dogs = s["explain"].get("sleeping_dogs_observed_effect")
if dogs:
    if dogs["ci_high"] < 0:
        verdict = "bought **less**, which supports the 'sleeping dog' label"
    elif dogs["ate"] > 0:
        verdict = (
            "actually bought **more**, so there is no reliable evidence of customers the "
            "email puts off"
        )
    else:
        verdict = "bought slightly less, but the difference is within noise"
    st.markdown(
        f"- The model flags {prof['share_sleeping_dogs_test']:.1%} of customers as possible "
        f"'sleeping dogs' (negative predicted uplift). In the test data, those who were emailed "
        f"{verdict} ({dogs['mean_treated']:.2%} vs {dogs['mean_control']:.2%}; 95% CI for the "
        f"difference {dogs['ci_low'] * 100:+.2f} to {dogs['ci_high'] * 100:+.2f}pp)."
    )
