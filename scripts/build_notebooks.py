"""Generate the four notebooks (run `make notebooks` afterwards to execute them)."""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1] / "notebooks"
ROOT.mkdir(exist_ok=True)


def setup(stdlib: str, ipython: str, package: str) -> str:
    """First code cell: only the imports the notebook uses, then display settings."""
    lines = [
        *([stdlib] if stdlib else []),
        "import warnings",
        "",
        "import pandas as pd",
        "import plotly.io as pio",
    ]
    if ipython:
        lines.append(f"from IPython.display import {ipython}")
    lines += [
        "",
        package,
        "",
        'warnings.filterwarnings("ignore")',
        'pio.renderers.default = "png"  # static images so the notebook renders on GitHub',
        'pd.set_option("display.precision", 4)',
        'pd.set_option("display.width", 160)',
        "T = config.TABLES_DIR",
        "F = config.FIGURES_DIR",
    ]
    return "\n".join(lines)


def nb(cells, name):
    n = nbf.v4.new_notebook()
    n.cells = [
        nbf.v4.new_markdown_cell(c[3:]) if c.startswith("md:") else nbf.v4.new_code_cell(c)
        for c in cells
    ]
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(n, ROOT / name)


nb(
    [
        """md:# 01 · Data, validation and EDA (D1)

Hillstrom MineThatData e-mail experiment: 64,000 customers randomly assigned to a Men's email, a Women's email or no email. This notebook loads and validates the data (FR-01), explores outcome rates by arm and by customer segment (FR-02) and checks the randomisation (FR-03). All logic lives in `src/uplift_targeting`; the notebook only calls it.""",
        setup(
            "", "Markdown, display", "from uplift_targeting import config, data, experiment, plots"
        ),
        """md:## Load and validate
`load_hillstrom()` downloads the CSV if needed, checks columns, types, nulls, allowed values and outcome consistency, then cleans it (the raw file spells *Suburban* as *Surburban*) and adds a `customer_id`.""",
        """df = data.load_hillstrom()
print(f"{len(df):,} rows, {df.shape[1]} columns")
df.head()""",
        """raw = pd.read_csv(config.HILLSTROM_CSV)
print("nulls:", int(raw.isna().sum().sum()), "| duplicated rows:", int(raw.duplicated().sum()))
print("zip_code levels in raw file:", sorted(raw.zip_code.unique()))
df.describe().T""",
        """md:Validation fails loudly with every problem listed. For example, a corrupted copy:""",
        """bad = raw.copy()
bad.loc[0, "segment"] = "SMS"
bad.loc[1, "history"] = None
bad.loc[2, "spend"] = -1
try:
    data.validate(bad)
except data.DataValidationError as e:
    print(e)""",
        """md:## Outcome rates by campaign arm""",
        """rates = df.groupby("segment")[["visit", "conversion", "spend"]].mean().reindex(config.ARMS)
rates["n"] = df.segment.value_counts()
rates["spend_per_buyer"] = df[df.conversion == 1].groupby("segment")["spend"].mean()
rates""",
        """import plotly.graph_objects as go

fig = go.Figure()
for arm in config.ARMS:
    fig.add_trace(go.Bar(x=["Visit", "Conversion"], y=rates.loc[arm, ["visit", "conversion"]] * 100,
                         name=arm, marker_color=plots.ARM_COLORS[arm], marker_line_width=0))
fig.update_yaxes(title="Rate (%)")
plots.style(fig, "Outcome rates by arm (2 weeks after the send)", 380).update_layout(barmode="group").show()""",
        """md:Conversions are rare: under 1% of customers bought in the two weeks, which is why uplift estimates will be noisy. Visits are about 15 times more common.""",
        """md:## Outcome rates by customer segment""",
        """for col in ["mens", "womens", "newbie", "channel", "zip_code", "history_segment"]:
    t = df.pivot_table(index=col, columns="segment", values="conversion", aggfunc="mean")[config.ARMS] * 100
    t["n"] = df[col].value_counts()
    display(Markdown(f"**Conversion rate (%) by `{col}`**"))
    display(t.round(2))""",
        """fig = go.Figure()
for arm in config.ARMS:
    g = df[df.segment == arm].groupby("history_segment")["conversion"].mean() * 100
    fig.add_trace(go.Scatter(x=g.index, y=g.values, name=arm, mode="lines+markers",
                             line=dict(color=plots.ARM_COLORS[arm], width=2), marker=dict(size=8)))
fig.update_yaxes(title="Conversion rate (%)")
fig.update_xaxes(title="Past-year spend band")
plots.style(fig, "Conversion by past-year spend and arm", 380).show()""",
        """fig = go.Figure(go.Histogram(x=df.history, nbinsx=80, marker_color=plots.SERIES[0], marker_line_width=0))
fig.update_xaxes(title="Spend in past year ($)")
fig.update_yaxes(title="Customers")
plots.style(fig, "Past-year spend is right-skewed", 320).show()
print("Spend among buyers:")
print(df.loc[df.conversion == 1, "spend"].describe())""",
        """md:## Randomisation check (FR-03)
Standardised mean differences (SMD) of every trait, each campaign vs no email; |SMD| < 0.1 is the usual bar for balance. ANOVA / chi-square p-values test all three arms at once.""",
        """bal = experiment.balance_table(df)
print("max |SMD|:", round(bal[["smd_mens", "smd_womens"]].abs().max().max(), 4), "| all balanced:", bal.balanced.all())
bal.round(4)""",
        """experiment.arm_sizes(df)""",
        """md:**Conclusion.** The data passes validation, the three arms are equal in size (chi-square p > 0.05) and every trait is balanced (max |SMD| well below 0.1). Outcome differences between arms can therefore be credited to the emails.""",
    ],
    "01_data_eda.ipynb",
)


nb(
    [
        """md:# 02 · A/B readout and baseline models (D2)

Average treatment effect of each campaign on visit, conversion and spend with 95% confidence intervals (FR-04), effects within segments, and the two baselines every uplift model must beat (FR-05): random targeting and a response model (likely buyers among the emailed).""",
        setup("", "", "from uplift_targeting import config, data, experiment, features, plots"),
        """df = data.load_hillstrom()
ate = experiment.ate_table(df)
ate[["comparison", "outcome", "mean_treated", "mean_control", "ate", "ci_low", "ci_high", "relative_lift", "p_value"]]""",
        """for o in config.OUTCOMES:
    plots.ate_figure(ate, o, f"Average effect on {o} (95% CI)").show()""",
        """md:Both campaigns lift visits, conversions and spend, and every interval excludes zero. The Men's email beats the Women's on all three outcomes. Confidence intervals use Welch's unequal-variance t-interval, which for a binary outcome matches the two-proportion z-interval.""",
        """md:## Effects within segments
If the effect varies by customer, targeting can help. A first look, before any model:""",
        """seg = pd.read_csv(T / "segment_ate.csv")
seg.pivot_table(index=["by", "level"], columns="campaign", values="ate").mul(100).round(2).rename(columns=config.CAMPAIGN_LABELS)""",
        """md:The Women's email mostly works on customers who bought women's items; the Men's email works broadly. Effects are larger in higher past-spend bands, but these within-segment estimates are noisy (see the intervals in `artifacts/tables/segment_ate.csv`).""",
        """md:## Train/test split
`features.split()` is the only place the test set is created: 70/30, stratified on arm × conversion, seed 42. Ids are saved to `artifacts/tables/split.csv`.""",
        """train, test = features.split(df)
split = pd.read_csv(T / "split.csv")
print(len(train), len(test), "| matches saved split:", set(test.customer_id) == set(split[split.split == "test"].customer_id))
pd.DataFrame({"train": train.segment.value_counts(normalize=True), "test": test.segment.value_counts(normalize=True)})""",
        """md:## Baselines on the test set
* **Random targeting**: a random order. Its expected Qini coefficient is 0.
* **Response model**: LightGBM / logistic regression trained on *emailed* customers only, predicting who buys if emailed. It ranks "sure things" and persuadables together.""",
        """m = pd.read_csv(T / "test_metrics.csv")
base = m[m.model.isin(["random", "response"]) & (m.outcome == "conversion")]
base.pivot_table(index=["campaign", "model"], columns="metric", values="estimate")""",
        """cv = pd.read_csv(T / "cv_results.csv")
cv[cv.model.isin(["random", "response"])][["outcome", "campaign", "model", "params", "cv_qini", "cv_qini_sd", "cv_repeats"]]""",
        """md:`cv_qini_sd` is the fold-to-fold standard deviation. For purchases, even random targeting moves by about ±0.1 between folds, the size of the noise floor every model has to clear on this data.""",
    ],
    "02_ab_readout_baselines.ipynb",
)


nb(
    [
        """md:# 03 · Uplift models and evaluation (D3)

Models (FR-06/07): S-learner, T-learner, class transformation (scikit-uplift), uplift random forest, X-learner and DR-learner (CausalML), each fitted per campaign against the no-email group and tuned by cross-validation on the training set only (3 repeats × 5 folds for purchases, 5 folds for visits and spend). Evaluation on the untouched test set (FR-09): Qini curve, AUUC, Qini coefficient, uplift@10/20/30% and deciles, with 300 stratified bootstrap resamples. Spend uplift (FR-15) is modelled as a regression target.""",
        setup(
            "import json",
            "Image, display",
            "from uplift_targeting import config\nfrom uplift_targeting.models import MODEL_LABELS",
        ),
        """cv = pd.read_csv(T / "cv_results.csv")
cv_conv = cv.pivot_table(index="model", columns=["outcome", "campaign"], values="cv_qini").round(4)
cv_conv.rename(index=MODEL_LABELS)""",
        """s = json.loads((config.ARTIFACTS / "summary.json").read_text())
print("Selection:", s["selection"])
print("Chosen by CV, per campaign:", {k: s[k] for k in ["best_model_conversion", "best_model_visit", "best_model_spend"]})""",
        """md:## Model selection v1 vs v2
v1 chose one model family for both campaigns from a single 5-fold CV. That CV was too noisy (random targeting scored ≈0.05), so, as declared in `docs/v2_plan.md` before running it, v2 uses 3×5-fold CV for purchases, chooses per campaign, and adds the average of the six uplift models as a candidate. Both versions were evaluated on the test set once each, so v2's numbers carry a small optimism from the second look.""",
        """V1 = config.ARTIFACTS / "v1"
s1 = json.loads((V1 / "summary.json").read_text())
m1, m2 = pd.read_csv(V1 / "tables" / "test_metrics.csv"), pd.read_csv(T / "test_metrics.csv")
def chosen(summ, c):
    b = summ["best_model_conversion"]
    return b[c] if isinstance(b, dict) else b
rows = []
for ver, summ, mm in [("v1", s1, m1), ("v2", s, m2)]:
    for c in ["mens", "womens"]:
        name = chosen(summ, c)
        r = mm[(mm.outcome == "conversion") & (mm.campaign == c) & (mm.model == name) & (mm.metric == "qini_coef")].iloc[0]
        resp = mm[(mm.outcome == "conversion") & (mm.campaign == c) & (mm.model == "response") & (mm.metric == "qini_coef")].iloc[0]
        rows.append({"version": ver, "campaign": c, "chosen model": MODEL_LABELS[name],
                     "test Qini": f"{r.estimate:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]",
                     "response model Qini": f"{resp.estimate:.3f}"})
pd.DataFrame(rows)""",
        """cv2 = pd.read_csv(T / "cv_results.csv")
cv2[cv2.outcome == "conversion"].pivot_table(index="model", columns="campaign", values=["cv_qini", "cv_qini_sd"]).round(4).rename(index=MODEL_LABELS)""",
        """md:## Test-set results: purchase (conversion)""",
        """m = pd.read_csv(T / "test_metrics.csv")
def table(outcome):
    t = m[m.outcome == outcome].copy()
    t["value"] = t.apply(lambda r: f"{r.estimate:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]", axis=1)
    return t.pivot_table(index="model", columns=["campaign", "metric"], values="value", aggfunc="first").rename(index=MODEL_LABELS)
table("conversion")[[("mens", "qini_coef"), ("mens", "auuc"), ("womens", "qini_coef"), ("womens", "auuc")]]""",
        """for c in ["mens", "womens"]:
    display(Image(F / f"qini_conversion_{c}.png", width=850))
    display(Image(F / f"qini_coef_conversion_{c}.png", width=700))""",
        """m[(m.outcome == "conversion") & m.metric.str.startswith("uplift@")].pivot_table(
    index="model", columns=["campaign", "metric"], values="estimate").mul(100).round(2).rename(index=MODEL_LABELS)""",
        """md:## Is the chosen model better than the baselines?
Paired bootstrap: the same resamples are applied to every model, so the difference in Qini coefficient has its own interval.""",
        """pd.read_csv(T / "paired_differences.csv").round(4)""",
        """md:## Deciles""",
        """for c in ["mens", "womens"]:
    display(Image(F / f"deciles_conversion_{c}.png", width=750))
    display(pd.read_csv(T / f"deciles_conversion_{c}.csv").round(4))""",
        """md:## Visit (more events) and spend (FR-15)""",
        """table("visit")[[("mens", "qini_coef"), ("womens", "qini_coef")]]""",
        """for c in ["mens", "womens"]:
    display(Image(F / f"qini_visit_{c}.png", width=850))""",
        """table("spend")[[("mens", "qini_coef"), ("womens", "qini_coef")]]""",
        """for c in ["mens", "womens"]:
    display(Image(F / f"qini_spend_{c}.png", width=850))""",
        """md:## Reading the results
See the business report and README for the narrative. In short:
* Purchases are rare (≈1%), so model rankings on conversion are noisy: the bootstrap intervals of most models overlap each other and the response baseline.
* The pre-declared v2 selection did worse on the test set than v1 for the Women's email (0.081 vs 0.146), well within the noise. Neither CV procedure can reliably pick a purchase model on this data.
* The Women's campaign shows a clearer targeting signal than the Men's campaign, whose effect is spread more evenly across customers.
* Visit uplift (≈15× more events) gives the most stable signal, especially for the Women's email.
* Spend uplift is the noisiest target: a few large orders dominate.""",
    ],
    "03_uplift_models.ipynb",
)


nb(
    [
        """md:# 04 · Targeting policy, profit simulator and explainability (D4/D5)

Two-treatment policy (FR-08): each customer gets the campaign with the higher expected profit, if that profit is positive:

$$\\text{profit}_i = \\widehat{\\text{uplift}}_i \\cdot \\text{AOV} \\cdot \\text{margin} - \\text{discount} \\cdot \\text{AOV} \\cdot \\widehat{P}(\\text{buy} \\mid \\text{emailed})_i - \\text{send cost}$$

The discount term is an addition agreed with the client: a coupon in the email is paid on every emailed customer's purchase, including the "sure things". Defaults: margin 30%, discount 15%, send cost Rs 0.25 per email.

Profit simulator (FR-10), SHAP explanations and customer profiles (FR-11), the target list export (FR-13) and the Criteo scalability check (FR-14).""",
        setup("import json", "Image, display", "from uplift_targeting import config"),
        """s = json.loads((config.ARTIFACTS / "summary.json").read_text())
print(f"Average order value (train): ${s['aov_train']:.2f} | margin {s['margin']:.0%} | "
      f"discount {s['discount']:.0%} | send cost ${s['cost_per_email']:.4f} (Rs {s['cost_per_email'] * config.DEFAULT_USD_TO_INR:.2f})/email")
ate = pd.read_csv(T / "ate.csv").query("outcome == 'conversion'").set_index("comparison")
for k in ["Men's vs No email", "Women's vs No email"]:
    p1, lift = ate.loc[k, "mean_treated"], ate.loc[k, "ate"]
    be = (s["cost_per_email"] / s["aov_train"] + s["discount"] * p1) / s["margin"]
    print(f"{k}: break-even uplift {be:.3%} vs average uplift {lift:.3%}")
print("Recommended contact share (chosen on training out-of-fold predictions):",
      {k: s[k] for k in ["recommended_share_uplift", "recommended_share_response", "recommended_share_spend"]})""",
        """md:## Strategies on the test set
The share for each strategy was picked on out-of-fold predictions for the *training* customers; the numbers below are the *test* outcome at that share, scaled to 64,000 customers.""",
        """h = pd.DataFrame(s["headline"]).T
h""",
        """md:### v1 vs v2 selection (same economics)""",
        """s1 = json.loads((config.ARTIFACTS / "v1" / "summary.json").read_text())
cmp = pd.DataFrame({ver: {k: v["incr_profit"] for k, v in summ["headline"].items()} for ver, summ in [("v1", s1), ("v2", s)]})
cmp.loc["Recommended share (uplift)"] = [s1["recommended_share_uplift"], s["recommended_share_uplift"]]
cmp.round(2)""",
        """pd.DataFrame(s["profit_ci"]).T.rename_axis("bootstrap of profit (test)")""",
        """display(Image(F / "profit_curves.png", width=900))
display(Image(F / "conversion_curves.png", width=900))""",
        """md:## Sensitivity to discount and margin
For each discount × margin the contact share is re-chosen on training data and the profit measured on test (send cost fixed at Rs 0.25).""",
        """sens = pd.read_csv(T / "sensitivity.csv").drop(columns="cost_per_email")
sens.style.format({"discount": "{:.0%}", "margin": "{:.0%}", "uplift_share": "{:.0%}", "response_share": "{:.0%}", "uplift_profit": "{:,.0f}",
                   "response_profit": "{:,.0f}", "everyone_profit": "{:,.0f}"})""",
        """md:## Explainability (FR-11)
SHAP is computed on a surrogate LightGBM regressor that reproduces the chosen model's predicted uplift (R² below). Importance is in percentage points of predicted uplift.""",
        """for c in ["mens", "womens"]:
    print(c, "surrogate R²:", round(s["explain"][c]["surrogate_r2"], 4))
    display(Image(F / f"shap_{c}.png", width=750))
    display(pd.read_csv(T / f"shap_importance_{c}.csv").head(8).round(5))""",
        """for k in ["persuadables", "bottom_decile", "sleeping_dogs"]:
    if s["explain"]["profiles"].get(k):
        print("•", s["explain"]["profiles"][k], "\\n")
print("Observed effect among predicted sleeping dogs:", {k: round(v, 4) for k, v in s["explain"]["sleeping_dogs_observed_effect"].items()})""",
        """pd.read_csv(T / "profile_persuadables.csv").round(3)""",
        """md:## Target list (FR-13)""",
        """tl = pd.read_csv(config.ARTIFACTS / "target_list.csv")
print(s["target_list"])
tl.head(10)""",
        """tl.groupby("decile")[["predicted_uplift", "expected_profit_usd"]].mean().round(5)""",
        """md:## Criteo 10% sample (FR-14)""",
        """cr = config.CRITEO_DIR / "criteo_results.csv"
if cr.exists():
    display(json.loads((config.CRITEO_DIR / "criteo_summary.json").read_text()))
    display(pd.read_csv(cr)[["outcome", "label", "train_rows", "train_seconds", "auuc", "auuc_ci_low", "auuc_ci_high", "qini_coef", "qini_ci_low", "qini_ci_high"]].round(4))
    for o in ["visit", "conversion"]:
        display(Image(config.CRITEO_DIR / f"criteo_qini_{o}.png", width=850))
else:
    print("Run `python run_criteo.py` first.")""",
    ],
    "04_policy_simulator_explain.ipynb",
)
print("ok")
