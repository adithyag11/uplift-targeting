"""The business report quotes the pipeline's results: check every quoted figure still matches.

Each expected string is recomputed from artifacts/ (written by run_pipeline.py and
run_criteo.py) and must appear in docs/report/report.md. If the pipeline changes a result,
this test names the figure the report needs updating for.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from uplift_targeting.models import MODEL_LABELS

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
TAB = ART / "tables"
REPORT = ROOT / "docs" / "report" / "report.md"

pytestmark = pytest.mark.skipif(
    not (REPORT.exists() and (ART / "summary.json").exists()), reason="report or artifacts missing"
)

MINUS = "−"


def num(x: float, dec: int) -> str:
    """Report style: typographic minus sign."""
    s = f"{abs(x):.{dec}f}"
    return (MINUS + s) if round(x, dec) < 0 else s


def signed(x: float, dec: int) -> str:
    return num(x, dec) if round(x, dec) < 0 else "+" + num(x, dec)


def usd(x: float, step: int = 1) -> str:
    v = round(x / step) * step
    s = f"${abs(v):,.0f}"
    return (MINUS + s) if v < 0 else s


def pts(row, scale=100, dec=2) -> str:
    return (
        f"{signed(row.ate * scale, dec)} pts ({num(row.ci_low * scale, dec)} to "
        f"{num(row.ci_high * scale, dec)})"
    )


def qini(row) -> str:
    return f"{num(row.estimate, 3)} ({num(row.ci_low, 3)} to {num(row.ci_high, 3)})"


@pytest.fixture(scope="module")
def ctx():
    s = json.loads((ART / "summary.json").read_text())
    return {
        "text": " ".join(REPORT.read_text().split()),  # ignore line wrapping
        "s": s,
        "v1": json.loads((ART / "v1" / "summary.json").read_text()),
        "ate": pd.read_csv(TAB / "ate.csv").set_index(["comparison", "outcome"]),
        "seg": pd.read_csv(TAB / "segment_ate.csv"),
        "m": pd.read_csv(TAB / "test_metrics.csv"),
        "m1": pd.read_csv(ART / "v1" / "tables" / "test_metrics.csv"),
        "pair": pd.read_csv(TAB / "paired_differences.csv"),
        "sens": pd.read_csv(TAB / "sensitivity.csv"),
        "prof": pd.read_csv(TAB / "profile_persuadables.csv").set_index("trait"),
        "dec_m": pd.read_csv(TAB / "deciles_conversion_mens.csv"),
        "bal": pd.read_csv(TAB / "balance.csv"),
        "criteo": json.loads((ART / "criteo" / "criteo_summary.json").read_text()),
    }


def check(ctx, expected: list[str]) -> None:
    missing = [e for e in expected if e not in ctx["text"]]
    assert not missing, f"report.md does not contain: {missing}"


def test_experiment_figures(ctx):
    ate = ctx["ate"]
    men, women = "Men's vs No email", "Women's vs No email"
    exp = [
        pts(ate.loc[(men, "conversion")]),
        pts(ate.loc[(women, "conversion")]),
        pts(ate.loc[(men, "visit")], dec=1),
        pts(ate.loc[(women, "visit")], dec=1),
        f"{ate.loc[(men, 'conversion')].mean_control:.2%}",
        f"{ate.loc[(men, 'conversion')].mean_treated:.2%}",
        f"{ate.loc[(men, 'visit')].mean_control:.1%}",
        f"+{ate.loc[(men, 'conversion')].ate * 100:.2f} percentage points",
        f"{ctx['s']['balance_max_abs_smd']:.3f}",
    ]
    for k in (men, women):
        r = ate.loc[(k, "spend")]
        exp.append(f"+${r.ate:.2f} ({r.ci_low:.2f} to {r.ci_high:.2f})")
    r = ate.loc[("Men's vs Women's", "conversion")]
    exp.append(f"+{r.ate * 100:.2f} points, {r.ci_low * 100:.2f} to {r.ci_high * 100:.2f}")
    check(ctx, exp)


def test_segment_figures(ctx):
    seg = ctx["seg"]
    exp = []
    for by, level in [
        ("womens", "1"),
        ("womens", "0"),
        ("newbie", "1"),
        ("newbie", "0"),
        ("channel", "Multichannel"),
        ("zip_code", "Rural"),
    ]:
        for campaign in ("mens", "womens"):
            r = seg[(seg.by == by) & (seg.level.astype(str) == level) & (seg.campaign == campaign)]
            exp.append(pts(r.iloc[0]))
    p = seg.pivot_table(index=["by", "level"], columns="campaign", values="ate")
    n, wins = len(p), int((p.mens > p.womens).sum())
    exp += [f"in {wins} of the {n} customer groups", f"Of the {n} groups"]
    check(ctx, exp)


def test_model_figures(ctx):
    m, m1, s = ctx["m"], ctx["m1"], ctx["s"]

    def row(t, campaign, model, outcome="conversion"):
        return t[
            (t.outcome == outcome)
            & (t.campaign == campaign)
            & (t.model == model)
            & (t.metric == "qini_coef")
        ].iloc[0]

    exp = []
    for c in ("mens", "womens"):
        exp.append(qini(row(m, c, s["best_model_conversion"][c])))
        exp.append(qini(row(m1, c, ctx["v1"]["best_model_conversion"])))
        exp.append(qini(row(m, c, "response")))
        exp.append(f"{num(row(m, c, 'random').estimate, 3)} |")
    vis = s["best_model_visit"]["womens"]
    exp.append(f"Qini {row(m, 'womens', vis, 'visit').estimate:.3f} against")
    exp.append(f"against {row(m, 'womens', 'response', 'visit').estimate:.3f}")
    pr = ctx["pair"]
    p = pr[(pr.outcome == "visit") & (pr.campaign == "womens") & (pr.vs == "response")].iloc[0]
    exp.append(f"wins in {p.p_best_better:.0%} of resamples")
    exp.append(f"({s['n_test']:,} customers)")
    check(ctx, exp)


def test_explanation_figures(ctx):
    e, prof = ctx["s"]["explain"], ctx["prof"]
    dogs = e["sleeping_dogs_observed_effect"]
    d = ctx["dec_m"]
    women_share = prof.loc["Bought women's items", "group"]
    exp = [
        f"flag {e['profiles']['share_sleeping_dogs_test']:.1%} of test customers",
        f"({signed(dogs['ate'] * 100, 1)} points, range {num(dogs['ci_low'] * 100, 1)} to "
        f"{signed(dogs['ci_high'] * 100, 1)})",
        f"({signed(d[d.decile == 10].observed_uplift.iloc[0] * 100, 1)} points)",
        f"spent ${prof.loc['Spend in past year ($)', 'group']:.0f} in the past",
        f"(average ${prof.loc['Spend in past year ($)', 'everyone']:.0f})",
        f"{women_share:.0%} had bought women's",
        f"(average {prof.loc['Channel: Multichannel', 'everyone']:.0%})",
    ]
    check(ctx, exp)


def test_profit_figures(ctx):
    s, ate = ctx["s"], ctx["ate"]
    aov, margin, cost, n = s["aov_train"], s["margin"], s["cost_per_email"], s["population"]
    exp = [f"${aov:.2f}", f"{margin:.0%}", f"{s['discount']:.0%} coupon"]
    # break-even uplift by coupon, and what each email achieves
    for k in ("Men's vs No email", "Women's vs No email"):
        r = ate.loc[(k, "conversion")]
        for d, dec in [(0.0, 3), (0.10, 2), (0.15, 2), (0.20, 2)]:
            be = (cost / aov + d * r.mean_treated) / margin * 100
            exp.append(f"{be:.{dec}f} pts / ")
        exp.append(f"/ **{r.ate * 100:.2f} pts**")
    # per-email and per-64k profit of each email from the experiment
    per = {}
    for k, key in (("Men's vs No email", "men"), ("Women's vs No email", "women")):
        r = ate.loc[(k, "conversion")]
        for d in (0.0, 0.10, 0.15):
            per[(key, d)] = [
                u * aov * margin - d * aov * r.mean_treated - cost
                for u in (r.ate, r.ci_low, r.ci_high)
            ]
    exp += [
        f"${per[('men', 0.0)][0]:.2f} per Men's email",
        f"${per[('women', 0.0)][0]:.2f} per",
        f"loses about ${-per[('women', 0.15)][0]:.2f} per email",
        f"**{usd(per[('men', 0.0)][0] * n, 100)} extra profit per 64,000 customers**",
    ]
    for d, label in [(0.0, "no coupon"), (0.10, "a 10% coupon"), (0.15, "a 15% coupon")]:
        mid, lo, hi = (v * n for v in per[("men", d)])
        lo_s = usd(lo, 100)
        hi_s = ("+" if lo < 0 else "") + usd(hi, 100)
        exp.append(f"{usd(mid, 100)} with {label} ({lo_s} to {hi_s})")
    # strategies on the test customers
    h, ci = s["headline"], s["profit_ci"]
    for name, cname in [
        ("Email by uplift", "Email by uplift"),
        ("Email likely buyers", "Email likely buyers"),
        ("Email everyone (random order)", "Email everyone"),
    ]:
        exp.append(
            f"| {h[name]['share']:.0%} | {usd(h[name]['incr_profit'])} | "
            f"{usd(ci[cname]['ci_low'])} to {usd(ci[cname]['ci_high'])} |"
        )
    gap = h["Email by uplift"]["incr_profit"] - h["Email everyone (random order)"]["incr_profit"]
    u = ci["uplift_minus_everyone"]
    exp += [
        f"recommended {s['recommended_share_uplift']:.0%}",
        f"earns {usd(-gap)} *less*",
        f"(range {usd(u['ci_low'])} to +{usd(u['ci_high'])})",
        f"beats it in {1 - ci['uplift_minus_response']['p_positive']:.0%} of resamples",
    ]
    sens = ctx["sens"]
    zero = sens[(sens.discount == 0) & (sens.margin.round(2) == margin)].iloc[0]
    exp += [
        f"emailing everyone earns about {usd(zero.everyone_profit, 100)}",
        f"likely buyers about {usd(zero.response_profit, 100)}",
    ]
    t = s["target_list"]
    exp += [
        f"{t['contacted']:,} of 64,000",
        f"{t['mens']:,} Men's",
        f"{t['womens']:,} Women's",
    ]
    check(ctx, exp)


def test_runtime_and_criteo(ctx):
    exp = [
        f"about {round(ctx['s']['runtime_seconds'] / 60)} minutes",
        f"{ctx['criteo']['rows'] / 1e6:.1f} million rows",
        f"about {round(ctx['criteo']['total_seconds'], -1):.0f} seconds",
    ]
    check(ctx, exp)


def test_report_figures_exist():
    import re

    for src in re.findall(r'src="([^"]+)"', REPORT.read_text()):
        assert (REPORT.parent / src).exists(), src


# --- project report (docs/project_report/project_report.md) ------------------------------------
# Its results tables are generated from artifacts/ by scripts/build_report.py; these checks cover
# the figures quoted in the prose.

PROJECT = ROOT / "docs" / "project_report" / "project_report.md"


@pytest.fixture(scope="module")
def proj(ctx):
    if not PROJECT.exists():
        pytest.skip("project report missing")
    return {**ctx, "text": " ".join(PROJECT.read_text().split())}


def test_project_data_and_experiment(proj):
    sizes = pd.read_csv(TAB / "arm_sizes.csv").set_index("arm")
    bal = proj["bal"]
    s = proj["s"]
    exp = [
        f"{sizes.loc['Mens E-Mail', 'n']:,} received a Men's",
        f"{sizes.loc['Womens E-Mail', 'n']:,} a Women's",
        f"{sizes.loc['No E-Mail', 'n']:,} no email",
        f"p = {sizes.equal_split_p_value.iloc[0]:.2f}",
        f"at most {s['balance_max_abs_smd']:.3f} in absolute value",
        f"between {bal.p_value.min():.2f} and {bal.p_value.max():.2f}",
        f"({s['n_train']:,} training, {s['n_test']:,} test customers)",
    ]
    seg = proj["seg"]
    for by in ("womens", "newbie"):
        r = seg[(seg.by == by) & (seg.level.astype(str) == "1") & (seg.campaign == "womens")]
        exp.append(f"({signed(r.ate.iloc[0] * 100, 2)} points)")
    p = seg.pivot_table(index=["by", "level"], columns="campaign", values="ate")
    exp.append(f"in {int((p.mens > p.womens).sum())} of the {len(p)} groups checked")
    check(proj, exp)


def test_project_models_and_profit(proj):
    s, m = proj["s"], proj["m"]
    e = s["explain"]
    q = m[(m.outcome == "conversion") & (m.campaign == "womens") & (m.metric == "qini_coef")]
    top2 = q.sort_values("estimate", ascending=False).head(2)
    exp = [
        f"(R² of {e['womens']['surrogate_r2']:.2f} for the Women's and "
        f"{e['mens']['surrogate_r2']:.3f} for the Men's model)",
        f"the {MODEL_LABELS[top2.model.iloc[0]]} ({top2.estimate.iloc[0]:.3f}) and "
        f"{MODEL_LABELS[top2.model.iloc[1]]} ({top2.estimate.iloc[1]:.3f}) did best on test",
    ]
    pr = proj["pair"]
    v = pr[(pr.outcome == "visit") & (pr.campaign == "womens") & (pr.vs == "response")].iloc[0]
    exp.append(
        f"(difference {signed(v.diff_mean, 3)}, interval {signed(v.ci_low, 3)} to "
        f"{signed(v.ci_high, 3)})"
    )
    ate = proj["ate"]
    aov, margin, cost = s["aov_train"], s["margin"], s["cost_per_email"]
    for k in ("Women's vs No email", "Men's vs No email"):
        r = ate.loc[(k, "conversion")]
        be = (cost / aov + s["discount"] * r.mean_treated) / margin * 100
        exp.append(f"{be:.2f} points against")
        exp.append(f"{r.ate * 100:.2f}")
    t = s["target_list"]
    exp += [
        f"{t['contacted']:,} of 64,000 customers ({t['mens']:,} Men's, {t['womens']:,} Women's)",
        f"spent ${proj['prof'].loc['Spend in past year ($)', 'group']:.0f} in the past year",
        f"{e['profiles']['share_sleeping_dogs_test']:.1%} of test customers, almost all rural",
        f"about {round(s['runtime_seconds'] / 60)} minutes",
    ]
    check(proj, exp)


def test_project_criteo(proj):
    c = proj["criteo"]
    exp = [
        f"{c['rows']:,} users",
        f"{c['treated_share']:.0%} treated",
        f"{c['visit_rate']:.1%} visit rate and {c['conversion_rate']:.2%} conversion",
        f"{c['train_rows']:,} Criteo training rows",
        f"{c['test_rows']:,} test rows",
        f"about {round(c['total_seconds'], -1):.0f} seconds",
    ]
    check(proj, exp)
