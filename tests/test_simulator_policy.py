import numpy as np
import pandas as pd
import pytest

from uplift_targeting import config, policy, simulator


def test_expected_profit_formula():
    assert policy.expected_profit(np.array([0.01]), 100, 0.3, 0.1)[0] == pytest.approx(0.2)


def test_recommend_picks_best_campaign_and_respects_profit():
    um = np.array([0.02, 0.001, -0.01, 0.03])
    uw = np.array([0.01, 0.010, -0.02, 0.00])
    rec = policy.recommend(um, uw, aov=100, margin=0.3, cost=0.1)
    assert rec["best_campaign"].tolist() == ["mens", "womens", "mens", "mens"]
    # break-even uplift = 0.1 / 30 = 0.0033 -> customer 2 (0.01) yes, customer 3 negative no
    assert rec["recommendation"].tolist() == ["mens", "womens", "none", "mens"]
    assert rec.loc[3, "rank"] == 1


def test_expected_profit_with_discount():
    # 0.01 x 100 x 0.3 = 0.30 gain; coupon 0.15 x 100 x 0.05 = 0.75; send 0.01
    p = policy.expected_profit(np.array([0.01]), 100, 0.3, 0.01, discount=0.15, p_buy=0.05)
    assert p[0] == pytest.approx(0.30 - 0.75 - 0.01)


def test_discount_skips_sure_things_and_can_switch_campaign():
    # same uplift, but customer 0 buys anyway far more often -> coupon cost makes it unprofitable
    um = np.array([0.02, 0.02])
    rec = policy.recommend(
        um,
        um / 2,
        aov=100,
        margin=0.3,
        cost=0.0,
        discount=0.15,
        p_buy_mens=np.array([0.5, 0.03]),
        p_buy_womens=np.array([0.01, 0.01]),
    )
    assert rec.loc[0, "best_campaign"] == "womens"  # lower coupon bill wins
    assert rec["recommendation"].tolist() == ["womens", "mens"]
    no_disc = policy.recommend(um, um / 2, aov=100, margin=0.3, cost=0.0)
    assert no_disc["best_campaign"].tolist() == ["mens", "mens"]


def test_recommend_budget_limit():
    um = np.array([0.05, 0.04, 0.03, 0.02])
    rec = policy.recommend(um, um / 2, aov=100, margin=0.3, cost=0.1, max_contacts=2)
    assert rec["contact"].sum() == 2
    assert rec.loc[rec.contact, "uplift_mens"].min() == 0.04


def test_average_order_value():
    df = pd.DataFrame({"conversion": [1, 1, 0], "spend": [100.0, 50.0, 0.0]})
    assert policy.average_order_value(df) == 75.0


def test_deciles():
    d = policy.deciles(np.arange(100))
    assert d[99] == 1 and d[0] == 10 and np.bincount(d)[1:].tolist() == [10] * 10


def _experiment(n=6000, seed=0):
    """Men's email adds +10pp only for half the customers (x=1); Women's adds nothing."""
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 2, n)
    seg = rng.choice(config.ARMS, n)
    p = 0.05 + 0.10 * x * (seg == config.MENS)
    conv = (rng.random(n) < p).astype(int)
    return pd.DataFrame(
        {
            "segment": seg,
            "conversion": conv,
            "spend": conv * 100.0,
            "uplift_mens": 0.1 * x + rng.normal(0, 0.001, n),
            "uplift_womens": np.zeros(n),
            "response_mens": rng.random(n),
            "response_womens": rng.random(n),
        }
    )


def test_incremental_curve_recovers_true_effect():
    f = _experiment()
    s = simulator.Strategy("u", f.uplift_mens.to_numpy(), np.full(len(f), "mens"))
    c = simulator.incremental_curve(s, f.segment, f.conversion, f.spend)
    half = c[c.share == 0.5].iloc[0]
    # contacting the x=1 half gains about 0.10 x 3000 = 300 conversions
    assert half["incr_conversions"] == pytest.approx(300, rel=0.25)
    # the other half adds roughly nothing
    full = c.iloc[-1]
    assert full["incr_conversions"] == pytest.approx(half["incr_conversions"], rel=0.25)
    assert c.iloc[0]["incr_conversions"] == 0 and c.iloc[0]["contacts"] == 0


def test_price_and_best_share():
    f = _experiment()
    curves = simulator.all_curves(f, "mens")
    priced = simulator.price(curves, margin=0.3, cost=1.0, population=12000)
    assert priced["contacts"].max() == pytest.approx(12000)
    r = priced.iloc[50]
    assert r["incr_profit"] == pytest.approx(r["incr_revenue"] * 0.3 - r["contacts"] * 1.0)
    best = simulator.best_share(priced, "Email by uplift")
    assert 0.35 <= best["share"] <= 0.65  # stops once the persuadable half is reached
    limited = simulator.best_share(priced, "Email by uplift", max_share=0.2)
    assert limited["share"] <= 0.2


def test_uplift_beats_random_and_response():
    f = _experiment()
    priced = simulator.price(simulator.all_curves(f, "mens"), 0.3, 1.0)
    tbl = simulator.summary_table(priced).set_index("strategy")
    assert (
        tbl.loc["Email by uplift", "incr_profit"]
        > tbl.loc["Email everyone (random order)", "incr_profit"]
    )
    assert tbl.loc["Email by uplift", "incr_profit"] > tbl.loc["Email likely buyers", "incr_profit"]
    assert tbl.loc["Email nobody", "incr_profit"] == 0


def test_discount_cost_in_price():
    f = _experiment()
    curves = simulator.all_curves(f, "mens")
    plain = simulator.price(curves, 0.3, 0.0)
    disc = simulator.price(curves, 0.3, 0.0, discount=0.2)
    last = disc[disc.strategy == "Email everyone (random order)"].iloc[-1]
    # coupon = 20% of what emailed customers spend: everyone emailed -> ~ mean spend if emailed x n
    emailed_spend = f.loc[f.segment == config.MENS, "spend"].mean() * len(f)
    assert last["discount_cost"] == pytest.approx(0.2 * emailed_spend, rel=1e-9)
    assert (disc["incr_profit"] <= plain["incr_profit"] + 1e-9).all()


def test_discount_changes_uplift_ranking():
    f = _experiment()
    # make the x=1 persuadables also heavy 'sure thing' buyers in the response score
    f["response_mens"] = np.where(f.uplift_mens > 0.05, 0.9, 0.01)
    plain = simulator.build_strategies(f, "mens")[0]
    heavy = simulator.build_strategies(f, "mens", discount_ratio=1.0)[0]
    assert np.corrcoef(plain.score, heavy.score)[0, 1] < 0


def test_random_line_is_linear():
    f = _experiment()
    s = simulator.Strategy("e", np.random.default_rng(0).random(len(f)), np.full(len(f), "mens"))
    line = simulator.random_line(simulator.incremental_curve(s, f.segment, f.conversion, f.spend))
    assert line["incr_conversions"].iloc[50] == pytest.approx(line["incr_conversions"].iloc[-1] / 2)


def test_bootstrap_weights_in_curve():
    f = _experiment()
    s = simulator.Strategy("u", f.uplift_mens.to_numpy(), np.full(len(f), "mens"))
    base = simulator.incremental_curve(s, f.segment, f.conversion, f.spend)
    same = simulator.incremental_curve(s, f.segment, f.conversion, f.spend, w=np.ones(len(f)))
    assert np.allclose(base.incr_conversions, same.incr_conversions)
