import numpy as np
import pandas as pd
import pytest

from uplift_targeting import config, experiment, explain, features, models, tuning
from uplift_targeting.data import clean
from uplift_targeting.evaluation import qini_coefficient


def test_smd():
    assert experiment.standardized_mean_difference([1, 2, 3], [1, 2, 3]) == 0
    assert experiment.standardized_mean_difference([0, 0], [0, 0]) == 0
    assert experiment.standardized_mean_difference([2, 3, 4], [1, 2, 3]) == pytest.approx(1.0)


def test_balance_table_flags_random_data_as_balanced(raw):
    bt = experiment.balance_table(clean(raw))
    assert {"smd_mens", "smd_womens", "p_value", "balanced"} <= set(bt.columns)
    assert bt["balanced"].mean() > 0.9


def test_arm_sizes(raw):
    s = experiment.arm_sizes(clean(raw))
    assert s["n"].sum() == len(raw) and s["equal_split_p_value"].iloc[0] > 0.001


def test_diff_in_means_matches_known_values():
    rng = np.random.default_rng(0)
    yt = (rng.random(20000) < 0.12).astype(int)
    yc = (rng.random(20000) < 0.10).astype(int)
    r = experiment.diff_in_means(yt, yc)
    se = np.sqrt(yt.var(ddof=1) / len(yt) + yc.var(ddof=1) / len(yc))
    assert r["ate"] == pytest.approx(yt.mean() - yc.mean())
    assert r["ci_high"] - r["ate"] == pytest.approx(1.96 * se, rel=1e-3)
    assert r["ci_low"] < 0.02 < r["ci_high"] and r["p_value"] < 0.001


def test_diff_in_means_zero_variance():
    r = experiment.diff_in_means([0, 0, 0], [0, 0])
    assert r["ate"] == 0 and r["ci_low"] == r["ci_high"] == 0 and np.isnan(r["p_value"])


def test_ate_and_segment_tables(raw):
    df = clean(raw)
    ate = experiment.ate_table(df)
    assert len(ate) == 9
    seg = experiment.segment_ate(df, "mens")
    mens_effect = seg[(seg.campaign == "mens")].set_index("mens")["ate"]
    assert mens_effect[1] > mens_effect[0]  # synthetic data: Men's email works on mens=1


@pytest.mark.parametrize("name", models.BINARY_MODELS)
def test_binary_models_find_signal(raw, name):
    df = clean(raw)
    cd = features.campaign_data(df, "mens")
    params = models.param_grid(name, "conversion")[0]
    if name == "uplift_rf":
        params = {**params, "n_estimators": 10, "min_samples_leaf": 50}
    elif params.get("base") == "lgbm":
        # the production leaf size (300) is too coarse for a 2,000-row fixture
        params = {**params, "min_child_samples": 50}
    m = models.UpliftModel(name, True, params).fit(cd.X, cd.t, cd.y["conversion"])
    u = m.predict(cd.X)
    assert u.shape == (len(cd.t),) and np.isfinite(u).all()
    if name in models.UPLIFT_MODELS:
        # in-sample, the Men's-buyer signal should be picked up
        assert np.corrcoef(u, cd.X["mens"])[0, 1] > 0


@pytest.mark.parametrize("name", models.BINARY_MODELS)
def test_models_are_reproducible(raw, name):
    cd = features.campaign_data(clean(raw), "mens")
    params = models.param_grid(name, "conversion")[0]
    if name == "uplift_rf":
        params = {**params, "n_estimators": 5, "min_samples_leaf": 50}
    preds = [
        models.UpliftModel(name, True, params).fit(cd.X, cd.t, cd.y["conversion"]).predict(cd.X)
        for _ in range(2)
    ]
    assert np.array_equal(preds[0], preds[1])


@pytest.mark.parametrize("name", models.REGRESSION_MODELS)
def test_regression_models_run(raw, name):
    df = clean(raw)
    cd = features.campaign_data(df, "mens")
    m = models.UpliftModel(name, False, models.param_grid(name, "spend")[0]).fit(
        cd.X, cd.t, cd.y["spend"]
    )
    assert np.isfinite(m.predict(cd.X.iloc[:5])).all()


def test_model_errors(raw):
    cd = features.campaign_data(clean(raw), "mens")
    with pytest.raises(ValueError):
        models.UpliftModel("class_transformation", False).fit(cd.X, cd.t, cd.y["spend"])
    with pytest.raises(ValueError):
        models.UpliftModel("nope").fit(cd.X, cd.t, cd.y["conversion"])
    with pytest.raises(ValueError):
        models.param_grid("nope", "conversion")


def test_tuning_returns_best(raw):
    cd = features.campaign_data(clean(raw), "mens")
    res = tuning.tune("t_learner", cd.X, cd.t, cd.y["conversion"], "conversion", folds=3)
    assert res["cv_qini"] == res["table"]["cv_qini"].max()
    assert res["oof"].shape == (1, len(cd.t))
    assert qini_coefficient(res["oof"][0], cd.y["conversion"], cd.t) > 0


def test_repeated_cv_and_ensemble(raw):
    cd = features.campaign_data(clean(raw), "mens")
    y = cd.y["conversion"]
    one = tuning.tune("t_learner", cd.X, cd.t, y, "conversion", folds=3)
    rep = tuning.tune("t_learner", cd.X, cd.t, y, "conversion", folds=3, repeats=2)
    assert one["oof"].shape == (1, len(y)) and rep["oof"].shape == (2, len(y))
    # repeat 0 uses the same splits as single CV
    assert np.allclose(rep["oof"][0], one["oof"][0])
    s_ = tuning.tune("s_learner", cd.X, cd.t, y, "conversion", folds=3, repeats=2)
    mean, sd = tuning.ensemble_cv([rep["oof"], s_["oof"]], cd.t, y, folds=3, repeats=2)
    assert np.isfinite(mean) and sd >= 0
    # an ensemble of one model scores exactly like that model
    m1, _ = tuning.ensemble_cv([rep["oof"]], cd.t, y, folds=3, repeats=2)
    assert m1 == pytest.approx(rep["cv_qini"])


def test_ensemble_model_averages_members(raw):
    cd = features.campaign_data(clean(raw), "mens")
    y = cd.y["conversion"]
    p = {**models.param_grid("t_learner", "conversion")[0], "min_child_samples": 50}
    members = [["t_learner", p], ["s_learner", p]]
    ens = models.UpliftModel("ensemble", True, {"members": members}).fit(cd.X, cd.t, y)
    single = [models.UpliftModel(n, True, q).fit(cd.X, cd.t, y).predict(cd.X) for n, q in members]
    assert np.allclose(ens.predict(cd.X), np.mean(single, axis=0))


def test_select_best_v1_v2():
    from uplift_targeting.pipeline import select_best

    cv = pd.DataFrame(
        {
            "outcome": ["conversion"] * 6,
            "campaign": ["mens"] * 3 + ["womens"] * 3,
            "model": ["t_learner", "s_learner", "ensemble"] * 2,
            "cv_qini": [0.10, 0.00, 0.02, 0.00, 0.06, 0.09],
        }
    )
    assert select_best(cv, "conversion", "v1") == {"mens": "t_learner", "womens": "t_learner"}
    assert select_best(cv, "conversion", "v2") == {"mens": "t_learner", "womens": "ensemble"}


def test_explain(raw):
    df = clean(raw)
    X = features.encode(df)
    u = 0.05 * df["mens"].to_numpy() + 0.001 * df["recency"].to_numpy()
    sur, r2 = explain.fit_surrogate(X, u)
    assert r2 > 0.9
    sv = explain.shap_values(sur, X)
    imp = explain.shap_importance(sv)
    assert imp["feature"].iloc[0] == "mens"
    direction = explain.shap_direction(sv, X).set_index("feature")["direction"]
    assert direction["mens"] > 0.9
    prof = explain.segment_profile(df, df["mens"].to_numpy() == 1)
    text = explain.describe_profile(prof, "Men's buyers")
    assert text.startswith("Men's buyers:") and "Bought men's items" in text
    assert isinstance(prof, pd.DataFrame)


def test_config_constants():
    assert set(config.CAMPAIGNS.values()) | {config.CONTROL} == set(config.ARMS)
