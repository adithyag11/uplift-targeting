"""End-to-end run of the pipeline and the Criteo check on small synthetic data."""

import json

import numpy as np
import pandas as pd
import pytest

from uplift_targeting import config, criteo, models, pipeline, plots, tuning

from .conftest import make_raw


@pytest.fixture(scope="module")
def sandbox(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    root = tmp_path_factory.mktemp("run")
    for name, sub in [
        ("ARTIFACTS", ""),
        ("MODELS_DIR", "models"),
        ("FIGURES_DIR", "figures"),
        ("TABLES_DIR", "tables"),
        ("CRITEO_DIR", "criteo"),
    ]:
        mp.setattr(config, name, root / "artifacts" / sub if sub else root / "artifacts")
    # keep the run quick: first grid candidate only, 2 folds, no PNG export
    small_grid = lambda name, outcome: models.param_grid(name, outcome)[:1]  # noqa: E731
    mp.setattr(tuning, "param_grid", small_grid)
    real_tune = tuning.tune
    mp.setattr(pipeline, "tune", lambda *a, **k: real_tune(*a, **{**k, "folds": 2}))
    mp.setattr(plots, "save", lambda fig, path, **k: None)
    mp.setattr(
        models,
        "param_grid",
        lambda name, outcome, _pg=models.param_grid: [
            (
                {**p, "n_estimators": 10, "min_samples_leaf": 100}
                if name == "uplift_rf"
                else ({**p, "min_child_samples": 50} if p.get("base") == "lgbm" else p)
            )
            for p in _pg(name, outcome)
        ],
    )

    csv = root / "hillstrom.csv"
    make_raw(n=5000, seed=3).to_csv(csv, index=False)
    summary = pipeline.run(n_boot=10, csv_path=csv)

    # synthetic Criteo-like file
    rng = np.random.default_rng(0)
    n = 6000
    cr = pd.DataFrame(rng.normal(size=(n, 12)), columns=[f"f{i}" for i in range(12)])
    cr["treatment"] = (rng.random(n) < 0.85).astype(int)
    p = 0.05 + 0.05 * cr["treatment"] * (cr["f0"] > 0)
    cr["visit"] = (rng.random(n) < p).astype(int)
    cr["conversion"] = cr["visit"] * (rng.random(n) < 0.3)
    cr["exposure"] = cr["treatment"]
    cpath = root / "criteo10.csv.gz"
    cr.to_csv(cpath, index=False)
    mp.setattr(config, "CRITEO_CSV", cpath)
    mp.setattr(criteo.config, "CRITEO_CSV", cpath)
    crit = criteo.run(n_boot=5)
    yield {"root": root, "summary": summary, "criteo": crit}
    mp.undo()


def test_pipeline_outputs(sandbox):
    s = sandbox["summary"]
    art = config.ARTIFACTS
    for f in ("summary.json", "target_list.csv", "policy_test.parquet", "test_predictions.parquet"):
        assert (art / f).exists(), f
    for t in ("balance", "ate", "cv_results", "test_metrics", "sensitivity", "split"):
        assert (config.TABLES_DIR / f"{t}.csv").exists(), t
    saved = json.loads((art / "summary.json").read_text())
    allowed = models.UPLIFT_MODELS + ["ensemble"]
    assert set(saved["best_model_conversion"]) == {"mens", "womens"}
    assert set(saved["best_model_conversion"].values()) <= set(allowed)
    assert saved["selection"] == "v2"
    cv = pd.read_csv(config.TABLES_DIR / "cv_results.csv")
    assert "ensemble" in set(cv.model)
    assert 0 <= s["recommended_share_uplift"] <= 1
    assert s["n_train"] + s["n_test"] == s["n_rows"] == 5000


def test_no_leakage_split(sandbox):
    split = pd.read_csv(config.TABLES_DIR / "split.csv")
    preds = pd.read_parquet(config.ARTIFACTS / "test_predictions.parquet")
    test_ids = set(split.loc[split.split == "test", "customer_id"])
    assert set(preds["customer_id"]) == test_ids
    assert split.customer_id.is_unique


def test_target_list(sandbox):
    tl = pd.read_csv(config.ARTIFACTS / "target_list.csv")
    assert len(tl) == 5000
    assert {"customer_id", "recommended_campaign", "predicted_uplift", "decile"} <= set(tl.columns)
    assert set(tl.decile) == set(range(1, 11))
    # synthetic data: the Men's email only works on men's buyers
    raw = make_raw(n=5000, seed=3)
    raw["customer_id"] = [f"C{i:05d}" for i in range(1, len(raw) + 1)]
    tl = tl.merge(raw[["customer_id", "mens"]], on="customer_id")
    share_mens = tl.groupby("mens")["best_campaign"].apply(lambda s: (s == "Men's email").mean())
    assert share_mens[1] > share_mens[0]


def test_target_list_reprices_exactly(sandbox):
    """Re-pricing the saved list (as the app does) reproduces the saved recommendation."""
    from uplift_targeting import policy

    tl = pd.read_csv(config.ARTIFACTS / "target_list.csv")
    s = sandbox["summary"]
    rec = policy.recommend(
        tl.uplift_mens.to_numpy(),
        tl.uplift_womens.to_numpy(),
        s["aov_train"],
        s["margin"],
        s["cost_per_email"],
        discount=s["discount"],
        p_buy_mens=tl.p_buy_mens.to_numpy(),
        p_buy_womens=tl.p_buy_womens.to_numpy(),
    )
    again = rec["recommendation"].map(config.CAMPAIGN_LABELS).to_numpy()
    assert (again == tl.recommended_campaign.to_numpy()).all()


def test_criteo(sandbox):
    res = sandbox["criteo"]
    assert set(res.outcome) == {"visit", "conversion"}
    assert {"random", "response"} <= set(res.model)
    assert (res.train_seconds >= 0).all() and res.auuc.notna().all()


def test_plots_build():
    x = np.arange(0, 101, dtype=float)
    fig = plots.qini_figure({"t_learner": (x, x / 2), "random": (x, x / 4)}, "t")
    assert len(fig.data) == 3
    tbl = pd.DataFrame(
        {
            "model": ["t_learner", "response"],
            "estimate": [0.1, 0.05],
            "ci_low": [0, 0],
            "ci_high": [0.2, 0.1],
        }
    )
    assert plots.metric_bar_figure(tbl).data
    dec = pd.DataFrame({"decile": range(1, 11), "observed_uplift": np.linspace(0.02, -0.01, 10)})
    assert plots.decile_figure(dec).data
    priced = pd.DataFrame(
        {
            "strategy": ["Email by uplift"] * 3,
            "share": [0, 0.5, 1],
            "incr_profit": [0, 5, 3],
        }
    )
    assert plots.profit_figure(priced, marker_share=0.5).data
    ate = pd.DataFrame(
        {
            "comparison": ["a"],
            "outcome": ["visit"],
            "ate": [0.01],
            "ci_low": [0.0],
            "ci_high": [0.02],
        }
    )
    assert plots.ate_figure(ate, "visit").data
    imp = pd.DataFrame({"label": ["a", "b"], "mean_abs_shap": [0.002, 0.001]})
    assert plots.importance_figure(imp).data
