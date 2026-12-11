"""End-to-end pipeline: raw data -> checks -> tuned models -> test evaluation -> policy, profit
simulation, explanations -> artifacts used by the notebooks, the app and the report.

Run with ``python run_pipeline.py`` (or ``make all``). Every number is reproducible from the
fixed seed in :mod:`config`.

Leakage guard: :func:`features.split` is called once, in :func:`run`. Tuning, model selection,
the choice of contact share and the economics (average order value) use the training rows only.
The test rows are used once per selection version, to report results (v1 and v2 were each
evaluated once; see docs/v2_plan.md).
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from . import config, experiment, explain, features, plots, policy, simulator
from . import evaluation as ev
from .data import load_hillstrom
from .models import BINARY_MODELS, MODEL_LABELS, REGRESSION_MODELS, UPLIFT_MODELS, UpliftModel
from .tuning import ensemble_cv, tune

warnings.filterwarnings("ignore")

OUTCOME_MODELS = {
    "conversion": BINARY_MODELS,
    "visit": BINARY_MODELS,
    "spend": REGRESSION_MODELS,
}


def _log(msg: str, start: float) -> None:
    print(f"[{time.time() - start:6.1f}s] {msg}", flush=True)


def _dirs() -> None:
    for d in (config.ARTIFACTS, config.MODELS_DIR, config.FIGURES_DIR, config.TABLES_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


# --------------------------------------------------------------------------------------------
# Modelling
# --------------------------------------------------------------------------------------------
def fit_all_models(
    train: pd.DataFrame,
    test: pd.DataFrame,
    outcomes: list[str],
    start: float,
    selection: str = "v2",
) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Tune (CV on train), refit on train and predict the whole test set, for every
    outcome x campaign x model. Returns (cv summary, fitted models, test predictions).

    ``selection="v2"`` uses repeated CV for conversion and adds the averaging ensemble as a
    candidate (see docs/v2_plan.md); ``"v1"`` is the original single 5-fold CV.
    """
    X_test_all = features.encode(test)
    cv_rows, fitted, preds = [], {}, {}
    for outcome in outcomes:
        binary = outcome != "spend"
        repeats = (
            config.CV_REPEATS_CONVERSION if selection == "v2" and outcome == "conversion" else 1
        )
        for campaign in config.CAMPAIGNS:
            cd = features.campaign_data(train, campaign)
            y = cd.y[outcome]
            members = []
            for name in OUTCOME_MODELS[outcome]:
                res = tune(name, cd.X, cd.t, y, outcome, repeats=repeats)
                model = UpliftModel(name, binary, res["params"]).fit(cd.X, cd.t, y)
                fitted[(outcome, campaign, name)] = model
                preds[f"{outcome}|{campaign}|{name}"] = model.predict(X_test_all)
                if name in UPLIFT_MODELS:
                    members.append((name, res["params"], res["oof"]))
                    folds = res["folds"]
                cv_rows.append(
                    {
                        "outcome": outcome,
                        "campaign": campaign,
                        "model": name,
                        "params": json.dumps(res["params"]),
                        "cv_qini": res["cv_qini"],
                        "cv_qini_sd": res["cv_qini_sd"],
                        "cv_repeats": repeats,
                        "tuning_seconds": res["table"]["seconds"].sum(),
                    }
                )
                _log(f"{outcome:10s} {campaign:6s} {name:20s} cv_qini={res['cv_qini']:.4f}", start)
            if selection == "v2":
                t0 = time.time()
                mean, sd = ensemble_cv(
                    [m[2] for m in members], cd.t, y, folds=folds, repeats=repeats
                )
                params = {"members": [[m[0], m[1]] for m in members]}
                model = UpliftModel("ensemble", binary, params).fit(cd.X, cd.t, y)
                fitted[(outcome, campaign, "ensemble")] = model
                preds[f"{outcome}|{campaign}|ensemble"] = model.predict(X_test_all)
                cv_rows.append(
                    {
                        "outcome": outcome,
                        "campaign": campaign,
                        "model": "ensemble",
                        "params": json.dumps(params),
                        "cv_qini": mean,
                        "cv_qini_sd": sd,
                        "cv_repeats": repeats,
                        "tuning_seconds": time.time() - t0,
                    }
                )
                _log(f"{outcome:10s} {campaign:6s} {'ensemble':20s} cv_qini={mean:.4f}", start)
    return pd.DataFrame(cv_rows), fitted, pd.DataFrame(preds)


def models_for(cv: pd.DataFrame, outcome: str, campaign: str | None = None) -> list[str]:
    """Models that were fitted for an outcome (in the order they were fitted)."""
    s = cv[cv.outcome == outcome]
    if campaign is not None:
        s = s[s.campaign == campaign]
    return list(dict.fromkeys(s["model"]))


def select_best(cv: pd.DataFrame, outcome: str, selection: str = "v2") -> dict[str, str]:
    """Chosen uplift model per campaign for ``outcome``, using training-set CV only.

    v1: one family for both campaigns, highest CV Qini averaged over the campaigns.
    v2: each campaign picks its own model (the ensemble included).
    """
    s = cv[(cv.outcome == outcome) & cv.model.isin(UPLIFT_MODELS + ["ensemble"])]
    if selection == "v1":
        s = s[s.model != "ensemble"]
        fam = s.groupby("model")["cv_qini"].mean().idxmax()
        return {c: fam for c in config.CAMPAIGNS}
    return {c: s[s.campaign == c].set_index("model")["cv_qini"].idxmax() for c in config.CAMPAIGNS}


def _params(cv: pd.DataFrame, outcome: str, campaign: str, name: str) -> dict:
    row = cv[(cv.outcome == outcome) & (cv.campaign == campaign) & (cv.model == name)]
    return json.loads(row["params"].iloc[0])


def evaluate_test(
    test: pd.DataFrame, preds: pd.DataFrame, outcomes: list[str], n_boot: int
) -> tuple[pd.DataFrame, dict]:
    """Point metrics + bootstrap CIs on the test set (paired resamples across models)."""
    rows, boot_samples = [], {}
    for outcome in outcomes:
        for i, campaign in enumerate(config.CAMPAIGNS):
            mask = test[config.TREATMENT_COL].isin([config.CAMPAIGNS[campaign], config.CONTROL])
            sub = test[mask]
            t = (sub[config.TREATMENT_COL] == config.CAMPAIGNS[campaign]).astype(int).to_numpy()
            y = sub[outcome].to_numpy()
            W = ev.bootstrap_weights(t, n_boot, seed=config.SEED + i)
            for name in [
                m
                for m in OUTCOME_MODELS[outcome] + ["ensemble"]
                if f"{outcome}|{campaign}|{m}" in preds
            ]:
                score = preds[f"{outcome}|{campaign}|{name}"].to_numpy()[mask.to_numpy()]
                b = ev.bootstrap(score, y, t, weights=W)
                boot_samples[(outcome, campaign, name)] = b.samples
                summ = b.summary()
                for metric, r in summ.iterrows():
                    rows.append(
                        {
                            "outcome": outcome,
                            "campaign": campaign,
                            "model": name,
                            "metric": metric,
                            **r.to_dict(),
                        }
                    )
    return pd.DataFrame(rows), boot_samples


def paired_differences(boot: dict, outcome: str, best_by_campaign: dict) -> pd.DataFrame:
    """Bootstrap the Qini-coefficient difference between the chosen model and each baseline."""
    rows = []
    for campaign in config.CAMPAIGNS:
        best = best_by_campaign[campaign]
        for other in ("response", "random"):
            d = (
                boot[(outcome, campaign, best)]["qini_coef"]
                - boot[(outcome, campaign, other)]["qini_coef"]
            )
            rows.append(
                {
                    "outcome": outcome,
                    "campaign": campaign,
                    "best": best,
                    "vs": other,
                    "diff_mean": d.mean(),
                    "ci_low": d.quantile(0.025),
                    "ci_high": d.quantile(0.975),
                    "p_best_better": (d > 0).mean(),
                }
            )
    return pd.DataFrame(rows)


def oof_policy_predictions(
    train: pd.DataFrame,
    cv: pd.DataFrame,
    best: dict,
    best_spend: dict,
    folds: int = config.CV_FOLDS,
) -> pd.DataFrame:
    """Out-of-fold predictions for every training customer (both campaigns), used to choose the
    contact share without touching the test set."""
    X = features.encode(train)
    out = pd.DataFrame(index=train.index)
    strata = train[config.TREATMENT_COL].astype(str) + "|" + train["conversion"].astype(str)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=config.SEED)
    specs = [
        ("uplift", "conversion", best),
        ("response", "conversion", {c: "response" for c in config.CAMPAIGNS}),
        ("spend_uplift", "spend", best_spend),
    ]
    for tr_idx, va_idx in skf.split(X, strata):
        fold_train = train.iloc[tr_idx]
        for prefix, outcome, chosen in specs:
            for campaign in config.CAMPAIGNS:
                name = chosen[campaign]
                params = _params(cv, outcome, campaign, name)
                cd = features.campaign_data(fold_train, campaign)
                m = UpliftModel(name, outcome != "spend", params).fit(cd.X, cd.t, cd.y[outcome])
                out.loc[train.index[va_idx], f"{prefix}_{campaign}"] = m.predict(X.iloc[va_idx])
    for col in ("segment", "conversion", "spend"):
        out[col] = train[col].to_numpy()
    return out


def policy_frame(
    test: pd.DataFrame, preds: pd.DataFrame, best: dict, best_spend: dict
) -> pd.DataFrame:
    """Test-set frame with the scores the simulator needs."""
    f = pd.DataFrame(
        {
            "customer_id": test["customer_id"].to_numpy(),
            "segment": test["segment"].to_numpy(),
            "conversion": test["conversion"].to_numpy(),
            "visit": test["visit"].to_numpy(),
            "spend": test["spend"].to_numpy(),
        }
    )
    for c in config.CAMPAIGNS:
        f[f"uplift_{c}"] = preds[f"conversion|{c}|{best[c]}"].to_numpy()
        f[f"response_{c}"] = preds[f"conversion|{c}|response"].to_numpy()
        f[f"spend_uplift_{c}"] = preds[f"spend|{c}|{best_spend[c]}"].to_numpy()
    return f


def curves_for(
    frame: pd.DataFrame, best_avg: str, aov: float, margin: float, discount: float
) -> pd.DataFrame:
    """Strategy curves for one set of economics (the uplift ranking depends on discount/margin)."""
    return simulator.all_curves(frame, best_avg, discount_ratio=discount / margin, aov=aov)


def choose_share(
    train_curves: pd.DataFrame, margin: float, cost: float, strategy: str, discount: float = 0.0
) -> float:
    priced = simulator.price(train_curves, margin, cost, discount=discount)
    return float(simulator.best_share(priced, strategy)["share"])


def profit_at(
    curves: pd.DataFrame,
    strategy: str,
    share: float,
    margin: float,
    cost: float,
    population: int,
    discount: float = 0.0,
) -> pd.Series:
    priced = simulator.price(curves, margin, cost, population, discount=discount)
    s = priced[priced.strategy == strategy]
    return s.iloc[(s["share"] - share).abs().argmin()]


def bootstrap_profit(
    pf: pd.DataFrame,
    best_avg: str,
    shares: dict[str, float],
    margin: float,
    cost: float,
    population: int,
    n_boot: int,
    discount: float = 0.0,
    aov: float = 1.0,
) -> pd.DataFrame:
    """Bootstrap CIs of incremental profit at the chosen shares, and of uplift minus 'everyone'."""
    strategies = {
        s.name: s
        for s in simulator.build_strategies(pf, best_avg, discount_ratio=discount / margin, aov=aov)
    }
    codes = simulator._arm_codes(pf["segment"])
    rng = np.random.default_rng(config.SEED)
    W = np.zeros((n_boot, len(pf)))
    for arm in (0, 1, 2):
        idx = np.where(codes == arm)[0]
        draws = rng.integers(0, len(idx), size=(n_boot, len(idx)))
        for b in range(n_boot):
            W[b, idx] = np.bincount(draws[b], minlength=len(idx))
    rows = []
    for b in range(n_boot):
        rec = {}
        for name, share in shares.items():
            c = simulator.incremental_curve(
                strategies[name],
                pf["segment"],
                pf["conversion"],
                pf["spend"],
                shares=np.array([share]),
                w=W[b],
            )
            priced = simulator.price(c, margin, cost, population, discount=discount)
            rec[name] = float(priced["incr_profit"].iloc[0])
        rows.append(rec)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------
def run(
    outcomes: list[str] | None = None,
    n_boot: int = config.N_BOOTSTRAP,
    csv_path: Path | None = None,
    selection: str = "v2",
    artifacts: Path | None = None,
) -> dict:
    if selection not in ("v1", "v2"):
        raise ValueError("selection must be 'v1' or 'v2'")
    if artifacts is not None:
        config.set_artifacts_root(Path(artifacts))
    start = time.time()
    _dirs()
    outcomes = outcomes or ["conversion", "visit", "spend"]
    margin, cost = config.DEFAULT_MARGIN, config.DEFAULT_COST_PER_EMAIL
    discount = config.DEFAULT_DISCOUNT

    # 1. Data ----------------------------------------------------------------------------------
    df = load_hillstrom(csv_path)
    train, test = features.split(df)
    pd.DataFrame(
        {
            "customer_id": pd.concat([train.customer_id, test.customer_id]),
            "split": ["train"] * len(train) + ["test"] * len(test),
        }
    ).to_csv(config.TABLES_DIR / "split.csv", index=False)
    _log(f"loaded {len(df):,} rows; train {len(train):,}, test {len(test):,}", start)

    # 2. Experiment checks ---------------------------------------------------------------------
    balance = experiment.balance_table(df)
    sizes = experiment.arm_sizes(df)
    ate = experiment.ate_table(df)
    balance.to_csv(config.TABLES_DIR / "balance.csv", index=False)
    sizes.to_csv(config.TABLES_DIR / "arm_sizes.csv", index=False)
    ate.to_csv(config.TABLES_DIR / "ate.csv", index=False)
    seg = pd.concat(
        [
            experiment.segment_ate(df, by).rename(columns={by: "level"}).assign(by=by)
            for by in ("mens", "womens", "newbie", "channel", "zip_code", "history_segment")
        ]
    )
    seg.to_csv(config.TABLES_DIR / "segment_ate.csv", index=False)
    for o in config.OUTCOMES:
        plots.save(
            plots.ate_figure(ate, o, f"Average effect on {o} (95% CI)"),
            config.FIGURES_DIR / f"ate_{o}.png",
        )
    _log("experiment checks done", start)

    # 3. Models --------------------------------------------------------------------------------
    cv, fitted, preds = fit_all_models(train, test, outcomes, start, selection)
    cv.to_csv(config.TABLES_DIR / "cv_results.csv", index=False)
    preds.insert(0, "customer_id", test["customer_id"].to_numpy())
    preds.to_parquet(config.ARTIFACTS / "test_predictions.parquet", index=False)
    preds = preds.drop(columns="customer_id")
    chosen = {o: select_best(cv, o, selection) for o in outcomes}
    best = chosen["conversion"]
    best_spend = chosen.get("spend", best)
    _log(f"[{selection}] chosen by CV: conversion {best}; spend {best_spend}", start)

    # 4. Test evaluation -----------------------------------------------------------------------
    metrics, boot = evaluate_test(test, preds, outcomes, n_boot)
    metrics.to_csv(config.TABLES_DIR / "test_metrics.csv", index=False)
    diffs = pd.concat([paired_differences(boot, o, chosen[o]) for o in outcomes])
    diffs.to_csv(config.TABLES_DIR / "paired_differences.csv", index=False)
    curves_out = {}
    for outcome in outcomes:
        for campaign in config.CAMPAIGNS:
            mask = test[config.TREATMENT_COL].isin([config.CAMPAIGNS[campaign], config.CONTROL])
            sub = test[mask]
            t = (sub[config.TREATMENT_COL] == config.CAMPAIGNS[campaign]).astype(int).to_numpy()
            y = sub[outcome].to_numpy()
            curves = {}
            for name in models_for(cv, outcome, campaign):
                x, v = ev.qini_curve(
                    preds[f"{outcome}|{campaign}|{name}"].to_numpy()[mask.to_numpy()], y, t
                )
                curves[name] = (x, v)
            curves_out[f"{outcome}|{campaign}"] = {
                k: (x.tolist(), v.tolist()) for k, (x, v) in curves.items()
            }
            label = config.CAMPAIGN_LABELS[campaign]
            plots.save(
                plots.qini_figure(
                    curves,
                    f"Qini curves: {label}, {outcome} (test set)",
                    "Incremental " + ("spend ($)" if outcome == "spend" else outcome + "s"),
                ),
                config.FIGURES_DIR / f"qini_{outcome}_{campaign}.png",
            )
            m = metrics[
                (metrics.outcome == outcome)
                & (metrics.campaign == campaign)
                & (metrics.metric == "qini_coef")
            ]
            plots.save(
                plots.metric_bar_figure(
                    m, "Qini coefficient", f"Qini coefficient: {label}, {outcome}"
                ),
                config.FIGURES_DIR / f"qini_coef_{outcome}_{campaign}.png",
            )
            sel = chosen[outcome][campaign]
            dec = ev.decile_table(
                preds[f"{outcome}|{campaign}|{sel}"].to_numpy()[mask.to_numpy()], y, t
            )
            dec.assign(outcome=outcome, campaign=campaign, model=sel).to_csv(
                config.TABLES_DIR / f"deciles_{outcome}_{campaign}.csv", index=False
            )
            plots.save(
                plots.decile_figure(
                    dec,
                    f"Observed uplift by decile: {label}, {outcome} " f"({MODEL_LABELS[sel]})",
                    pct=outcome != "spend",
                ),
                config.FIGURES_DIR / f"deciles_{outcome}_{campaign}.png",
            )
    joblib.dump(curves_out, config.ARTIFACTS / "qini_curves.joblib")
    _log("test evaluation done", start)

    # 5. Policy and profit ---------------------------------------------------------------------
    aov = policy.average_order_value(train)
    train_ate = experiment.ate_table(train)
    conv_ate = train_ate[
        (train_ate.outcome == "conversion") & train_ate.comparison.str.contains("No email")
    ]
    best_avg = "mens" if conv_ate.iloc[0]["ate"] >= conv_ate.iloc[1]["ate"] else "womens"

    oof = oof_policy_predictions(train, cv, best, best_spend)
    oof.to_parquet(config.ARTIFACTS / "train_oof_predictions.parquet")
    train_curves = curves_for(oof, best_avg, aov, margin, discount)
    share_uplift = choose_share(train_curves, margin, cost, "Email by uplift", discount)
    share_response = choose_share(train_curves, margin, cost, "Email likely buyers", discount)
    share_spend = choose_share(train_curves, margin, cost, "Email by spend uplift", discount)

    pf = policy_frame(test, preds, best, best_spend)
    pf.to_parquet(config.ARTIFACTS / "policy_test.parquet", index=False)
    test_curves = curves_for(pf, best_avg, aov, margin, discount)
    test_curves.to_csv(config.TABLES_DIR / "test_strategy_curves.csv", index=False)
    population = len(df)
    priced = simulator.price(test_curves, margin, cost, population, discount=discount)
    plots.save(
        plots.profit_figure(
            priced,
            "incr_profit",
            f"Incremental profit per {population:,} customers (test set, "
            f"margin {margin:.0%}, discount {discount:.0%}, "
            f"Rs {cost * config.DEFAULT_USD_TO_INR:.2f}/email)",
            share_uplift,
        ),
        config.FIGURES_DIR / "profit_curves.png",
    )
    plots.save(
        plots.profit_figure(
            priced,
            "incr_conversions",
            f"Incremental conversions per {population:,} customers (test set)",
        ),
        config.FIGURES_DIR / "conversion_curves.png",
    )

    headline = {}
    for name, share in [
        ("Email by uplift", share_uplift),
        ("Email likely buyers", share_response),
        ("Email by spend uplift", share_spend),
        ("Email everyone (random order)", 1.0),
    ]:
        r = profit_at(test_curves, name, share, margin, cost, population, discount)
        headline[name] = {
            "share": share,
            "contacts": r["contacts"],
            "incr_conversions": r["incr_conversions"],
            "incr_revenue": r["incr_revenue"],
            "send_cost": r["send_cost"],
            "discount_cost": r["discount_cost"],
            "email_cost": r["email_cost"],
            "incr_profit": r["incr_profit"],
        }
    bp = bootstrap_profit(
        pf,
        best_avg,
        {
            "Email by uplift": share_uplift,
            "Email likely buyers": share_response,
            "Email everyone": 1.0,
        },
        margin,
        cost,
        population,
        n_boot,
        discount,
        aov,
    )
    bp["uplift_minus_everyone"] = bp["Email by uplift"] - bp["Email everyone"]
    bp["uplift_minus_response"] = bp["Email by uplift"] - bp["Email likely buyers"]
    profit_ci = {
        c: {
            "ci_low": bp[c].quantile(0.025),
            "ci_high": bp[c].quantile(0.975),
            "p_positive": (bp[c] > 0).mean(),
        }
        for c in bp.columns
    }
    _log(
        f"policy: AOV ${aov:.2f}; share uplift {share_uplift:.0%}, response {share_response:.0%}",
        start,
    )

    # Sensitivity: for each discount x margin, re-choose the share on train; report test profit.
    sens = []
    for d in (0.0, 0.10, 0.15, 0.20, 0.30):
        for mg in (0.20, 0.30, 0.50):
            trc = curves_for(oof, best_avg, aov, mg, d)
            tec = curves_for(pf, best_avg, aov, mg, d)
            su = choose_share(trc, mg, cost, "Email by uplift", d)
            sr = choose_share(trc, mg, cost, "Email likely buyers", d)
            sens.append(
                {
                    "discount": d,
                    "margin": mg,
                    "cost_per_email": cost,
                    "uplift_share": su,
                    "uplift_profit": profit_at(tec, "Email by uplift", su, mg, cost, population, d)[
                        "incr_profit"
                    ],
                    "response_share": sr,
                    "response_profit": profit_at(
                        tec, "Email likely buyers", sr, mg, cost, population, d
                    )["incr_profit"],
                    "everyone_profit": profit_at(
                        tec, "Email everyone (random order)", 1.0, mg, cost, population, d
                    )["incr_profit"],
                }
            )
    sens = pd.DataFrame(sens)
    sens.to_csv(config.TABLES_DIR / "sensitivity.csv", index=False)

    # 6. Explainability ------------------------------------------------------------------------
    X_test = features.encode(test)
    explain_out = {}
    for campaign in config.CAMPAIGNS:
        u = pf[f"uplift_{campaign}"].to_numpy()
        sur, r2 = explain.fit_surrogate(X_test, u)
        sv = explain.shap_values(sur, X_test)
        imp = explain.shap_importance(sv).merge(explain.shap_direction(sv, X_test), on="feature")
        imp.to_csv(config.TABLES_DIR / f"shap_importance_{campaign}.csv", index=False)
        plots.save(
            plots.importance_figure(
                imp, 10, f"What drives predicted uplift: " f"{config.CAMPAIGN_LABELS[campaign]}"
            ),
            config.FIGURES_DIR / f"shap_{campaign}.png",
        )
        sv.sample(min(3000, len(sv)), random_state=config.SEED).to_parquet(
            config.ARTIFACTS / f"shap_values_{campaign}.parquet"
        )
        explain_out[campaign] = {"surrogate_r2": r2}
    best_uplift = np.maximum(pf["uplift_mens"], pf["uplift_womens"]).to_numpy()
    top = policy.deciles(best_uplift) == 1
    dogs = best_uplift < 0
    profiles = {
        "persuadables": explain.segment_profile(test, top),
        "sleeping_dogs": explain.segment_profile(test, dogs) if dogs.sum() >= 20 else None,
        "bottom_decile": explain.segment_profile(test, policy.deciles(best_uplift) == 10),
    }
    for k, v in profiles.items():
        if v is not None:
            v.to_csv(config.TABLES_DIR / f"profile_{k}.csv", index=False)
    explain_out["profiles"] = {
        "persuadables": explain.describe_profile(
            profiles["persuadables"], "Top 10% predicted uplift (persuadables)"
        ),
        "bottom_decile": explain.describe_profile(
            profiles["bottom_decile"], "Bottom 10% predicted uplift"
        ),
        "sleeping_dogs": (
            explain.describe_profile(
                profiles["sleeping_dogs"], "Negative predicted uplift (sleeping dogs)"
            )
            if profiles["sleeping_dogs"] is not None
            else None
        ),
        "n_sleeping_dogs_test": int(dogs.sum()),
        "share_sleeping_dogs_test": float(dogs.mean()),
    }
    # Observed outcome of the sleeping dogs and bottom decile (does the email hurt them?)
    for key, mask in (
        ("sleeping_dogs", dogs),
        ("bottom_decile", policy.deciles(best_uplift) == 10),
    ):
        g = test[mask]
        if len(g) >= 20:
            r = experiment.diff_in_means(
                g.loc[g.segment != config.CONTROL, "conversion"],
                g.loc[g.segment == config.CONTROL, "conversion"],
            )
            explain_out[f"{key}_observed_effect"] = r
    _log("explainability done", start)

    # 7. Final models on all data + target list ------------------------------------------------
    X_all = features.encode(df)
    final = {}
    for campaign in config.CAMPAIGNS:
        cd = features.campaign_data(df, campaign)
        for prefix, outcome, name in (
            ("uplift", "conversion", best[campaign]),
            ("response", "conversion", "response"),
            ("spend_uplift", "spend", best_spend[campaign]),
        ):
            params = _params(cv, outcome, campaign, name)
            final[f"{prefix}_{campaign}"] = UpliftModel(name, outcome != "spend", params).fit(
                cd.X, cd.t, cd.y[outcome]
            )
    joblib.dump(
        {
            "models": final,
            "best": best,
            "best_spend": best_spend,
            "selection": selection,
            "aov": aov,
            "feature_names": features.feature_names(),
            "best_avg_campaign": best_avg,
        },
        config.MODELS_DIR / "final_models.joblib",
    )
    p_buy = {c: final[f"response_{c}"].predict(X_all) for c in config.CAMPAIGNS}
    rec = policy.recommend(
        final["uplift_mens"].predict(X_all),
        final["uplift_womens"].predict(X_all),
        aov,
        margin,
        cost,
        discount=discount,
        p_buy_mens=p_buy["mens"],
        p_buy_womens=p_buy["womens"],
    )
    target = pd.DataFrame(
        {
            "customer_id": df["customer_id"],
            "recommended_campaign": rec["recommendation"].map(config.CAMPAIGN_LABELS),
            "best_campaign": rec["best_campaign"].map(config.CAMPAIGN_LABELS),
            "predicted_uplift": rec["best_uplift"].round(5),
            # model outputs at full precision: the app (and anyone re-pricing the list)
            # recomputes the recommendation from them, and rounding flips borderline customers
            "uplift_mens": rec["uplift_mens"],
            "uplift_womens": rec["uplift_womens"],
            "p_buy_mens": p_buy["mens"],
            "p_buy_womens": p_buy["womens"],
            "expected_profit_usd": rec["expected_profit"].round(4),
            "decile": policy.deciles(rec["expected_profit"].to_numpy()),
            "rank": rec["rank"],
        }
    ).sort_values("rank")
    target.to_csv(config.ARTIFACTS / "target_list.csv", index=False)
    _log(
        f"target list: {(rec.contact).sum():,} of {len(rec):,} customers recommended for an email",
        start,
    )

    # 8. Summary -------------------------------------------------------------------------------
    summary = {
        "n_rows": len(df),
        "n_train": len(train),
        "n_test": len(test),
        "aov_train": aov,
        "margin": margin,
        "cost_per_email": cost,
        "discount": discount,
        "population": population,
        "best_model_conversion": best,
        "best_model_spend": best_spend,
        "best_model_visit": chosen.get("visit"),
        "selection": selection,
        "best_average_campaign": best_avg,
        "recommended_share_uplift": share_uplift,
        "recommended_share_response": share_response,
        "recommended_share_spend": share_spend,
        "headline": headline,
        "profit_ci": profit_ci,
        "explain": explain_out,
        "target_list": {
            "contacted": int(rec.contact.sum()),
            "mens": int((rec.recommendation == "mens").sum()),
            "womens": int((rec.recommendation == "womens").sum()),
            "none": int((rec.recommendation == "none").sum()),
        },
        "balance_max_abs_smd": float(balance[["smd_mens", "smd_womens"]].abs().max().max()),
        "runtime_seconds": time.time() - start,
    }
    (config.ARTIFACTS / "summary.json").write_text(json.dumps(_jsonable(summary), indent=2))
    _log("pipeline finished", start)
    return summary
