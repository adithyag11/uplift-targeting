"""Scalability check on the Criteo uplift dataset, 10% sample (FR-14).

The two uplift model families that did best in cross-validation on Hillstrom are refitted, with
their Hillstrom settings, on a 70% split of the 1.4M-row sample and scored on the other 30%.
The response model and random targeting are included for context. Reported: AUUC, Qini
coefficient (with bootstrap intervals), uplift@k, and training time.

Diemert et al., "A Large Scale Benchmark for Uplift Modeling", AdKDD 2018.
"""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config, plots
from . import evaluation as ev
from .models import MODEL_LABELS, UPLIFT_MODELS, UpliftModel

FEATURES = [f"f{i}" for i in range(12)]


def load_criteo(path: Path | None = None) -> pd.DataFrame:
    path = Path(path) if path is not None else config.CRITEO_CSV
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading Criteo 10% sample to {path} ...")
        urllib.request.urlretrieve(config.CRITEO_URL, path)
    df = pd.read_csv(path, dtype="float32")
    missing = set(FEATURES + ["treatment", "visit", "conversion"]) - set(df.columns)
    if missing:
        raise ValueError(f"Criteo file is missing columns: {sorted(missing)}")
    for c in ("treatment", "visit", "conversion"):
        df[c] = df[c].astype("int8")
    return df


def best_two_models() -> list[tuple[str, dict]]:
    """Top two uplift families by mean Hillstrom CV Qini on conversion, with their parameters."""
    cv = pd.read_csv(config.TABLES_DIR / "cv_results.csv")
    c = cv[(cv.outcome == "conversion") & cv.model.isin(UPLIFT_MODELS)]
    top = c.groupby("model")["cv_qini"].mean().sort_values(ascending=False).index[:2]
    out = []
    for m in top:
        # use the Men's-campaign settings (both campaigns use the same grid)
        params = json.loads(c[(c.model == m) & (c.campaign == "mens")]["params"].iloc[0])
        out.append((m, params))
    return out


def run(
    outcomes=("visit", "conversion"), n_boot: int = 100, sample_frac: float = 1.0
) -> pd.DataFrame:
    config.CRITEO_DIR.mkdir(parents=True, exist_ok=True)
    start = time.time()
    df = load_criteo()
    if sample_frac < 1:
        df = df.sample(frac=sample_frac, random_state=config.SEED)
    print(
        f"[criteo] loaded {len(df):,} rows in {time.time() - start:.1f}s; "
        f"treated {df.treatment.mean():.1%}, visit {df.visit.mean():.2%}, conversion {df.conversion.mean():.3%}"
    )
    strata = df["treatment"].astype(str) + df["conversion"].astype(str)
    train, test = train_test_split(
        df, test_size=config.TEST_SIZE, random_state=config.SEED, stratify=strata
    )
    Xtr, Xte = train[FEATURES], test[FEATURES]
    ttr, tte = train["treatment"].to_numpy(), test["treatment"].to_numpy()

    chosen = best_two_models()
    rows, curves = [], {}
    for outcome in outcomes:
        ytr, yte = train[outcome].to_numpy(), test[outcome].to_numpy()
        W = ev.bootstrap_weights(tte, n_boot, config.SEED)
        curves[outcome] = {}
        for name, params in [
            ("random", {}),
            ("response", {"base": "lgbm", **_default_lgbm()}),
        ] + chosen:
            t0 = time.time()
            m = UpliftModel(name, True, params).fit(Xtr, ttr, ytr)
            fit_s = time.time() - t0
            score = m.predict(Xte)
            b = ev.bootstrap(score, yte, tte, weights=W).summary()
            x, v = ev.qini_curve(score, yte, tte)
            idx = np.unique(np.linspace(0, len(x) - 1, 500).astype(int))
            curves[outcome][name] = (x[idx], v[idx])
            rows.append(
                {
                    "outcome": outcome,
                    "model": name,
                    "label": MODEL_LABELS[name],
                    "params": json.dumps(params),
                    "train_rows": len(train),
                    "train_seconds": fit_s,
                    **{f"{k}": b.loc[k, "estimate"] for k in b.index},
                    "qini_ci_low": b.loc["qini_coef", "ci_low"],
                    "qini_ci_high": b.loc["qini_coef", "ci_high"],
                    "auuc_ci_low": b.loc["auuc", "ci_low"],
                    "auuc_ci_high": b.loc["auuc", "ci_high"],
                }
            )
            print(
                f"[criteo] {outcome:10s} {name:20s} fit {fit_s:6.1f}s  AUUC {b.loc['auuc', 'estimate']:.4f}  "
                f"Qini {b.loc['qini_coef', 'estimate']:.4f}",
                flush=True,
            )
        plots.save(
            plots.qini_figure(
                curves[outcome],
                f"Criteo 10% sample: Qini curves, {outcome} (test set)",
                f"Incremental {outcome}s",
            ),
            config.CRITEO_DIR / f"criteo_qini_{outcome}.png",
        )
    res = pd.DataFrame(rows)
    res.to_csv(config.CRITEO_DIR / "criteo_results.csv", index=False)
    meta = {
        "rows": len(df),
        "train_rows": len(train),
        "test_rows": len(test),
        "treated_share": float(df.treatment.mean()),
        "visit_rate": float(df.visit.mean()),
        "conversion_rate": float(df.conversion.mean()),
        "models": [m for m, _ in chosen],
        "total_seconds": time.time() - start,
    }
    (config.CRITEO_DIR / "criteo_summary.json").write_text(json.dumps(meta, indent=2))
    print(f"[criteo] done in {time.time() - start:.0f}s")
    return res


def _default_lgbm() -> dict:
    from .models import LGBM_GRID

    return LGBM_GRID[0]
