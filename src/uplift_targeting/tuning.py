"""Hyper-parameter tuning with K-fold cross-validation on the training set only (no test data)."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from . import config
from .evaluation import qini_coefficient
from .models import UpliftModel, param_grid


def _strata(t: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Stratify folds on treatment x (outcome > 0), so rare buyers are spread evenly."""
    return t * 2 + (np.asarray(y) > 0).astype(int)


def cv_score(
    name: str,
    params: dict,
    X: pd.DataFrame,
    t: np.ndarray,
    y: np.ndarray,
    binary: bool,
    folds: int = config.CV_FOLDS,
    seed: int = config.SEED,
) -> tuple[float, float, np.ndarray]:
    """Mean and SD of the fold Qini coefficient, plus out-of-fold predictions."""
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    scores, oof = [], np.zeros(len(t))
    for tr, va in skf.split(X, _strata(t, y)):
        m = UpliftModel(name, binary, params, seed).fit(X.iloc[tr], t[tr], y[tr])
        oof[va] = m.predict(X.iloc[va])
        scores.append(qini_coefficient(oof[va], y[va], t[va]))
    return float(np.mean(scores)), float(np.std(scores)), oof


def tune(
    name: str,
    X: pd.DataFrame,
    t: np.ndarray,
    y: np.ndarray,
    outcome: str,
    folds: int = config.CV_FOLDS,
    seed: int = config.SEED,
) -> dict:
    """Grid search over :func:`models.param_grid`; returns the best params and the full CV table."""
    binary = outcome != "spend"
    rows = []
    best = None
    for i, params in enumerate(param_grid(name, outcome)):
        start = time.time()
        mean, sd, oof = cv_score(name, params, X, t, y, binary, folds, seed)
        rows.append(
            {
                "model": name,
                "candidate": i,
                "params": params,
                "cv_qini": mean,
                "cv_qini_sd": sd,
                "seconds": time.time() - start,
            }
        )
        if best is None or mean > best["cv_qini"]:
            best = {"params": params, "cv_qini": mean, "cv_qini_sd": sd, "oof": oof}
    return {**best, "table": pd.DataFrame(rows)}
