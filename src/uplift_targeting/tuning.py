"""Hyper-parameter tuning with (repeated) K-fold cross-validation on the training set only."""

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


def fold_splits(
    t: np.ndarray, y: np.ndarray, folds: int, seed: int, repeats: int = 1
) -> list[list[tuple[np.ndarray, np.ndarray]]]:
    """The (train, validation) index pairs for each repeat. Seeds are seed, seed+1, ...; every
    model sees the same splits, so out-of-fold predictions can be averaged across models."""
    strata = _strata(np.asarray(t), y)
    dummy = np.zeros(len(strata))
    return [
        list(StratifiedKFold(folds, shuffle=True, random_state=seed + r).split(dummy, strata))
        for r in range(repeats)
    ]


def score_oof(oofs: np.ndarray, t: np.ndarray, y: np.ndarray, splits) -> np.ndarray:
    """Qini coefficient of out-of-fold predictions on every validation fold (all repeats)."""
    scores = []
    for r, rep in enumerate(splits):
        for _, va in rep:
            scores.append(qini_coefficient(oofs[r][va], y[va], t[va]))
    return np.array(scores)


def cv_score(
    name: str,
    params: dict,
    X: pd.DataFrame,
    t: np.ndarray,
    y: np.ndarray,
    binary: bool,
    folds: int = config.CV_FOLDS,
    seed: int = config.SEED,
    repeats: int = 1,
) -> tuple[float, float, np.ndarray]:
    """Mean and SD of the fold Qini coefficient over all folds and repeats, plus out-of-fold
    predictions with shape (repeats, n)."""
    splits = fold_splits(t, y, folds, seed, repeats)
    oofs = np.zeros((repeats, len(t)))
    for r, rep in enumerate(splits):
        for tr, va in rep:
            m = UpliftModel(name, binary, params, seed).fit(X.iloc[tr], t[tr], y[tr])
            oofs[r, va] = m.predict(X.iloc[va])
    scores = score_oof(oofs, t, y, splits)
    return float(scores.mean()), float(scores.std()), oofs


def tune(
    name: str,
    X: pd.DataFrame,
    t: np.ndarray,
    y: np.ndarray,
    outcome: str,
    folds: int = config.CV_FOLDS,
    seed: int = config.SEED,
    repeats: int = 1,
) -> dict:
    """Grid search over :func:`models.param_grid`; returns the best params, its CV score and
    out-of-fold predictions (shape repeats x n), and the full CV table."""
    binary = outcome != "spend"
    rows = []
    best = None
    for i, params in enumerate(param_grid(name, outcome)):
        start = time.time()
        mean, sd, oofs = cv_score(name, params, X, t, y, binary, folds, seed, repeats)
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
            best = {"params": params, "cv_qini": mean, "cv_qini_sd": sd, "oof": oofs}
    return {**best, "table": pd.DataFrame(rows), "folds": folds, "repeats": repeats}


def ensemble_cv(
    member_oofs: list[np.ndarray],
    t: np.ndarray,
    y: np.ndarray,
    folds: int = config.CV_FOLDS,
    seed: int = config.SEED,
    repeats: int = 1,
) -> tuple[float, float]:
    """CV score of the average of several models' out-of-fold predictions (same splits)."""
    avg = np.mean(np.stack(member_oofs), axis=0)
    scores = score_oof(avg, t, y, fold_splits(t, y, folds, seed, repeats))
    return float(scores.mean()), float(scores.std())
