"""Baselines (FR-05) and uplift models (FR-06, FR-07, FR-15) behind one small interface.

Every model is fitted on one campaign against the no-email group and exposes
``fit(X, t, y)`` and ``predict(X) -> score``. For uplift models the score is the predicted
incremental effect (probability points for binary outcomes, dollars for spend). For the
response baseline it is the predicted purchase probability if emailed, and for random targeting
it is noise.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config

warnings.filterwarnings("ignore", category=UserWarning)

BINARY_MODELS = [
    "random",
    "response",
    "s_learner",
    "t_learner",
    "class_transformation",
    "uplift_rf",
    "x_learner",
    "dr_learner",
]
REGRESSION_MODELS = ["random", "response", "s_learner", "t_learner", "x_learner", "dr_learner"]
UPLIFT_MODELS = [
    "s_learner",
    "t_learner",
    "class_transformation",
    "uplift_rf",
    "x_learner",
    "dr_learner",
]

MODEL_LABELS = {
    "random": "Random targeting",
    "response": "Response model",
    "s_learner": "S-learner",
    "t_learner": "T-learner",
    "class_transformation": "Class transformation",
    "uplift_rf": "Uplift random forest",
    "x_learner": "X-learner",
    "dr_learner": "DR-learner",
    "ensemble": "Ensemble (average)",
}

# Small, heavily regularised LightGBM settings: conversions are rare (~1%), so deep trees overfit.
LGBM_GRID = [
    {"n_estimators": 150, "learning_rate": 0.03, "num_leaves": 7, "min_child_samples": 300},
    {"n_estimators": 300, "learning_rate": 0.02, "num_leaves": 4, "min_child_samples": 800},
    {"n_estimators": 100, "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 150},
]
LOGISTIC = {"base": "logistic", "C": 0.1}


def param_grid(name: str, outcome: str) -> list[dict[str, Any]]:
    """Hyper-parameter candidates searched by cross-validation on the training set."""
    binary = outcome != "spend"
    if name == "random":
        return [{}]
    if name == "response":
        return [{"base": "lgbm", **p} for p in LGBM_GRID] + ([LOGISTIC] if binary else [])
    if name in ("t_learner", "class_transformation"):
        return [{"base": "lgbm", **p} for p in LGBM_GRID] + ([LOGISTIC] if binary else [])
    if name in ("s_learner", "x_learner", "dr_learner"):
        return [{"base": "lgbm", **p} for p in LGBM_GRID]
    if name == "uplift_rf":
        return [
            {"n_estimators": 100, "max_depth": 4, "min_samples_leaf": 400},
            {"n_estimators": 100, "max_depth": 6, "min_samples_leaf": 200},
            {"n_estimators": 100, "max_depth": 8, "min_samples_leaf": 500},
        ]
    raise ValueError(f"Unknown model '{name}'")


def _base(params: dict[str, Any], binary: bool, seed: int):
    p = dict(params)
    base = p.pop("base", "lgbm")
    if base == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(C=p.get("C", 1.0), max_iter=2000))
    cls = LGBMClassifier if binary else LGBMRegressor
    return cls(
        **p,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=seed,
        verbose=-1,
        n_jobs=4,
    )


class UpliftModel:
    """Uniform wrapper. ``name`` is one of :data:`BINARY_MODELS` / :data:`REGRESSION_MODELS`."""

    def __init__(
        self, name: str, binary: bool = True, params: dict | None = None, seed: int = config.SEED
    ):
        self.name, self.binary, self.params, self.seed = name, binary, dict(params or {}), seed
        self.model_ = None
        self.feature_names_: list[str] | None = None

    # -- fitting -------------------------------------------------------------------------------
    def fit(self, X: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> UpliftModel:
        X = pd.DataFrame(X)
        self.feature_names_ = list(X.columns)
        t, y = np.asarray(t).astype(int), np.asarray(y)
        Xv = X.to_numpy(float)
        n, b, s = self.name, self.binary, self.seed
        if n == "random":
            self.model_ = None
        elif n == "response":
            self.model_ = _base(self.params, b, s).fit(Xv[t == 1], y[t == 1])
        elif n == "s_learner":
            from sklift.models import SoloModel

            self.model_ = SoloModel(_base(self.params, b, s), method="dummy").fit(X, y, t)
        elif n == "t_learner":
            from sklift.models import TwoModels

            self.model_ = TwoModels(
                _base(self.params, b, s), _base(self.params, b, s), method="vanilla"
            ).fit(X, y, t)
        elif n == "class_transformation":
            from sklift.models import ClassTransformation

            if not b:
                raise ValueError("Class transformation needs a binary outcome")
            self.model_ = ClassTransformation(_base(self.params, True, s)).fit(X, y, t)
        elif n == "uplift_rf":
            from causalml.inference.tree import UpliftRandomForestClassifier

            if not b:
                raise ValueError("Uplift random forest needs a binary outcome")
            self.model_ = UpliftRandomForestClassifier(
                control_name="control",
                evaluationFunction="KL",
                random_state=s,
                n_jobs=4,
                **self.params,
            ).fit(Xv, treatment=np.where(t == 1, "treatment", "control"), y=y)
        elif n in ("x_learner", "dr_learner"):
            self.model_ = self._fit_meta(Xv, t, y)
        elif n == "ensemble":
            # params = {"members": [[name, params], ...]}: average of the members' uplift
            self.model_ = [
                UpliftModel(m, self.binary, p, self.seed).fit(X, t, y)
                for m, p in self.params["members"]
            ]
        else:
            raise ValueError(f"Unknown model '{n}'")
        return self

    def _fit_meta(self, Xv, t, y):
        from causalml.inference.meta import BaseDRLearner, BaseXClassifier, BaseXRegressor

        treat = np.where(t == 1, "treatment", "control")
        p = np.full(len(t), t.mean())  # randomised experiment: propensity is known
        if self.name == "x_learner":
            if self.binary:
                m = BaseXClassifier(
                    outcome_learner=_base(self.params, True, self.seed),
                    effect_learner=_base(self.params, False, self.seed),
                    control_name="control",
                )
            else:
                m = BaseXRegressor(
                    learner=_base(self.params, False, self.seed), control_name="control"
                )
        else:
            m = BaseDRLearner(learner=_base(self.params, False, self.seed), control_name="control")
            # DR-learner cross-fits internally; fix its fold seed for reproducibility
            m.fit(Xv, treatment=treat, y=y, p={"treatment": p}, seed=self.seed)
            self._meta_p = t.mean()
            return m
        m.fit(Xv, treatment=treat, y=y, p={"treatment": p})
        self._meta_p = t.mean()
        return m

    # -- prediction ----------------------------------------------------------------------------
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X = pd.DataFrame(X)
        if self.feature_names_ is not None:
            X = X[self.feature_names_]
        Xv = X.to_numpy(float)
        n = self.name
        if n == "random":
            return np.random.default_rng(self.seed).random(len(X))
        if n == "response":
            if self.binary:
                return self.model_.predict_proba(Xv)[:, 1]
            return self.model_.predict(Xv)
        if n in ("s_learner", "t_learner", "class_transformation"):
            return np.asarray(self.model_.predict(X), float).ravel()
        if n == "uplift_rf":
            return np.asarray(self.model_.predict(Xv), float).ravel()
        if n in ("x_learner", "dr_learner"):
            p = {"treatment": np.full(len(X), self._meta_p)}
            if n == "x_learner":
                return np.asarray(self.model_.predict(Xv, p=p), float).ravel()
            return np.asarray(self.model_.predict(Xv), float).ravel()
        if n == "ensemble":
            return np.mean([m.predict(X) for m in self.model_], axis=0)
        raise ValueError(f"Unknown model '{n}'")

    def __repr__(self) -> str:
        return f"UpliftModel({self.name!r}, binary={self.binary}, params={self.params})"
