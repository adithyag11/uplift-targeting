"""Uplift evaluation metrics (FR-09): Qini/uplift curves, AUUC, Qini coefficient, uplift@k,
decile tables and bootstrap confidence intervals.

Curve definitions follow scikit-uplift (Radcliffe's Qini curve and the Rzepakowski uplift
curve), so with unit weights the numbers match ``sklift.metrics`` exactly. The functions also
accept per-row weights, which lets the bootstrap reuse one sort per model: a bootstrap
resample is just a vector of multinomial counts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def _sorted_cumulative(score, y, t, w=None):
    """Sort by score (descending) and return cumulative sums at each distinct score threshold."""
    score, y, t = np.asarray(score, float), np.asarray(y, float), np.asarray(t, float)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    order = np.argsort(score, kind="mergesort")[::-1]
    s, y, t, w = score[order], y[order], t[order], w[order]
    thresholds = np.r_[np.where(np.diff(s))[0], s.size - 1]
    n_all = np.cumsum(w)[thresholds]
    n_t = np.cumsum(w * t)[thresholds]
    n_c = n_all - n_t
    y_t = np.cumsum(w * y * t)[thresholds]
    y_c = np.cumsum(w * y * (1 - t))[thresholds]
    return n_all, n_t, n_c, y_t, y_c


def _safe_div(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.divide(a, b, out=np.zeros_like(a), where=b != 0)


def qini_curve(score, y, t, w=None) -> tuple[np.ndarray, np.ndarray]:
    """Qini curve: incremental outcomes among the top-k, ``Y_t(k) - Y_c(k) * N_t(k) / N_c(k)``."""
    n_all, n_t, n_c, y_t, y_c = _sorted_cumulative(score, y, t, w)
    values = y_t - y_c * _safe_div(n_t, n_c)
    return np.r_[0.0, n_all], np.r_[0.0, values]


def uplift_curve(score, y, t, w=None) -> tuple[np.ndarray, np.ndarray]:
    """Uplift curve: ``(rate_t(k) - rate_c(k)) * k``."""
    n_all, n_t, n_c, y_t, y_c = _sorted_cumulative(score, y, t, w)
    values = (_safe_div(y_t, n_t) - _safe_div(y_c, n_c)) * n_all
    return np.r_[0.0, n_all], np.r_[0.0, values]


def _area(x, v) -> float:
    return float(np.trapezoid(v, x))


def _perfect_qini_score(y, t):
    y, t = np.asarray(y, float), np.asarray(t, float)
    return y * t - y * (1 - t)


def _perfect_uplift_score(y, t, w=None):
    y, t = np.asarray(y, float), np.asarray(t, float)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    control_responders = np.sum(w * ((y == 1) & (t == 0)))
    treated_non_responders = np.sum(w * ((y == 0) & (t == 1)))
    summand = y if control_responders > treated_non_responders else t
    return 2 * (y == t) + summand


def _normalised_area(curve_fn, score, perfect_score, y, t, w=None) -> float:
    x, v = curve_fn(score, y, t, w)
    xp, vp = curve_fn(perfect_score, y, t, w)
    baseline = _area(np.array([0, xp[-1]]), np.array([0, vp[-1]]))
    perfect = _area(xp, vp) - baseline
    return (_area(x, v) - baseline) / perfect if perfect != 0 else float("nan")


def qini_coefficient(score, y, t, w=None) -> float:
    """Area between the Qini curve and random targeting, divided by the same area for a perfect
    model (``sklift.metrics.qini_auc_score`` with ``negative_effect=True``). 0 = random, 1 = perfect.
    Works for binary and continuous outcomes."""
    return _normalised_area(qini_curve, score, _perfect_qini_score(y, t), y, t, w)


def auuc(score, y, t, w=None) -> float:
    """Normalised area under the uplift curve (``sklift.metrics.uplift_auc_score``).

    For a continuous outcome (spend) the Qini-style perfect ordering is used instead, because the
    binary 'perfect uplift' construction does not apply.
    """
    y_arr = np.asarray(y, float)
    binary = np.isin(y_arr, [0.0, 1.0]).all()
    perfect = _perfect_uplift_score(y, t, w) if binary else _perfect_qini_score(y, t)
    return _normalised_area(uplift_curve, score, perfect, y, t, w)


def uplift_at_k(score, y, t, k: float = 0.3, w=None) -> float:
    """Observed uplift (treated rate minus control rate) among the top ``k`` share of all rows."""
    score, y, t = np.asarray(score, float), np.asarray(y, float), np.asarray(t, float)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    order = np.argsort(score, kind="mergesort")[::-1]
    cutoff = int(np.ceil(k * len(score)))
    top = order[:cutoff]
    wt, wc = w[top] * t[top], w[top] * (1 - t[top])
    if wt.sum() == 0 or wc.sum() == 0:
        return float("nan")
    return float((wt * y[top]).sum() / wt.sum() - (wc * y[top]).sum() / wc.sum())


def decile_table(score, y, t, n_bins: int = 10) -> pd.DataFrame:
    """Observed uplift by predicted-uplift decile (decile 1 = highest predicted uplift)."""
    score, y, t = np.asarray(score, float), np.asarray(y, float), np.asarray(t, int)
    order = np.argsort(score, kind="mergesort")[::-1]
    decile = np.empty(len(score), dtype=int)
    decile[order] = np.arange(len(score)) * n_bins // len(score) + 1
    df = pd.DataFrame({"decile": decile, "score": score, "y": y, "t": t})
    rows = []
    for d, g in df.groupby("decile"):
        gt, gc = g[g.t == 1], g[g.t == 0]
        rows.append(
            {
                "decile": d,
                "n_treated": len(gt),
                "n_control": len(gc),
                "rate_treated": gt.y.mean(),
                "rate_control": gc.y.mean(),
                "observed_uplift": gt.y.mean() - gc.y.mean(),
                "mean_predicted_uplift": g.score.mean(),
            }
        )
    return pd.DataFrame(rows)


METRICS = {
    "qini_coef": qini_coefficient,
    "auuc": auuc,
    "uplift@10%": lambda s, y, t, w=None: uplift_at_k(s, y, t, 0.1, w),
    "uplift@20%": lambda s, y, t, w=None: uplift_at_k(s, y, t, 0.2, w),
    "uplift@30%": lambda s, y, t, w=None: uplift_at_k(s, y, t, 0.3, w),
}


def evaluate(score, y, t) -> dict[str, float]:
    """All point metrics for one model on one dataset."""
    return {name: fn(score, y, t) for name, fn in METRICS.items()}


@dataclass
class BootstrapResult:
    point: dict[str, float]
    samples: pd.DataFrame  # one row per resample, one column per metric

    def summary(self, alpha: float = 0.05) -> pd.DataFrame:
        lo, hi = self.samples.quantile(alpha / 2), self.samples.quantile(1 - alpha / 2)
        return pd.DataFrame(
            {
                "estimate": pd.Series(self.point),
                "ci_low": lo,
                "ci_high": hi,
                "se": self.samples.std(),
            }
        )


def bootstrap_weights(t, n_boot: int, seed: int) -> np.ndarray:
    """Multinomial resample counts, stratified on treatment so each arm keeps its size."""
    t = np.asarray(t, int)
    rng = np.random.default_rng(seed)
    W = np.zeros((n_boot, len(t)))
    for arm in (0, 1):
        idx = np.where(t == arm)[0]
        draws = rng.integers(0, len(idx), size=(n_boot, len(idx)))
        for b in range(n_boot):
            W[b, idx] = np.bincount(draws[b], minlength=len(idx))
    return W


class _Presorted:
    """One score sorted once; curve cumulative sums for any weight vector are then O(n)."""

    def __init__(self, score, y, t):
        score = np.asarray(score, float)
        self.order = np.argsort(score, kind="mergesort")[::-1]
        s = score[self.order]
        self.thresholds = np.r_[np.where(np.diff(s))[0], s.size - 1]
        self.y = np.asarray(y, float)[self.order]
        self.t = np.asarray(t, float)[self.order]

    def cums(self, w):
        w = w[self.order]
        th = self.thresholds
        n_all = np.cumsum(w)[th]
        n_t = np.cumsum(w * self.t)[th]
        y_t = np.cumsum(w * self.y * self.t)[th]
        y_c = np.cumsum(w * self.y * (1 - self.t))[th]
        return n_all, n_t, n_all - n_t, y_t, y_c

    def qini_area(self, w):
        n_all, n_t, n_c, y_t, y_c = self.cums(w)
        x, v = np.r_[0.0, n_all], np.r_[0.0, y_t - y_c * _safe_div(n_t, n_c)]
        return _area(x, v), x[-1], v[-1]

    def uplift_area(self, w):
        n_all, n_t, n_c, y_t, y_c = self.cums(w)
        x, v = np.r_[0.0, n_all], np.r_[0.0, (_safe_div(y_t, n_t) - _safe_div(y_c, n_c)) * n_all]
        return _area(x, v), x[-1], v[-1]


def bootstrap(
    score, y, t, n_boot: int = 300, seed: int = 0, weights: np.ndarray | None = None
) -> BootstrapResult:
    """Bootstrap the test-set metrics of fixed predictions.

    Each score (the model's and the two 'perfect' orderings) is sorted once; a resample is a
    vector of counts, so every replicate is a few cumulative sums. Pass the same ``weights``
    matrix to several models to get paired resamples, so differences between models can be
    bootstrapped too. Results equal :func:`evaluate` applied with the same weights (tested).
    """
    W = bootstrap_weights(t, n_boot, seed) if weights is None else weights
    y_arr, t_arr = np.asarray(y, float), np.asarray(t, float)
    binary = np.isin(y_arr, [0.0, 1.0]).all()
    model = _Presorted(score, y_arr, t_arr)
    perf_q = _Presorted(_perfect_qini_score(y_arr, t_arr), y_arr, t_arr)
    perf_u = _Presorted(
        _perfect_uplift_score(y_arr, t_arr) if binary else _perfect_qini_score(y_arr, t_arr),
        y_arr,
        t_arr,
    )
    top = {k: model.order[: int(np.ceil(k * len(y_arr)))] for k in (0.1, 0.2, 0.3)}

    def norm(model_area, perfect):
        p_area, x_end, v_end = perfect
        a, _, _ = model_area
        base = 0.5 * x_end * v_end
        return (a - base) / (p_area - base) if p_area != base else np.nan

    samples = []
    for w in W:
        rec = {
            "qini_coef": norm(model.qini_area(w), perf_q.qini_area(w)),
            "auuc": norm(model.uplift_area(w), perf_u.uplift_area(w)),
        }
        for k, idx in top.items():
            wt, wc = w[idx] * t_arr[idx], w[idx] * (1 - t_arr[idx])
            rec[f"uplift@{int(k * 100)}%"] = (
                (wt * y_arr[idx]).sum() / wt.sum() - (wc * y_arr[idx]).sum() / wc.sum()
                if wt.sum() > 0 and wc.sum() > 0
                else np.nan
            )
        samples.append(rec)
    return BootstrapResult(point=evaluate(score, y, t), samples=pd.DataFrame(samples))
