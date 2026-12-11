import numpy as np
import pytest
from sklift.metrics import qini_auc_score, uplift_auc_score
from sklift.metrics import uplift_at_k as sk_uplift_at_k

from uplift_targeting import evaluation as ev


@pytest.fixture
def sample():
    rng = np.random.default_rng(1)
    n = 4000
    t = rng.integers(0, 2, n)
    x = rng.random(n)
    y = (rng.random(n) < 0.05 + 0.1 * t * x).astype(int)
    score = x + rng.normal(0, 0.3, n)
    return score, y, t


def test_matches_sklift(sample):
    s, y, t = sample
    assert ev.qini_coefficient(s, y, t) == pytest.approx(qini_auc_score(y, s, t), abs=1e-10)
    assert ev.auuc(s, y, t) == pytest.approx(uplift_auc_score(y, s, t), abs=1e-10)
    assert ev.uplift_at_k(s, y, t, 0.3) == pytest.approx(
        sk_uplift_at_k(y, s, t, strategy="overall", k=0.3), abs=1e-10
    )


def test_matches_sklift_with_ties(sample):
    s, y, t = sample
    s = np.round(s, 1)  # many tied scores, like a tree model
    assert ev.qini_coefficient(s, y, t) == pytest.approx(qini_auc_score(y, s, t), abs=1e-10)


def test_perfect_and_random_ordering(sample):
    s, y, t = sample
    perfect = y * t - y * (1 - t)
    assert ev.qini_coefficient(perfect, y, t) == pytest.approx(1.0)
    assert ev.qini_coefficient(-perfect, y, t) < 0
    assert ev.qini_coefficient(s, y, t) > 0  # informative score beats random


def test_qini_curve_hand_example():
    # Two treated buyers, one control buyer; scores rank treated buyers first.
    score = np.array([4, 3, 2, 1])
    y = np.array([1, 1, 0, 1])
    t = np.array([1, 1, 0, 0])
    x, v = ev.qini_curve(score, y, t)
    assert x.tolist() == [0, 1, 2, 3, 4]
    # at k=4: Y_t=2, Y_c=1, N_t/N_c = 1 -> 1
    assert v[-1] == pytest.approx(1.0)
    assert v[2] == pytest.approx(2.0)  # no controls yet -> Y_t


def test_weights_equal_duplication(sample):
    s, y, t = sample
    w = np.ones(len(s))
    w[:100] = 2
    dup_s, dup_y, dup_t = (np.r_[a, a[:100]] for a in (s, y, t))
    assert ev.qini_coefficient(s, y, t, w) == pytest.approx(
        ev.qini_coefficient(dup_s, dup_y, dup_t), abs=1e-10
    )


def test_continuous_outcome_runs(sample):
    s, y, t = sample
    spend = y * 100.0
    assert np.isfinite(ev.qini_coefficient(s, spend, t))
    assert np.isfinite(ev.auuc(s, spend, t))


def test_uplift_at_k_empty_group_is_nan():
    s = np.array([3, 2, 1, 0])
    y = np.array([1, 0, 1, 0])
    t = np.array([1, 1, 0, 0])
    assert np.isnan(ev.uplift_at_k(s, y, t, 0.5))


def test_decile_table(sample):
    s, y, t = sample
    d = ev.decile_table(s, y, t)
    assert d["decile"].tolist() == list(range(1, 11))
    assert d[["n_treated", "n_control"]].sum().sum() == len(s)
    assert d["mean_predicted_uplift"].is_monotonic_decreasing
    assert d["observed_uplift"].iloc[:3].mean() > d["observed_uplift"].iloc[-3:].mean()


def test_bootstrap(sample):
    s, y, t = sample
    b = ev.bootstrap(s, y, t, n_boot=50, seed=0)
    summ = b.summary()
    assert set(summ.index) == set(ev.METRICS)
    assert (summ["ci_low"] <= summ["ci_high"]).all()
    assert len(b.samples) == 50


def test_fast_bootstrap_equals_reference(sample):
    s, y, t = sample
    s = np.round(s, 2)
    W = ev.bootstrap_weights(t, 3, 7)
    b = ev.bootstrap(s, y, t, weights=W)
    for i, w in enumerate(W):
        for name, fn in ev.METRICS.items():
            assert b.samples.loc[i, name] == pytest.approx(fn(s, y, t, w), abs=1e-9), name


def test_bootstrap_weights_keep_arm_sizes(sample):
    _, _, t = sample
    W = ev.bootstrap_weights(t, 10, 0)
    assert np.allclose(W[:, t == 1].sum(axis=1), (t == 1).sum())
    assert np.allclose(W[:, t == 0].sum(axis=1), (t == 0).sum())
