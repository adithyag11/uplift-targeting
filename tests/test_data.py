import numpy as np
import pandas as pd
import pytest

from uplift_targeting import config, features
from uplift_targeting.data import DataValidationError, clean, load_hillstrom, validate


def test_valid_data_passes(raw):
    validate(raw)


def test_missing_column(raw):
    with pytest.raises(DataValidationError, match="Missing columns"):
        validate(raw.drop(columns="spend"))


def test_nulls_reported(raw):
    bad = raw.copy()
    bad.loc[3, "history"] = np.nan
    with pytest.raises(DataValidationError, match="Null values"):
        validate(bad)


def test_bad_category_reported(raw):
    bad = raw.copy()
    bad.loc[0, "segment"] = "SMS"
    with pytest.raises(DataValidationError, match="segment"):
        validate(bad)


def test_wrong_type_reported(raw):
    bad = raw.copy()
    bad["recency"] = bad["recency"].astype(str)
    with pytest.raises(DataValidationError, match="numeric"):
        validate(bad)


def test_negative_spend_reported(raw):
    bad = raw.copy()
    bad.loc[0, "spend"] = -5
    with pytest.raises(DataValidationError, match="negative"):
        validate(bad)


def test_outcome_consistency(raw):
    bad = raw.copy()
    i = bad.index[bad.conversion == 0][0]
    bad.loc[i, "spend"] = 10.0
    with pytest.raises(DataValidationError, match="spend > 0 without a conversion"):
        validate(bad)


def test_clean_fixes_suburban_and_adds_id(raw):
    out = clean(raw)
    assert "Surburban" not in set(out.zip_code)
    assert out.customer_id.is_unique and out.customer_id.iloc[0] == "C00001"


def test_load_from_csv(tmp_path, raw):
    p = tmp_path / "h.csv"
    raw.to_csv(p, index=False)
    df = load_hillstrom(p, download=False)
    assert len(df) == len(raw)


def test_load_missing_file_without_download(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_hillstrom(tmp_path / "nope.csv", download=False)


def test_encode_fixed_columns(raw):
    df = clean(raw)
    X = features.encode(df)
    assert list(X.columns) == features.feature_names()
    # a single customer gets the same columns
    assert list(features.encode(df.iloc[[0]]).columns) == features.feature_names()
    assert X.filter(like="zip_code_").sum(axis=1).eq(1).all()
    assert all(f in features.FEATURE_LABELS for f in X.columns)


def test_encode_unknown_level(raw):
    df = clean(raw)
    df.loc[0, "channel"] = "Fax"
    with pytest.raises(ValueError, match="Unknown levels"):
        features.encode(df)


def test_split_is_stratified_and_disjoint(raw):
    df = clean(raw)
    tr, te = features.split(df)
    assert len(tr) + len(te) == len(df)
    assert set(tr.customer_id).isdisjoint(te.customer_id)
    assert abs(len(te) / len(df) - config.TEST_SIZE) < 0.01
    share_tr = tr.segment.value_counts(normalize=True).sort_index()
    share_te = te.segment.value_counts(normalize=True).sort_index()
    assert (share_tr - share_te).abs().max() < 0.01


def test_campaign_data(raw):
    df = clean(raw)
    cd = features.campaign_data(df, "mens")
    assert set(cd.frame.segment) == {config.MENS, config.CONTROL}
    assert cd.t.sum() == (cd.frame.segment == config.MENS).sum()
    assert isinstance(cd.X, pd.DataFrame) and len(cd.X) == len(cd.t)
