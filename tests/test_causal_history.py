import pandas as pd
import pytest
from src.ctr_cvr.feature_builder import build_features, NUMERIC_COLS
from src.common.splits import temporal_split


def ads():
    return pd.DataFrame(dict(
        impression_id=range(6), timestamp=[1, 2, 2, 3, 4, 6],
        campaign_id=list("ABBAAA"), category=["x"] * 6,
        click=[1, 0, 1, 1, 0, 0], conversion=[1, 0, 0, 0, 0, 0],
        conversion_delay=[3, 0, 0, 0, 0, 0], position=1, relevance=0.5,
        bid=1,
    ))


def test_past_only_and_same_time_permutation():
    frame = ads()
    expected = build_features(frame.iloc[:3]).set_index("impression_id")[NUMERIC_COLS]
    frame.loc[frame.timestamp >= 2, "click"] = 1 - frame.click
    actual = build_features(frame.sample(frac=1, random_state=1)).set_index("impression_id")
    pd.testing.assert_frame_equal(expected, actual.loc[expected.index, NUMERIC_COLS])
    assert (actual.loc[[1, 2], ["cum_clicks", "cum_impressions", "cum_conversions"]] == 0).all().all()


def test_confirmation_is_strictly_earlier():
    frame = ads()
    result = build_features(frame).set_index("impression_id")
    assert result.loc[[3, 4, 5], "cum_conversions"].tolist() == [0, 0, 1]
    frame["conversion_timestamp"] = [5, None, None, None, None, None]
    assert build_features(frame).set_index("impression_id").loc[5, "cum_conversions"] == 1
    frame.loc[0, "conversion_timestamp"] = 0
    with pytest.raises(ValueError):
        build_features(frame)


def test_split_uses_whole_time_buckets():
    train, val, test = temporal_split(ads(), train_frac=0.34, val_frac=0.3)
    assert train.timestamp.max() < val.timestamp.min() <= val.timestamp.max() < test.timestamp.min()
