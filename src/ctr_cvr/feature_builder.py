import numpy as np
import pandas as pd


CATEGORICAL_COLS = ["campaign_id", "advertiser_id", "product_id", "query_id", "category"]
NUMERIC_COLS = [
    "bid", "position", "relevance", "timestamp", "campaign_age",
    "cum_impressions", "cum_clicks", "cum_conversions", "click_velocity",
    "conversion_maturity", "sparse_history_score", "lifecycle_state_index",
    "expected_pctr"
]


def _previous_clicks(df, group=None):
    """Return counts through the last completed time bucket, in input order."""
    keys = ([group] if group else []) + ["timestamp"]
    buckets = df.groupby(keys, observed=True, dropna=False, sort=True)["click"].agg(["size", "sum"])
    totals = buckets.groupby(level=0, dropna=False).cumsum() if group else buckets.cumsum()
    index = pd.MultiIndex.from_frame(df[keys]) if group else df["timestamp"]
    return (totals - buckets).reindex(index).to_numpy().T


def _previous_conversions(df):
    # A missing confirmation is still pending. The synthetic generator has
    # immediate confirmation, which becomes visible in the next time bucket.
    if "conversion_timestamp" in df:
        confirmed = df["conversion_timestamp"]
    else:
        confirmed = df["timestamp"] + df.get("conversion_delay", 0)
    if (confirmed < df["timestamp"]).any():
        raise ValueError("conversion confirmed before its impression")
    events = df["conversion"].groupby([df["campaign_id"], confirmed], observed=True).sum()
    events.index.names = ["campaign_id", "timestamp"]
    queries = pd.MultiIndex.from_frame(df[["campaign_id", "timestamp"]])
    # Also account for conversions confirmed between impression timestamps.
    events = events.reindex(events.index.union(queries.unique()), fill_value=0).sort_index()
    return (events.groupby(level=0).cumsum() - events).reindex(queries).to_numpy()


def add_lifecycle_features(df):
    if df[["timestamp", "campaign_id"]].isna().any().any():
        raise ValueError("timestamp and campaign_id are required")
    df = df.sort_values(["campaign_id", "timestamp", "impression_id"]).copy()
    df["campaign_age"] = df.groupby("campaign_id")["timestamp"].transform(lambda x: x - x.min() + 1)
    df["cum_impressions"], df["cum_clicks"] = _previous_clicks(df, "campaign_id")
    df["cum_conversions"] = _previous_conversions(df)
    df["click_velocity"] = df["cum_clicks"] / (df["cum_impressions"] + 1)
    df["conversion_maturity"] = np.log1p(df["cum_conversions"]) / np.log1p(df["cum_impressions"] + 2)
    df["sparse_history_score"] = 1 / np.sqrt(df["cum_impressions"] + 1)
    df["lifecycle_state_index"] = (
        0.35 * (np.log1p(df["cum_impressions"]) / np.log1p(100)).clip(0, 1)
        + 0.35 * df["click_velocity"].clip(0, 1)
        + 0.20 * df["conversion_maturity"].clip(0, 1)
        - 0.10 * df["sparse_history_score"].clip(0, 1)
    )
    df["lifecycle_state_index"] = df["lifecycle_state_index"].fillna(0).clip(0, 1)
    return df


def add_expected_pctr(df):
    counts, clicks = _previous_clicks(df, "category")
    global_counts, global_clicks = _previous_clicks(df)
    cold = np.divide(global_clicks, global_counts, out=np.full(len(df), 0.05), where=global_counts > 0)
    cat_prior = np.divide(clicks, counts, out=cold, where=counts > 0)
    pos_prior = 0.09 * np.exp(-0.28 * (df["position"] - 1))
    relevance_prior = 0.03 + 0.12 * df["relevance"]
    maturity_prior = 0.02 * df.get("lifecycle_state_index", 0)
    expected = 0.35 * cat_prior + 0.30 * pos_prior + 0.25 * relevance_prior + 0.10 * maturity_prior
    df = df.copy()
    df["expected_pctr"] = expected.clip(1e-4, 0.8)
    return df


def build_features(df):
    df = add_lifecycle_features(df)
    df = add_expected_pctr(df)
    return df


def feature_columns():
    return CATEGORICAL_COLS, NUMERIC_COLS
