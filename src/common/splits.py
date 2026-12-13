from sklearn.model_selection import train_test_split


def temporal_split(df, time_col="timestamp", train_frac=0.6, val_frac=0.2):
    if df[time_col].isna().any() or not 0 < train_frac < train_frac + val_frac < 1:
        raise ValueError("invalid timestamp or split fractions")
    df = df.sort_values(time_col, kind="stable").reset_index(drop=True)
    starts = df.index[~df[time_col].duplicated()]
    if len(starts) < 3:
        raise ValueError("three distinct timestamps required")
    n_train = min(starts[1:-1], key=lambda i: abs(i - len(df) * train_frac))
    end = min(starts[starts > n_train], key=lambda i: abs(i - len(df) * (train_frac + val_frac)))
    n_val = end - n_train
    train = df.iloc[:n_train].copy()
    val = df.iloc[n_train:n_train+n_val].copy()
    test = df.iloc[n_train+n_val:].copy()
    return train, val, test


def random_split(df, target_col, seed=42):
    train, temp = train_test_split(df, test_size=0.4, random_state=seed, stratify=df[target_col])
    val, test = train_test_split(temp, test_size=0.5, random_state=seed, stratify=temp[target_col])
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)
