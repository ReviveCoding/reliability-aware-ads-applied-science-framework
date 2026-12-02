"""Read a reproducible prefix of ordered Criteo click-log shards."""

from pathlib import Path

import pandas as pd


def list_candidate_files(data_dir):
    root = Path(data_dir)
    files = []
    for pattern in ["*.parquet", "*.csv", "*.tsv", "*.txt", "*.gz"]:
        files.extend(root.rglob(pattern))
    files = [p for p in files if p.is_file()]
    if not files:
        raise FileNotFoundError(f"No Criteo click-log sample files found under {root}")
    return sorted(files)


def read_one_file(path, nrows=None):
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        if nrows is not None and nrows > 0 and pd.get_option("io.parquet.engine") != "fastparquet":
            try:
                import pyarrow as pa
                import pyarrow.parquet as pq
            except ImportError:
                pass
            else:
                with pq.ParquetFile(path) as parquet:
                    schema = parquet.schema_arrow
                    # Pandas categorical/dictionary columns can use levels in later row groups.
                    # Keep their original whole-file category inference.
                    simple = all(
                        pa.types.is_integer(field.type) or pa.types.is_floating(field.type)
                        or pa.types.is_string(field.type) or pa.types.is_boolean(field.type)
                        for field in schema
                    )
                    if simple and parquet.metadata.num_rows > nrows:
                        rows, groups = 0, []
                        for group in range(parquet.num_row_groups):
                            groups.append(group)
                            rows += parquet.metadata.row_group(group).num_rows
                            if rows >= nrows:
                                break
                        return parquet.read_row_groups(groups).slice(0, nrows).to_pandas()
        return pd.read_parquet(path)

    try:
        df = pd.read_csv(path)
        if df.shape[1] <= 2:
            raise ValueError("Likely not comma-separated.")
        return df
    except Exception:
        df = pd.read_csv(path, sep="\t", header=None)

    if df.shape[1] == 40:
        df.columns = ["label"] + [f"I{i}" for i in range(1, 14)] + [f"C{i}" for i in range(1, 27)]
    else:
        df.columns = [f"col_{i}" for i in range(df.shape[1])]
        df = df.rename(columns={"col_0": "label"})
    return df


def load_criteo_click_sample(data_dir, max_rows=250000, max_files=6):
    files = list_candidate_files(data_dir)
    parts = []
    rows = 0

    for file in files[:max_files]:
        print(f"Reading: {file}")
        remaining = max_rows - rows if max_rows > 0 else None
        df = read_one_file(file, nrows=remaining)
        # For delimited files, pandas can infer the retained rows' types from a later row.
        # Trim only after whole-file inference; do not concatenate the discarded suffix.
        if remaining is not None and len(df) > remaining:
            df = df.iloc[:remaining].copy()
        if len(df) == 0:
            continue
        parts.append(df)
        rows += len(df)
        if rows >= max_rows:
            break

    if not parts:
        raise ValueError("No readable rows loaded from Criteo click-log sample files.")

    out = pd.concat(parts, ignore_index=True).head(max_rows).copy()
    return out, files[:max_files]
