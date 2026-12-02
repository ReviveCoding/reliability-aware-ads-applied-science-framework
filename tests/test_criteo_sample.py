import gzip

import pandas as pd
import pytest

from scripts.criteo_click_sample import load_criteo_click_sample


def test_text_prefix_preserves_whole_shard_type_inference(tmp_path):
    path = tmp_path / "clicks.tsv.gz"
    with gzip.open(path, "wt") as stream:
        stream.write("1\t2\t001\n0\t4\ttext\n")
    frame, files = load_criteo_click_sample(tmp_path, max_rows=1)
    assert list(frame.columns) == ["label", "col_1", "col_2"]
    assert frame.loc[0, "col_2"] == "001"
    assert files == [path]


def test_parquet_limit_across_shards(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    frame = pd.DataFrame({"label": [1, 0] * 8, "x": range(16), "cat": ["a"] * 16})
    csv = tmp_path / "a.csv"
    parquet = tmp_path / "b.parquet"
    frame.head(2).to_csv(csv, index=False)
    pq.write_table(pa.Table.from_pandas(frame), parquet, row_group_size=2)
    got, sources = load_criteo_click_sample(tmp_path, max_rows=7)
    expected = pd.concat([frame.head(2), pd.read_parquet(parquet)], ignore_index=True).head(7)
    pd.testing.assert_frame_equal(got, expected, check_exact=True)
    assert sources == [csv, parquet]
