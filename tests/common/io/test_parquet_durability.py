"""The Parquet writer must never lose rows that are already on disk, nor lose new ones silently."""
import subprocess
import sys

import pandas as pd
import pytest

from network_dismantling.common.storage.pandas.parquet import ParquetDataFrameWriter

COLUMNS = ["network", "r_auc"]

KILLED_SESSION = """
import os, sys, time
import pandas as pd
from network_dismantling.common.storage.pandas.parquet import ParquetDataFrameWriter

writer = ParquetDataFrameWriter(sys.argv[1], ["network", "r_auc"], mode="append")
writer.write(pd.DataFrame({"network": ["killed"], "r_auc": [0.0]}))
time.sleep(1)
os._exit(9)
"""


def rows(name, count, **extra):
    return pd.DataFrame({"network": [name] * count, "r_auc": [1.0] * count, **extra})


def append(path, frame, columns=COLUMNS):
    with ParquetDataFrameWriter(path, columns, mode="append") as writer:
        writer.write(frame)


def test_killed_session_keeps_previous_rows(tmp_path):
    path = tmp_path / "runs.parquet"
    append(path, rows("first", 10))

    subprocess.run([sys.executable, "-c", KILLED_SESSION, str(path)], check=False)
    assert len(pd.read_parquet(path)) == 10

    append(path, rows("second", 5))
    assert len(pd.read_parquet(path)) == 15


def test_unreadable_file_is_kept_aside(tmp_path):
    path = tmp_path / "runs.parquet"
    path.write_bytes(b"PAR1 truncated")

    append(path, rows("new", 3))

    assert len(pd.read_parquet(path)) == 3
    (backup,) = tmp_path.glob("runs.parquet.unreadable-*")
    assert backup.read_bytes() == b"PAR1 truncated"


def test_append_with_a_new_column(tmp_path):
    path = tmp_path / "runs.parquet"
    append(path, rows("old", 4))
    append(path, rows("new", 2, threshold=0.1), columns=COLUMNS + ["threshold"])

    result = pd.read_parquet(path)
    assert len(result) == 6
    assert result["threshold"].notna().tolist() == [False] * 4 + [True] * 2


def test_failed_merge_is_reported_and_keeps_the_file(tmp_path):
    path = tmp_path / "runs.parquet"
    append(path, rows("old", 4))

    with pytest.raises(RuntimeError):
        append(path, pd.DataFrame({"network": ["new"], "r_auc": ["not a number"]}))

    assert len(pd.read_parquet(path)) == 4


def test_no_partial_files_left_after_a_clean_session(tmp_path):
    append(tmp_path / "runs.parquet", rows("a", 1))
    append(tmp_path / "runs.parquet", rows("b", 1))

    assert [file.name for file in tmp_path.iterdir()] == ["runs.parquet"]
