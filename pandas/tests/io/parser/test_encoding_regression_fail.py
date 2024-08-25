"""
FAIL_TO_PASS tests for the encoding bug in C engine.

These tests PASS with the original code but FAIL after the bug is injected.
The bug causes the C engine to ignore the user-specified encoding and always
decode raw bytes as UTF-8, leading to UnicodeDecodeError for non-UTF-8 files.

Run with:
    pytest test_fail_to_pass.py -v
"""
import os
import tempfile

import pandas as pd
from pandas import DataFrame
import pandas._testing as tm


# Test data files from the pandas repo
PANDAS_REPO = os.path.dirname(pd.__file__)
DATA_DIR = os.path.join(PANDAS_REPO, "tests", "io", "parser", "data")


def test_unicode_encoding_latin1_file():
    """
    Read a Latin-1 encoded CSV file with C engine (default).
    With the bug, C engine tries to decode Latin-1 bytes as UTF-8,
    causing UnicodeDecodeError for bytes like 0xE9, 0xF6.
    """
    path = os.path.join(DATA_DIR, "unicode_series.csv")
    result = pd.read_csv(path, header=None, encoding="latin-1")
    result = result.set_index(0)
    got = result[1][1632]
    expected = "\xc1 k\xf6ldum klaka (Cold Fever) (1994)"
    assert got == expected


def test_encoding_shiftjis_file():
    """
    Read a Shift_JIS encoded CSV file with C engine.
    With the bug, C engine tries to decode Shift_JIS bytes as UTF-8,
    causing UnicodeDecodeError for multi-byte Japanese characters.
    """
    path = os.path.join(DATA_DIR, "sauron.SHIFT_JIS.csv")
    result = pd.read_csv(path, encoding="shiftjis")
    assert len(result) == 13
    assert result.columns.tolist() == ["num", " text"]


def test_encoding_memory_map_latin1():
    """
    GH#40986
    Read a Latin-1 encoded CSV with memory_map=True using C engine.
    With the bug, Latin-1 bytes (0xE9) are invalid UTF-8 sequences,
    causing UnicodeDecodeError.
    """
    expected = DataFrame({"name": ["café"], "value": [100]})
    with tm.ensure_clean() as file:
        expected.to_csv(file, index=False, encoding="latin-1")
        df = pd.read_csv(file, encoding="latin-1", memory_map=True)
    tm.assert_frame_equal(df, expected)


def test_encoding_temp_file_shiftjis():
    """
    GH#31819
    Read a Shift-JIS encoded temp file by path string.
    With the bug, the C engine receives raw Shift-JIS bytes and tries
    to decode them as UTF-8, causing UnicodeDecodeError.
    """
    encoding = "shift-jis"
    title = "てすと"
    data = "こむ"
    expected = DataFrame({title: [data]})

    with tm.ensure_clean() as path:
        with open(path, "wb") as f:
            f.write(f"{title}\n{data}".encode(encoding))
        result = pd.read_csv(path, encoding=encoding)
        tm.assert_frame_equal(result, expected)


def test_parse_encoded_special_characters_utf16():
    """
    GH#16218
    Read a UTF-16 encoded CSV with special Unicode characters.
    With the bug, UTF-16 bytes (containing null bytes) are treated as
    UTF-8, causing UnicodeDecodeError or silently corrupted data.
    """
    data = "a\tb\n：foo\t0\nbar\t1\nbaz\t2"  # noqa: RUF001
    encoding = "utf-16"
    expected = DataFrame(
        data=[["：foo", 0], ["bar", 1], ["baz", 2]],  # noqa: RUF001
        columns=["a", "b"],
    )
    with tm.ensure_clean() as file:
        with open(file, "wb") as f:
            f.write(data.encode(encoding))
        result = pd.read_csv(file, delimiter="\t", encoding=encoding)
    tm.assert_frame_equal(result, expected)


def test_utf16_example_file():
    """
    Read a UTF-16 encoded example file.
    With the bug, UTF-16 BOM bytes (0xFF 0xFE) are invalid UTF-8 start
    bytes, causing UnicodeDecodeError.
    """
    path = os.path.join(DATA_DIR, "utf16_ex.txt")
    result = pd.read_csv(path, encoding="utf-16", sep="\t")
    assert len(result) == 50


def test_utf16_bom_skiprows_file():
    """
    GH#2298
    Read a UTF-16 file with BOM and skiprows=2.
    With the bug, UTF-16 bytes are decoded as UTF-8. Null bytes (\\x00)
    are valid UTF-8, so no error is raised but column names are silently
    corrupted (contain embedded nulls, become 'Unnamed').
    """
    data = """skip this
skip this too
A,B,C
1,2,3
4,5,6"""
    encoding = "utf-16"

    with tm.ensure_clean() as path:
        bytes_data = data.encode(encoding)
        with open(path, "wb") as f:
            f.write(bytes_data)
        result = pd.read_csv(path, encoding=encoding, skiprows=2)
        assert result.columns.tolist() == ["A", "B", "C"]
        assert len(result) == 2
