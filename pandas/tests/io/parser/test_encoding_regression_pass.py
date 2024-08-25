"""
PASS_TO_PASS tests for the encoding bug in C engine.

These tests PASS both with and without the bug, demonstrating that the
bug is specific to non-UTF-8 encodings with file path strings.
"""
import os
import tempfile
from io import BytesIO

import pandas as pd
from pandas import DataFrame
import pandas._testing as tm


def test_utf8_file_path():
    """
    UTF-8 encoded file with non-ASCII characters. Should work
    because C engine can decode UTF-8 bytes natively.
    """
    with tm.ensure_clean() as path:
        with open(path, "w", encoding="utf-8") as f:
            f.write("name,value\ncafé,100\n")
        result = pd.read_csv(path, encoding="utf-8")
        assert result["name"].iloc[0] == "café"


def test_utf8_memory_map():
    """
    UTF-8 file with memory_map=True. Should still work because
    UTF-8 is correctly decoded by the C engine in binary mode.
    """
    expected = DataFrame({"col1": ["café"], "col2": [100]})
    with tm.ensure_clean() as file:
        expected.to_csv(file, index=False, encoding="utf-8")
        result = pd.read_csv(file, encoding="utf-8", memory_map=True)
    tm.assert_frame_equal(result, expected)


def test_bytesio_input():
    """
    BytesIO input is not a file path string, so the bug's condition
    (isinstance(stringify_path(f), str)) is False. BytesIO works fine.
    """
    data = BytesIO("שלום:1234\n562:123".encode("cp1255"))
    result = pd.read_csv(data, sep=":", encoding="cp1255")
    expected = DataFrame([[562, 123]], columns=["שלום", "1234"])
    tm.assert_frame_equal(result, expected)


def test_utf8_bom_bytesio():
    """
    UTF-8 BOM handling with BytesIO input. Not affected by the bug
    because BytesIO is not a file path string.
    """
    bom = "\ufeff"
    data = (bom + "a\n1").encode("utf-8")
    result = pd.read_csv(BytesIO(data), encoding="utf-8")
    expected = DataFrame({"a": [1]})
    tm.assert_frame_equal(result, expected)


def test_python_engine_non_utf8():
    """
    Python engine is not affected by the bug. The bug only affects
    the C engine's binary mode path.
    """
    with tm.ensure_clean() as path:
        with open(path, "wb") as f:
            f.write("name,value\ncafé,100\n".encode("latin-1"))
        result = pd.read_csv(path, encoding="latin-1", engine="python")
        assert result["name"].iloc[0] == "café"


def test_utf8_file_with_non_ascii():
    """
    UTF-8 file with emoji and CJK characters. C engine handles
    UTF-8 natively, so this should pass regardless of the bug.
    """
    with tm.ensure_clean() as path:
        with open(path, "w", encoding="utf-8") as f:
            f.write("text\nHello World 🌍\n你好世界\n")
        result = pd.read_csv(path, encoding="utf-8")
        assert "🌍" in result["text"].iloc[0]
        assert "你好" in result["text"].iloc[1]


def test_file_handle_input():
    """
    File handle opened in text mode is not affected because it's not a
    string path - it's a file-like object.
    """
    with tm.ensure_clean() as path:
        with open(path, "w", encoding="latin-1") as f:
            f.write("name\ncafé\n")
        with open(path, encoding="latin-1") as f:
            result = pd.read_csv(f)
            assert result["name"].iloc[0] == "café"
