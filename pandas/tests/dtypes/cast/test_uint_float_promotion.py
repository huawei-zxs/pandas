"""
Test that maybe_promote correctly promotes unsigned integer dtypes
when the fill_value is a float.

This test detects a bug where np.integer was incorrectly changed to
np.signedinteger in _maybe_promote's float fill_value handling,
causing unsigned integer dtypes (uint8, uint16, uint32, uint64) to
NOT be promoted to float64 when the fill_value is a float.
"""

import numpy as np
import pytest

from pandas.core.dtypes.cast import maybe_promote


@pytest.mark.parametrize(
    "dtype_str",
    ["uint8", "uint16", "uint32", "uint64"],
)
def test_maybe_promote_unsigned_int_with_float(dtype_str):
    """unsigned int + float fill_value should promote to float64."""
    dtype = np.dtype(dtype_str)
    fill_value = np.float64(3.5)

    result_dtype, result_fill_value = maybe_promote(dtype, fill_value)

    assert result_dtype == np.dtype("float64"), (
        f"maybe_promote({dtype_str}, 3.5) returned dtype={result_dtype}, "
        f"expected float64. Unsigned integer dtypes must be promoted to float64 "
        f"when the fill value is a float."
    )
    assert result_fill_value == 3.5, (
        f"maybe_promote({dtype_str}, 3.5) returned fill_value={result_fill_value}, "
        f"expected 3.5. The float fill value must not be truncated."
    )


@pytest.mark.parametrize(
    "dtype_str",
    ["uint8", "uint16", "uint32", "uint64"],
)
def test_maybe_promote_unsigned_int_with_float_scalar(dtype_str):
    """unsigned int + Python float fill_value should promote to float64."""
    dtype = np.dtype(dtype_str)
    fill_value = 3.5

    result_dtype, result_fill_value = maybe_promote(dtype, fill_value)

    assert result_dtype == np.dtype("float64"), (
        f"maybe_promote({dtype_str}, 3.5) returned dtype={result_dtype}, "
        f"expected float64."
    )
    assert result_fill_value == 3.5, (
        f"maybe_promote({dtype_str}, 3.5) returned fill_value={result_fill_value}, "
        f"expected 3.5. The float fill value must not be truncated."
    )


@pytest.mark.parametrize(
    "dtype_str",
    ["int8", "int16", "int32", "int64"],
)
def test_maybe_promote_signed_int_with_float_still_works(dtype_str):
    """signed int + float fill_value should still promote to float64."""
    dtype = np.dtype(dtype_str)
    fill_value = np.float64(3.5)

    result_dtype, result_fill_value = maybe_promote(dtype, fill_value)

    assert result_dtype == np.dtype("float64"), (
        f"maybe_promote({dtype_str}, 3.5) returned dtype={result_dtype}, "
        f"expected float64."
    )
    assert result_fill_value == 3.5, (
        f"maybe_promote({dtype_str}, 3.5) returned fill_value={result_fill_value}, "
        f"expected 3.5."
    )
