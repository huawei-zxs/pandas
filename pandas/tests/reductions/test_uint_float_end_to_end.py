"""
End-to-end tests for the unsigned int + float promotion bug.

Demonstrates the user-facing impact: Series.reindex and DataFrame.unstack
with float fill_value on unsigned integer Series/DataFrame should promote
to float64, not silently truncate.
"""

import numpy as np
import pandas as pd
import pytest


class TestReindexUnsignedIntWithFloat:
    """reindex with float fill_value on unsigned int Series should promote to float64."""

    @pytest.mark.parametrize("dtype_str", ["uint8", "uint16", "uint32", "uint64"])
    def test_reindex_promotes_to_float(self, dtype_str):
        s = pd.Series([10, 20, 30], index=[0, 1, 2], dtype=dtype_str)
        result = s.reindex([0, 1, 2, 3, 4], fill_value=1.5)

        assert result.dtype == np.dtype("float64"), (
            f"reindex with float fill_value on {dtype_str} Series "
            f"returned dtype={result.dtype}, expected float64"
        )
        # Fill values should be 1.5 (float), not truncated to 1
        assert result.iloc[3] == 1.5, (
            f"reindex fill_value 1.5 was truncated to {result.iloc[3]} "
            f"for {dtype_str} Series"
        )
        assert result.iloc[4] == 1.5, (
            f"reindex fill_value 1.5 was truncated to {result.iloc[4]} "
            f"for {dtype_str} Series"
        )

    @pytest.mark.parametrize("dtype_str", ["uint8", "uint16", "uint32", "uint64"])
    def test_reindex_promotes_with_numpy_float(self, dtype_str):
        s = pd.Series([10, 20, 30], index=[0, 1, 2], dtype=dtype_str)
        result = s.reindex([0, 1, 2, 3], fill_value=np.float64(2.7))

        assert result.dtype == np.dtype("float64"), (
            f"reindex with numpy float fill_value on {dtype_str} Series "
            f"returned dtype={result.dtype}, expected float64"
        )
        assert result.iloc[3] == 2.7, (
            f"reindex fill_value 2.7 was truncated to {result.iloc[3]} "
            f"for {dtype_str} Series"
        )


class TestUnstackUnsignedIntWithFloat:
    """unstack with float fill_value on unsigned int DataFrame should promote to float64."""

    @pytest.mark.parametrize("dtype_str", ["uint8", "uint16", "uint32", "uint64"])
    def test_unstack_promotes_to_float(self, dtype_str):
        idx = pd.MultiIndex.from_tuples([(0, "a"), (0, "b"), (1, "a")])
        df = pd.DataFrame(
            {"val": [1, 2, 3]},
            index=idx,
            dtype=dtype_str,
        )
        result = df.unstack(fill_value=1.5)

        assert result.dtypes.iloc[0] == np.dtype("float64"), (
            f"unstack with float fill_value on {dtype_str} DataFrame "
            f"returned dtype={result.dtypes.iloc[0]}, expected float64"
        )
        # Position (1, 'b') is NaN in original -> should be filled with 1.5
        assert result.iloc[1, 1] == 1.5, (
            f"unstack fill_value 1.5 was truncated to {result.iloc[1, 1]} "
            f"for {dtype_str} DataFrame"
        )
