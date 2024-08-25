"""
Test to expose the NaN counting bug in _get_counts_nanvar.

Bug: When count == ddof (with count >= 2), the scalar branch of
_get_counts_nanvar fails to null-out count and d, causing var()/std()
to return inf instead of NaN.

This test is designed to FAIL with the current buggy code and PASS after the fix.
"""
import numpy as np
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)

from pandas.core import nanops


def assert_nan_or_check(val, expected_is_nan, msg=""):
    """Helper: check if val is NaN when expected, or finite when not."""
    if expected_is_nan:
        assert np.isnan(val), f"{msg}: expected NaN but got {val}"
    else:
        assert not np.isnan(val), f"{msg}: expected finite but got NaN"


def test_get_counts_nanvar_scalar_ddof_equals_count():
    """Core bug: scalar path with count == ddof should return NaN for both."""
    # When count == ddof, variance is undefined (not enough data).
    # Both count and d should be set to NaN.
    # With the bug (count < ddof), the condition fails and values are NOT nulled.

    # Case 1: ddof=2, 2 non-null values -> count == ddof
    values = np.array([1.0, 2.0])
    count, d = nanops._get_counts_nanvar(values.shape, None, axis=None, ddof=2)
    assert np.isnan(count), f"BUG: count should be NaN when count==ddof, got {count}"
    assert np.isnan(d), f"BUG: d should be NaN when count==ddof, got {d}"

    # Case 2: ddof=3, 3 non-null values -> count == ddof
    values = np.array([1.0, 2.0, 3.0])
    count, d = nanops._get_counts_nanvar(values.shape, None, axis=None, ddof=3)
    assert np.isnan(count), f"BUG: count should be NaN when count==ddof, got {count}"
    assert np.isnan(d), f"BUG: d should be NaN when count==ddof, got {d}"

    print("  PASS: count==ddof correctly returns NaN")


def test_get_counts_nanvar_scalar_normal():
    """Normal cases where count > ddof should work fine."""
    # ddof=1, 2 values -> count > ddof -> normal
    values = np.array([1.0, 2.0])
    count, d = nanops._get_counts_nanvar(values.shape, None, axis=None, ddof=1)
    assert count == 2.0, f"count should be 2.0, got {count}"
    assert d == 1.0, f"d should be 1.0, got {d}"

    # ddof=0, 1 value -> count > ddof -> normal
    values = np.array([5.0])
    count, d = nanops._get_counts_nanvar(values.shape, None, axis=None, ddof=0)
    assert count == 1.0, f"count should be 1.0, got {count}"
    assert d == 1.0, f"d should be 1.0, got {d}"

    print("  PASS: count > ddof works correctly")


def test_get_counts_nanvar_scalar_count_lt_ddof():
    """Cases where count < ddof should return NaN (this works with bug too)."""
    # ddof=2, 1 value -> count < ddof
    values = np.array([5.0])
    count, d = nanops._get_counts_nanvar(values.shape, None, axis=None, ddof=2)
    assert np.isnan(count), f"count should be NaN when count<ddof, got {count}"
    assert np.isnan(d), f"d should be NaN when count<ddof, got {d}"
    print("  PASS: count < ddof correctly returns NaN")


def test_nanvar_ddof_equals_count():
    """Full pipeline: nanvar with ddof=2 and count==ddof should return NaN."""
    # Two non-identical values, ddof=2, no NaN in data
    # This should return NaN (not enough degrees of freedom)
    # With bug: returns inf
    values = np.array([5.0, 10.0])
    result = nanops.nanvar(values, ddof=2)
    assert np.isnan(result), (
        f"BUG: nanvar([5,10], ddof=2) should be NaN (not enough data), got {result}"
    )
    print("  PASS: nanvar correctly returns NaN when count==ddof")


def test_nanstd_ddof_equals_count():
    """Full pipeline: nanstd with ddof=2 and count==ddof should return NaN."""
    values = np.array([5.0, 10.0])
    result = nanops.nanstd(values, ddof=2)
    assert np.isnan(result), (
        f"BUG: nanstd([5,10], ddof=2) should be NaN, got {result}"
    )
    print("  PASS: nanstd correctly returns NaN when count==ddof")


def test_nanvar_ddof_equals_count_with_nan():
    """nanvar with NaN values, ddof=2, count==ddof should return NaN."""
    # 3 values, one NaN -> 2 non-null values, ddof=2 -> count==ddof
    values = np.array([5.0, 10.0, np.nan])
    result = nanops.nanvar(values, ddof=2, skipna=True)
    assert np.isnan(result), (
        f"BUG: nanvar([5,10,NaN], ddof=2) should be NaN, got {result}"
    )
    print("  PASS: nanvar with NaN correctly returns NaN when count==ddof")


def test_nanvar_ddof_equals_count_array_path():
    """Array path: 2D array where some columns have count==ddof."""
    # 2x2 array: each column has 2 values
    # ddof=2 -> count==ddof for all columns
    values = np.array([[5.0, 10.0], [8.0, 12.0]])
    # axis=0 reduces columns: each column has 2 values
    result = nanops.nanvar(values, axis=0, ddof=2)
    assert np.all(np.isnan(result)), (
        f"BUG: nanvar(2x2, axis=0, ddof=2) should all be NaN, got {result}"
    )
    print("  PASS: array path correctly returns NaN when count==ddof")


if __name__ == "__main__":
    print("Running NaN edge-case tests for _get_counts_nanvar...")
    print()

    tests = [
        test_get_counts_nanvar_scalar_ddof_equals_count,
        test_get_counts_nanvar_scalar_normal,
        test_get_counts_nanvar_scalar_count_lt_ddof,
        test_nanvar_ddof_equals_count,
        test_nanstd_ddof_equals_count,
        test_nanvar_ddof_equals_count_with_nan,
        test_nanvar_ddof_equals_count_array_path,
    ]

    failed = 0
    for test in tests:
        try:
            test()
        except AssertionError as e:
            print(f"  FAIL: {e}")
            failed += 1

    print()
    if failed == 0:
        print("ALL TESTS PASSED")
    else:
        print(f"{failed} TEST(S) FAILED")
