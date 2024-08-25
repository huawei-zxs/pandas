"""
Tests for pivot_table null-value margin bug (bug injection exercise).

These tests verify that when dropna=True (default) and margins=True,
rows with NaN in key columns are correctly excluded from margin totals.
"""
import numpy as np
import pandas as pd


# ============================================================
# FAIL_TO_PASS: Tests that FAIL with the injected bug
# ============================================================

def test_pivot_table_margins_with_nan_key_sum():
    """
    FAIL_TO_PASS: When dropna=True (default) and margins=True,
    rows with NaN in key columns should be excluded from margin totals,
    matching the main table which excludes them via groupby.dropna.
    """
    df = pd.DataFrame({
        'A': ['foo', 'foo', np.nan, 'bar', 'bar'],
        'B': ['one', 'two', 'one', 'one', 'two'],
        'C': [1, 2, 3, 4, 5]
    })
    result = df.pivot_table(
        values='C', index='A', columns='B',
        aggfunc='sum', margins=True
    )

    # Row margins
    assert result.loc['bar', 'All'] == 9.0   # 4 + 5
    assert result.loc['foo', 'All'] == 3.0   # 1 + 2

    # Column margins: should NOT include the NaN-key row (A=NaN, B=one, C=3)
    assert result.loc['All', 'one'] == 5.0   # bar(4) + foo(1) = 5, NOT 8
    assert result.loc['All', 'two'] == 7.0   # bar(5) + foo(2) = 7

    # Grand total
    assert result.loc['All', 'All'] == 12.0  # 5 + 7 = 12, NOT 15


def test_pivot_table_margins_with_nan_key_mean():
    """
    FAIL_TO_PASS: Same scenario with aggfunc='mean'.
    The NaN-key row should not affect the margin mean.
    """
    df = pd.DataFrame({
        'A': ['foo', 'foo', np.nan, 'bar', 'bar'],
        'B': ['one', 'two', 'one', 'one', 'two'],
        'C': [10, 20, 100, 40, 50]
    })
    result = df.pivot_table(
        values='C', index='A', columns='B',
        aggfunc='mean', margins=True
    )

    # Column margins: should exclude NaN-key row
    assert result.loc['All', 'one'] == 25.0   # mean(40, 10) = 25


def test_pivot_table_margins_with_nan_key_multiple_rows():
    """
    FAIL_TO_PASS: Multiple NaN-key rows should all be excluded from margins.
    """
    df = pd.DataFrame({
        'A': ['foo', np.nan, np.nan, 'bar', 'bar'],
        'B': ['one', 'one', 'two', 'one', 'two'],
        'C': [1, 10, 20, 4, 5]
    })
    result = df.pivot_table(
        values='C', index='A', columns='B',
        aggfunc='sum', margins=True
    )

    # Margins should only count bar and foo
    assert result.loc['All', 'one'] == 5.0   # 4 + 1 = 5
    assert result.loc['All', 'two'] == 5.0   # 5 + 0 = 5
    assert result.loc['All', 'All'] == 10.0  # 5 + 5 = 10


# ============================================================
# PASS_TO_PASS: Tests that should PASS with or without the bug
# ============================================================

def test_pivot_table_margins_no_nan():
    """
    PASS_TO_PASS: Standard pivot_table with margins but NO NaN in data.
    Unaffected by the bug since no NaN rows exist.
    """
    df = pd.DataFrame({
        'A': ['foo', 'foo', 'foo', 'foo', 'foo', 'bar', 'bar', 'bar', 'bar'],
        'B': ['one', 'one', 'one', 'two', 'two', 'one', 'one', 'two', 'two'],
        'C': ['small', 'large', 'large', 'small', 'small',
              'large', 'small', 'small', 'large'],
        'D': [1, 2, 2, 3, 3, 4, 5, 6, 7],
    })

    result = df.pivot_table(
        values='D', index=['A', 'B'], columns='C',
        margins=True, aggfunc='mean'
    )

    assert result.loc[('bar', 'one'), 'All'] == 4.5
    assert result.loc[('bar', 'two'), 'All'] == 6.5
    assert result.loc[('All', ''), 'large'] == 3.75
    assert result.loc[('All', ''), 'small'] == 3.6


def test_pivot_table_no_margins():
    """
    PASS_TO_PASS: pivot_table without margins is unaffected.
    """
    df = pd.DataFrame({
        'A': ['foo', 'foo', np.nan, 'bar', 'bar'],
        'B': ['one', 'two', 'one', 'one', 'two'],
        'C': [1, 2, 3, 4, 5]
    })
    result = df.pivot_table(
        values='C', index='A', columns='B', aggfunc='sum'
    )

    assert result.loc['bar', 'one'] == 4.0
    assert result.loc['foo', 'two'] == 2.0
    assert len(result) == 2  # only 'bar' and 'foo'


def test_pivot_table_dropna_false_margins():
    """
    PASS_TO_PASS: dropna=False with margins is unaffected by the bug
    since the bug only affects the dropna=True filtering path.
    """
    df = pd.DataFrame({
        'A': ['foo', 'foo', np.nan, 'bar', 'bar'],
        'B': ['one', 'two', 'one', 'one', 'two'],
        'C': [1, 2, 3, 4, 5]
    })
    result = df.pivot_table(
        values='C', index='A', columns='B',
        aggfunc='sum', margins=True, dropna=False
    )

    # With dropna=False, NaN group is included
    assert result.loc[np.nan, 'one'] == 3.0
    assert result.loc['All', 'one'] == 8.0   # 4 + 1 + 3
    assert result.loc['All', 'two'] == 7.0   # 5 + 2
    assert result.loc['All', 'All'] == 15.0


def test_pivot_table_margins_all_nan_rows():
    """
    PASS_TO_PASS: Rows where ALL columns are NaN should still be
    excluded by .any(axis=1) filtering.
    """
    df = pd.DataFrame({
        'A': [np.nan, 'foo', 'bar'],
        'B': [np.nan, 'one', 'one'],
        'C': [np.nan, 2, 4]
    })
    result = df.pivot_table(
        values='C', index='A', columns='B',
        aggfunc='sum', margins=True
    )

    assert result.loc['bar', 'one'] == 4.0
    assert result.loc['foo', 'one'] == 2.0
    assert result.loc['All', 'one'] == 6.0  # 4 + 2
