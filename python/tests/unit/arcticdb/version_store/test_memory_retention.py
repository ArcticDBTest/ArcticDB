"""
Copyright 2026 Man Group Operations Limited

Use of this software is governed by the Business Source License 1.1 included in the file licenses/BSL.txt.

As of the Change Date specified in that file, in accordance with the Business Source License, use of this software will be governed by the Apache License, version 2.0.
"""

import numpy as np
import pandas as pd
import pytest


def test_date_range_read_does_not_retain_full_segment(lmdb_version_store_big_map):
    """Reading a small date_range should not retain the full segment in memory.

    Regression test for GitHub issue #2348: when reading a small date_range slice from a
    large DataFrame, the returned arrays should not be views into much larger parent
    buffers, which would prevent the parent from being garbage collected.
    """
    lib = lmdb_version_store_big_map
    n_rows = 100_000
    n_cols = 50
    dates = pd.date_range("2020-01-01", periods=n_rows, freq="min")
    df = pd.DataFrame(
        np.random.randn(n_rows, n_cols),
        columns=[f"col_{i}" for i in range(n_cols)],
        index=dates,
    )
    lib.write("large_sym", df)

    small_df = lib.read(
        "large_sym",
        date_range=(pd.Timestamp("2020-01-01 01:00"), pd.Timestamp("2020-01-01 01:05")),
    ).data

    assert len(small_df) < n_rows

    # After the fix, each column's backing buffer should be proportional to the
    # returned DataFrame size, not to the full segment size.  Pandas internally
    # consolidates columns into 2D blocks, so an individual column's .base may be
    # as large as (n_returned_rows * n_cols * itemsize).  We tolerate that, but
    # the base must NOT be close to the original segment size.
    max_acceptable = len(small_df) * n_cols * 8 * 2  # generous upper bound
    segment_element_bytes = n_rows * 8  # single-column segment size

    for col in small_df.columns:
        arr = small_df[col].values
        if hasattr(arr, "base") and arr.base is not None:
            assert arr.base.nbytes < segment_element_bytes, (
                f"Column {col}: array ({arr.nbytes} bytes) references a buffer of "
                f"{arr.base.nbytes} bytes, close to the full segment size "
                f"({segment_element_bytes} bytes) — the large parent was not released"
            )

    idx_vals = small_df.index.values
    if hasattr(idx_vals, "base") and idx_vals.base is not None:
        assert idx_vals.base.nbytes < segment_element_bytes, (
            f"Index: array ({idx_vals.nbytes} bytes) references a buffer of "
            f"{idx_vals.base.nbytes} bytes, close to the full segment size "
            f"({segment_element_bytes} bytes) — the large parent was not released"
        )
