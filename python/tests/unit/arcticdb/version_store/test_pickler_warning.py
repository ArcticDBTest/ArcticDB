"""
Copyright 2026 Man Group Operations Limited

Use of this software is governed by the Business Source License 1.1 included in the file licenses/BSL.txt.

As of the Change Date specified in that file, in accordance with the Business Source License, use of this software will be governed by the Apache License, version 2.0.
"""

from arcticdb.version_store._normalization import Pickler


def test_pickler_write_warns_about_data_not_metadata(capfd):
    Pickler.write(float)
    captured = capfd.readouterr()
    assert "Pickling data" in captured.err
    assert "Pickling metadata" not in captured.err
