# This file is part of LensKit.
# Copyright (C) 2018-2023 Boise State University.
# Copyright (C) 2023-2026 Drexel University.
# Licensed under the MIT license, see LICENSE.md for details.
# SPDX-License-Identifier: MIT

from lenskit.diagnostics import lenskit_source_prefix


def test_source_prefix():
    (pfx,) = lenskit_source_prefix()
    assert pfx.endswith("lenskit")


def test_source_prefix_mod():
    (pfx,) = lenskit_source_prefix("testing")
    assert pfx.endswith("testing")


def test_source_prefix_2mods():
    pfx1, pfx2 = lenskit_source_prefix("knn", "basic")
    assert pfx1.endswith("knn")
    assert pfx2.endswith("basic")
