# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""An old SlangPy on a Mac must stop the alignment, not give wrong results."""

import pytest

from engine.sfm.precision import check_slang


@pytest.mark.parametrize("tag", ["2026.12", "v2026.23.1", "2025.40"])
def test_an_old_slang_is_refused(tag):
    with pytest.raises(RuntimeError, match="2026.24 or later"):
        check_slang(tag)


@pytest.mark.parametrize("tag", ["2026.24", "2026.24-3-gabcdef", "2026.100", "2027.1", "unknown"])
def test_a_new_or_unknown_slang_is_accepted(tag):
    check_slang(tag)
