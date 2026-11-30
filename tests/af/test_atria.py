"""ATRIA bleeding score (Fang 2011) against its printed table and range.

These tests use only the publication.
"""
import itertools

import numpy as np

from cvd_risk import atria_bleeding


def test_atria_bleeding_table3_points_and_range():
    combos = np.array(list(itertools.product([60, 75], [0, 1], [0, 1], [0, 1], [0, 1])), dtype=float)
    s = atria_bleeding(*combos.T)
    expect = 2 * (combos[:, 0] >= 75) + 3 * combos[:, 1] + 3 * combos[:, 2] + combos[:, 3] + combos[:, 4]
    assert (s == expect).all() and s.min() == 0 and s.max() == 10  # "possible range of 0 - 10 points"
    assert atria_bleeding(74.99, 0, 0, 0, 0) == 0 and atria_bleeding(75, 0, 0, 0, 0) == 2


def test_atria_invalid_inputs():
    assert np.isnan(atria_bleeding(-1, 0, 0, 0, 0)) and np.isnan(atria_bleeding(70, 0.5, 0, 0, 0))
