"""ATRIA bleeding (Fang 2011) and stroke (Singer 2013) scores against their printed tables and ranges.

These tests use only the publications.
"""
import itertools

import numpy as np

from cvd_risk import atria_bleeding, atria_stroke


def test_atria_bleeding_table3_points_and_range():
    combos = np.array(list(itertools.product([60, 75], [0, 1], [0, 1], [0, 1], [0, 1])), dtype=float)
    s = atria_bleeding(*combos.T)
    expect = 2 * (combos[:, 0] >= 75) + 3 * combos[:, 1] + 3 * combos[:, 2] + combos[:, 3] + combos[:, 4]
    assert (s == expect).all() and s.min() == 0 and s.max() == 10  # "possible range of 0 - 10 points"
    assert atria_bleeding(74.99, 0, 0, 0, 0) == 0 and atria_bleeding(75, 0, 0, 0, 0) == 2


def test_atria_stroke_table3_age_points_and_ranges():
    table3 = {60: (0, 8), 65: (3, 7), 74: (3, 7), 75: (5, 7), 84: (5, 7), 85: (6, 9)}  # without, with prior stroke
    for age, pts in table3.items():
        for ps in (0, 1):
            assert atria_stroke(age, "male", ps, 0, 0, 0, 0, 0) == pts[ps]
    flags = list(itertools.product([0, 1], repeat=5))
    for ps, (lo, hi) in ((0, (0, 12)), (1, (7, 15))):  # Table 3 footnote
        s = [atria_stroke(a, sx, ps, *f) for a in (60, 70, 80, 90) for sx in ("male", "female") for f in flags]
        assert (min(s), max(s)) == (lo, hi)


def test_atria_invalid_inputs():
    assert np.isnan(atria_stroke(70, "x", 0, 0, 0, 0, 0, 0)) and np.isnan(atria_stroke(70, "male", 2, 0, 0, 0, 0, 0))
    assert np.isnan(atria_bleeding(-1, 0, 0, 0, 0)) and np.isnan(atria_bleeding(70, 0.5, 0, 0, 0))
