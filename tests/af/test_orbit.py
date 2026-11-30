"""ORBIT bleeding score (O'Brien 2015) against its printed points and range.

These tests use only the publication.
"""
import itertools

import numpy as np

from cvd_risk import orbit


def test_orbit_table2_points_and_table3_range():
    combos = np.array(list(itertools.product([60, 75], [0, 1], [0, 1], [0, 1], [0, 1])), dtype=float)
    s = orbit(*combos.T)
    expect = (combos[:, 0] >= 75) + 2 * combos[:, 1] + 2 * combos[:, 2] + combos[:, 3] + combos[:, 4]
    assert (s == expect).all()
    assert sorted(set(s)) == list(range(8))  # Table 3 rows 0-7; Table 4 "Risk categories 0-7"


def test_orbit_table2_age_definition():
    assert orbit(74.99, 0, 0, 0, 0) == 0 and orbit(75, 0, 0, 0, 0) == 1  # "older (75 years or older)"


def test_orbit_invalid_inputs():
    assert np.isnan(orbit(-1, 0, 0, 0, 0)) and np.isnan(orbit(80, 2, 0, 0, 0)) and np.isnan(orbit(80, 0, 0, 0, 0.5))
