"""CRUSADE bleeding score against Table 4 of Subherwal 2009 (publication only)."""
import numpy as np

from cvd_risk import crusade

BASE = dict(hematocrit=45, crcl=150, heart_rate=60, sex="male", heart_failure=0, vascular_disease=0, diabetes=0, sbp=150)
TABLE4 = {  # input: [(value, points)], band edges and one value inside each band
    "hematocrit": [(30.9, 9), (31, 7), (33.9, 7), (34, 3), (36.9, 3), (37, 2), (39.9, 2), (40, 0)],
    "crcl": [(15, 39), (15.1, 35), (30, 35), (31, 28), (60, 28), (61, 17), (90, 17), (91, 7), (120, 7), (121, 0)],
    "heart_rate": [(70, 0), (71, 1), (80, 1), (81, 3), (90, 3), (91, 6), (100, 6), (101, 8), (110, 8), (111, 10),
                   (120, 10), (121, 11)],
    "sbp": [(90, 10), (91, 8), (100, 8), (101, 5), (120, 5), (121, 1), (180, 1), (181, 3), (200, 3), (201, 5)],
    "sex": [("male", 0), ("female", 8)], "heart_failure": [(1, 7)], "vascular_disease": [(1, 6)], "diabetes": [(1, 6)],
}


def test_table4_every_band():
    base = crusade(**BASE)
    assert base == 1  # SBP 121-180 scores 1; every other item 0
    for k, rows in TABLE4.items():
        for v, pts in rows:
            extra = 0 if k == "sbp" else 1
            assert crusade(**{**BASE, k: v}) == pts + extra, (k, v)


def test_table4_range():
    worst = dict(hematocrit=20, crcl=10, heart_rate=130, sex="female", heart_failure=1, vascular_disease=1, diabetes=1, sbp=80)
    assert crusade(**worst) == 96  # the paper says "range 1 to 100 points"; Table 4 sums to at most 96


def test_invalid():
    assert np.isnan(crusade(**{**BASE, "crcl": -1})) and np.isnan(crusade(**{**BASE, "sex": "?"}))
