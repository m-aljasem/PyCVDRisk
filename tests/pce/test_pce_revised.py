"""Revised PCE (Yadlowsky 2018, Model Set 2) against the developers' corrected tables ("Updated Tables.docx",
github.com/syadlowsky/revised-pooled-ascvd, commit b9520df).

These tests use only the corrected tables.
"""
import numpy as np

from cvd_risk.pce.revised import pce_revised

# Appendix Table: a nonsmoking black adult aged 55 without diabetes, TC 213 mg/dL, HDL 50 mg/dL, untreated SBP 120.
WORKED = {"female": (-3.447398, 0.030847), "male": (-3.010591, 0.046950)}  # sum of terms, 10-year probability

# Table 2: age, sex, SBP, treated, TC mg/dL, HDL mg/dL, smoker, diabetes, Model Set 2 risk % if white, if black
TABLE2 = [(46, "male", 108, 0, 262, 33, 1, 0, 9.8, 5.7), (68, "male", 115, 0, 196, 40, 0, 0, 11.5, 7.4),
          (43, "female", 111, 0, 281, 80, 1, 0, 2.0, 2.3), (76, "female", 132, 1, 140, 67, 0, 0, 18.2, 13.2),
          (70, "male", 138, 0, 153, 37, 0, 0, 18.7, 12.3), (41, "male", 123, 1, 186, 49, 0, 1, 6.2, 10.9),
          (41, "female", 186, 1, 158, 45, 1, 0, 12.8, 19.2), (41, "male", 133, 1, 186, 64, 0, 1, 5.8, 12.1),
          (53, "female", 147, 0, 179, 56, 0, 1, 9.5, 11.2), (47, "female", 163, 1, 141, 42, 0, 0, 4.3, 6.2)]


def test_appendix_table_worked_examples():
    for sex, (lp, p) in WORKED.items():
        got = float(pce_revised(55, sex, "african_american", 213, 50, 120, 0, 0, 0))
        assert abs(np.log(got / (1 - got)) - lp) < 5e-6 and abs(got - p) < 5e-7, sex


def test_table2_examples():
    for age, sex, sbp, trt, tc, hdl, smk, dm, white, black in TABLE2:
        for race, printed in (("white", white), ("african_american", black)):
            got = 100 * float(pce_revised(age, sex, race, tc, hdl, sbp, trt, smk, dm))
            assert abs(got - printed) <= 0.05 + 1e-9, (age, sex, race, round(got, 3), printed)


def test_invalid_inputs():
    assert np.isnan(pce_revised(39.9, "male", "white", 5, 1.2, 120, 0, 0, 0))
    assert np.isnan(pce_revised(80, "male", "white", 5, 1.2, 120, 0, 0, 0))
    assert np.isnan(pce_revised(50, "male", "other", 5, 1.2, 120, 0, 0, 0))
    assert np.isnan(pce_revised(50, "male", "white", 5, 1.2, 120, 2, 0, 0))
