"""SG-FRS-2023 (Lim et al. 2023 report) against its Equation 2, Table 2 and Appendix A score sheets.

These tests use only the report.
"""
import itertools

import numpy as np

from cvd_risk import sg_frs_2023, sg_frs_2023_points
from cvd_risk.prevent.prevent import MG_PER_MMOL

MG = 1 / MG_PER_MMOL  # mg/dL -> mmol/L


def by_hand(sex, eth, age, tc_mg, hdl_mg, sbp, trt, smk):  # Equation 2 and Table 2, written out again
    la, lt, lh, ls = np.log(age), np.log(tc_mg), np.log(hdl_mg), np.log(sbp)
    t = trt * (sbp > 120)
    if sex == "male":
        lp = (52.01 * (la - 3.89) + 20.01 * (lt - 5.34) - 0.91 * (lh - 3.77) + 1.31 * (ls - 4.86) + 0.24 * (t - 0.12)
              + 12.1 * (smk - 0.34) - 4.61 * (la * lt - 20.81) - 2.84 * (la * smk - 1.29) - 2.93 * (la * la - 15.21))
        s0 = {"chinese": 0.9750, "malay": 0.9593, "indian": 0.9425}[eth]
    else:
        lp = (31.76 * (la - 3.92) + 22.47 * (lt - 5.36) - 1.19 * (lh - 4.01) + 2.55 * (ls - 4.84) + 0.42 * (t - 0.14)
              + 13.08 * (smk - 0.32) - 5.06 * (la * lt - 21.06) - 3.00 * (la * smk - 1.25))
        s0 = {"chinese": 0.9954, "malay": 0.9919, "indian": 0.9885}[eth]
    return 1 - s0 ** np.exp(lp)


def test_equation_2_by_hand():
    for sex, eth, age, tc, hdl, sbp, trt, smk in itertools.product(
            ("male", "female"), ("chinese", "malay", "indian"), (25, 50, 79), (180, 260), (35, 65), (115, 150),
            (0, 1), (0, 1)):
        got = sg_frs_2023(age, sex, eth, tc * MG, hdl * MG, sbp, trt, smk)
        assert abs(got - by_hand(sex, eth, age, tc, hdl, sbp, trt, smk)) < 1e-12


def test_ethnicity_order_follows_table_2_survival():
    for sex in ("male", "female"):
        r = [sg_frs_2023(55, sex, e, 5.5, 1.2, 140, 0, 1) for e in ("chinese", "malay", "indian")]
        assert r[0] < r[1] < r[2]


def test_points_cells_of_tables_a1_and_a3():
    # (sex, age, TC mg/dL, HDL mg/dL, SBP, treated, smoker) -> total, summed from the printed cells
    cases = {("male", 72, 290, 35, 165, 1, 1): 13 - 1 + 1 + 1 + 2 + 3,  # 70-74 12; TC >=280 at 70-79 1; smoker 1
             ("male", 30, 150, 65, 110, 0, 0): -9 + 0 + 0 - 1 + 0,
             ("male", 47, 210, 45, 135, 0, 1): 3 + 5 + 5 + 1 + 1,
             ("female", 37, 250, 55, 145, 1, 1): -3 + 11 + 9 + 0 + 5,
             ("female", 63, 170, 42, 125, 0, 0): 10 + 1 + 0 + 1 + 1,
             ("female", 78, 300, 30, 170, 1, 1): 16 + 2 + 1 + 2 + 6}
    for (sex, age, tc, hdl, sbp, trt, smk), pts in cases.items():
        assert sg_frs_2023_points(age, sex, tc * MG, hdl * MG, sbp, trt, smk) == pts, (sex, age)


def test_points_range_of_tables_a1_and_a3():
    # Summed from the printed cells: men -10 to 21 (ages 45-49 and 55-59), women -8 to 28 (ages 45-49). The
    # points-to-risk sheets stop short at both ends: Table A2 runs from -5 to 20 and Table A4 from 0 to 27.
    grid = np.array(list(itertools.product(range(20, 80), (150, 180, 220, 260, 300), (35, 45, 55, 65),
                                           (110, 125, 135, 150, 170), (0, 1), (0, 1))), dtype=float).T
    a, t, h, s, tr, sm = grid
    for sex, lo, hi in (("male", -10, 21), ("female", -8, 28)):
        p = sg_frs_2023_points(a, sex, t * MG, h * MG, s, tr, sm)
        assert (p.min(), p.max()) == (lo, hi)


def test_invalid_inputs():
    assert np.isnan(sg_frs_2023(19.9, "male", "chinese", 5, 1.2, 120, 0, 0))
    assert np.isnan(sg_frs_2023(80, "male", "chinese", 5, 1.2, 120, 0, 0))
    assert np.isnan(sg_frs_2023(50, "male", "eurasian", 5, 1.2, 120, 0, 0))
    assert np.isnan(sg_frs_2023_points(50, "x", 5, 1.2, 120, 0, 0)) and np.isnan(sg_frs_2023_points(50, "male", 5, 1.2, 120, 2, 0))
