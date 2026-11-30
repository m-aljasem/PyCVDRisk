"""China ASCVD flowchart against Figure 1 of the 2023 Chinese guideline for lipid management (Li et al. 2023).

The chart is typed here again from the figure, as printed, independently of the arrays in the code.
"""

import itertools

import numpy as np
import pytest

from cvd_risk import china_ascvd_flowchart as flow
from cvd_risk.china_ascvd import LEVELS

L, M, H = "Low risk (<5%)", "Moderate risk (5%-9%)", "High risk (>=10%)"
CHART = {  # (hypertension, printed risk-factor row): [3.1<=TC<4.1, 4.1<=TC<5.2, 5.2<=TC<7.2]
    (0, "0-1"): [L, L, L], (0, "2"): [L, L, M], (0, "3"): [L, M, M],
    (1, "0"): [L, L, L], (1, "1"): [L, M, M], (1, "2"): [M, H, H], (1, "3"): [H, H, H],
}
NAME = {L: "low", M: "moderate", H: "high"}
TC_COL = [(3.1, 4.09), (4.1, 5.19), (5.2, 7.19)]  # both edges of each column
LDL_COL = [(1.8, 2.59), (2.6, 3.39), (3.4, 4.89)]


def profile(n, sex="male"):
    """Age, smoking and HDL-C giving n of the caption's risk factors (smoking, low HDL-C, age 45/55)."""
    old = 45 if sex == "male" else 55
    return [(old - 1, 0, 1.2), (old, 0, 1.2), (old, 1, 1.2), (old, 1, 0.9)][n]


def chart_cell(htn, n, tc, ldl, sex="male"):
    age, smk, hdl = profile(n, sex)
    # age >= 55 keeps every cell out of the lifetime step (moderate and age < 55); it changes no risk-factor count
    # once age is counted (n >= 1); with n = 0 every cell is low, which the lifetime step does not touch
    age = max(age, 55) if n >= 1 else age
    return float(flow(age, sex, tc, ldl, hdl, htn, smk, 0, 0, 120, 70, 22))


@pytest.mark.parametrize("sex", ["male", "female"])
def test_chart_every_cell_at_both_edges(sex):
    for (htn, row), cells in CHART.items():
        for n in ([0, 1] if row == "0-1" else [int(row)]):
            for col, printed in enumerate(cells):
                for tc, ldl in itertools.product(TC_COL[col], LDL_COL[col]):
                    assert LEVELS[int(chart_cell(htn, n, tc, ldl, sex))] == NAME[printed], (htn, n, col, tc, ldl)


def test_chart_column_by_tc_or_ldl():
    # "3.1<=TC<4.1 or 1.8<=LDL-C<2.6": either places the patient in the column; the higher column is used
    assert chart_cell(1, 1, 5.3, 2.0) == chart_cell(1, 1, 3.5, 3.5) == 1  # third column by TC, then by LDL-C
    assert chart_cell(1, 1, 3.5, 2.0) == 0
    assert chart_cell(1, 1, 3.0, 1.5) == 0  # below both lowest ranges: first column


def test_rule_definition_direct_high_risk():
    base = dict(age=40, sex="female", total_chol=4.0, ldl_chol=2.0, hdl_chol=1.5, hypertension=0, smoker=0,
                diabetes=0, ckd=0, sbp=110, dbp=70, bmi=22)
    assert flow(**base) == 0
    assert flow(**{**base, "ldl_chol": 4.9}) == 2 and flow(**{**base, "ldl_chol": 4.89}) == 0
    assert flow(**{**base, "total_chol": 7.2}) == 2
    assert flow(**{**base, "diabetes": 1}) == 2  # diabetic patients (>= 40 years)
    assert np.isnan(flow(**{**base, "diabetes": 1, "age": 39}))  # "see ... diabetes in special populations"
    assert flow(**{**base, "ckd": 1, "age": 30}) == 2


def test_rule_definition_lifetime_step():
    # moderate at 10 years and age < 55: >= 2 of SBP>=160 or DBP>=100, non-HDL-C>=5.2, HDL-C<1.0, BMI>=28,
    # smoking -> high
    base = dict(age=50, sex="male", total_chol=5.0, ldl_chol=3.0, hdl_chol=1.2, hypertension=1, smoker=0,
                diabetes=0, ckd=0, sbp=150, dbp=90, bmi=24)  # hypertension, 1 factor (age), column 2: moderate
    assert flow(**base) == 1
    assert flow(**{**base, "sbp": 160}) == 1  # one lifetime factor
    assert flow(**{**base, "sbp": 160, "bmi": 28}) == 2
    assert flow(**{**base, "dbp": 100, "bmi": 28}) == 2
    assert flow(**{**base, "bmi": 28, "total_chol": 6.4, "hdl_chol": 1.2}) == 2  # non-HDL 5.2
    assert flow(**{**base, "bmi": 28, "total_chol": 6.39, "hdl_chol": 1.2}) == 1
    assert flow(**{**base, "age": 54.9, "sbp": 160, "bmi": 28}) == 2
    assert flow(**{**base, "age": 55, "sbp": 160, "bmi": 28}) == 1  # "age <55 years": not assessed at 55


def test_rule_definition_secondary_prevention():
    # "Ultra-high risk: 2 severe ASCVD events or 1 severe ASCVD event with >= 2 combined high-risk factors";
    # "Very high risk: other ASCVD patients"
    nan = np.nan
    got = flow(60, "male", nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, ascvd=1,
               severe_events=[0, 1, 1, 1, 2, 3, 0], high_risk_factors=[5, 0, 1, 2, 0, 0, 0])
    assert [LEVELS[int(g)] for g in got] == ["very high", "very high", "very high", "ultra-high", "ultra-high",
                                             "ultra-high", "very high"]


def test_invalid_inputs_nan():
    args = [50, "male", 5.0, 3.0, 1.2, 1, 1, 0, 0, 130, 80, 24]
    assert not np.isnan(flow(*args))
    for i, bad in [(0, 17), (1, "x"), (2, np.nan), (4, -1), (5, 2), (11, np.nan)]:
        assert np.isnan(flow(*args[:i], bad, *args[i + 1:])), i
    assert np.isnan(flow(*args, ascvd=1, severe_events=1.5))
    assert np.isnan(flow(*args, ascvd=np.nan))


# ---- the tests above move TC and LDL-C together; these put each alone, and HDL-C, the men's age limit and
# smoking, at their edges.

def test_chart_columns_by_tc_alone_and_ldl_alone():
    # hypertension, 1 risk factor (age): columns read low, moderate, moderate; the other lipid in the first column
    for edges, other, key in ((TC_COL, 2.0, "tc"), (LDL_COL, 3.5, "ldl")):
        got = [chart_cell(1, 1, v, other) if key == "tc" else chart_cell(1, 1, other, v)
               for lo, hi in edges for v in (lo, hi)]
        assert got == [0, 0, 1, 1, 1, 1], key
        below = chart_cell(1, 1, 4.09, other) if key == "tc" else chart_cell(1, 1, other, 2.59)
        assert below == 0
    # no hypertension, 2 risk factors: low, low, moderate - separates the second and third columns
    for edges, other, key in ((TC_COL, 2.0, "tc"), (LDL_COL, 3.5, "ldl")):
        got = [chart_cell(0, 2, v, other) if key == "tc" else chart_cell(0, 2, other, v)
               for lo, hi in edges[1:] for v in (lo, hi)]
        assert got == [0, 0, 1, 1], key


def test_chart_risk_factor_edges():
    # hypertension, middle column, no lifetime factors: 0 risk factors -> low, 1 -> moderate (printed chart)
    def f(age, sex, hdl=1.5, smk=0):
        return float(flow(age, sex, 4.5, 2.8, hdl, 1, smk, 0, 0, 120, 70, 22))
    assert (f(44, "male"), f(45, "male"), f(54, "female"), f(55, "female")) == (0, 1, 0, 1)
    assert (f(40, "male", hdl=1.0), f(40, "male", hdl=0.99), f(40, "male", smk=1)) == (0, 1, 1)


def test_rule_definition_lifetime_smoking_and_low_hdl():
    # moderate (hypertension, 1 risk factor, middle column), age 50 < 55: two lifetime factors -> high
    def f(**k):
        a = dict(age=50, sex="male", total_chol=4.5, ldl_chol=2.8, hdl_chol=1.5, hypertension=1, smoker=0,
                 diabetes=0, ckd=0, sbp=120, dbp=70, bmi=28)  # BMI is one lifetime factor
        return float(flow(**{**a, **k}))
    assert f() == 1
    # smoking or low HDL-C also adds a chart risk factor (row 2, middle column: high) - so test via a woman of 50,
    # who has no age factor: row 1 by smoking alone, moderate; with BMI, two lifetime factors -> high
    assert f(sex="female", smoker=1) == 2 and f(sex="female", smoker=1, bmi=27.9) == 1
    assert f(sex="female", hdl_chol=0.99) == 2 and f(sex="female", hdl_chol=0.99, bmi=27.9) == 1


def test_rule_definition_secondary_codes_and_adult_limit():
    nan = np.nan
    got = flow(60, "male", nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, ascvd=1, severe_events=[2, 0])
    assert list(got) == [4.0, 3.0]
    assert flow(18, "female", 4.0, 2.0, 1.5, 0, 0, 0, 0, 110, 70, 22) == 0
