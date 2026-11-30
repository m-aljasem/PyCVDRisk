"""China ASCVD overall risk assessment flowchart (2023 Chinese guideline for lipid management).

Li JJ et al. Front Pharmacol 2023;14:1190934, doi:10.3389/fphar.2023.1190934, Figure 1 and its caption, and
section 5 of the text (the guideline recommends this flowchart). Returns a float code per row, LEVELS[code]:
0 low (<5% in 10 years), 1 moderate (5-9%), 2 high (>=10%, a direct criterion, or high risk for the rest of
life), 3 very high, 4 ultra-high; NaN where an input is missing or invalid, or the flowchart gives no category
(diabetes under 40 years: "see the section on diabetes in special populations").

Units: cholesterol mmol/L, blood pressure mmHg, BMI kg/m^2. Non-HDL-C = total - HDL cholesterol.

Readings of the figure (reference/china_ascvd/REPORT.md, findings):
- a cholesterol column is entered if TC or LDL-C is in its range ("3.1<=TC<4.1 or 1.8<=LDL-C<2.6"); when the two
  fall in different columns, the higher column is used; values below both lowest ranges use the first column;
- the risk factors counted in the chart (caption, "*Risk factors included smoking, low HDL-C, and age"): smoking,
  HDL-C < 1.0 mmol/L (the figure's threshold for low HDL-C in the lifetime step) and age >= 45 (men) or >= 55
  (women);
- secondary prevention: the caller counts the severe ASCVD events and the high-risk factors listed in the
  figure (the figure prints the first factor as "LDL-C <= 1.8 mmol/L, recurrence of severe ASCVD events").
"""

from __future__ import annotations

import numpy as np

from cvd_risk._inputs import as_bool, as_float, as_sex

LEVELS = ("low", "moderate", "high", "very high", "ultra-high")

# Figure 1, 10-year risk chart: rows = number of risk factors (0, 1, 2, 3), columns = cholesterol stratum.
NO_HYPERTENSION = np.array([[0, 0, 0], [0, 0, 0], [0, 0, 1], [0, 1, 1]])  # printed rows "0-1", 2, 3
HYPERTENSION = np.array([[0, 0, 0], [0, 1, 1], [1, 2, 2], [2, 2, 2]])
TC_EDGES, LDL_EDGES = (4.1, 5.2), (2.6, 3.4)  # upper edges of the first two columns
DIRECT_LDL, DIRECT_TC = 4.9, 7.2  # "LDL-C >= 4.9 mmol/L or TC >= 7.2 mmol/L": high directly
DIABETES_AGE = 40  # "Diabetic patients (>= 40 years)": high directly
LOW_HDL = 1.0
FACTOR_AGE = {1: 45, 0: 55}  # men, women
LIFETIME_AGE = 55  # "Those at moderate risk ... and age <55 years were assessed for remaining risks"
LIFETIME = {"sbp": 160, "dbp": 100, "non_hdl": 5.2, "bmi": 28}  # plus HDL-C < 1.0 and smoking; >= 2 of 5: high


def china_ascvd_flowchart(age, sex, total_chol, ldl_chol, hdl_chol, hypertension, smoker, diabetes, ckd,
                          sbp, dbp, bmi, ascvd=False, severe_events=0, high_risk_factors=0) -> np.ndarray:
    """Risk level (code into LEVELS) by the flowchart of Figure 1.

    ascvd: established ASCVD (secondary prevention): ultra-high with >= 2 severe ASCVD events, or 1 with >= 2 of
    the figure's high-risk factors (counted by the caller); otherwise very high. The primary-prevention inputs are
    then not used. ckd: chronic kidney disease stage 3-5.
    """
    a, s, tc, ldl, hdl = as_float(age), as_sex(sex), as_float(total_chol), as_float(ldl_chol), as_float(hdl_chol)
    htn, smk, dm, kd = as_bool(hypertension), as_bool(smoker), as_bool(diabetes), as_bool(ckd)
    sb, db, bm = as_float(sbp), as_float(dbp), as_float(bmi)
    cv, ev, hr = as_bool(ascvd), as_float(severe_events), as_float(high_risk_factors)
    a, s, tc, ldl, hdl, htn, smk, dm, kd, sb, db, bm, cv, ev, hr = np.broadcast_arrays(
        a, s, tc, ldl, hdl, htn, smk, dm, kd, sb, db, bm, cv, ev, hr)

    ev_ok = (ev >= 0) & (ev == np.trunc(ev)) & (hr >= 0) & (hr == np.trunc(hr))
    secondary = np.where(ev_ok, np.where((ev >= 2) | ((ev == 1) & (hr >= 2)), 4.0, 3.0), np.nan)

    ok = ((a >= 18) & (s >= 0) & (tc > 0) & (ldl > 0) & (hdl > 0) & (sb > 0) & (db > 0) & (bm > 0)
          & ~np.isnan(htn) & ~np.isnan(smk) & ~np.isnan(dm) & ~np.isnan(kd))
    direct = (ldl >= DIRECT_LDL) | (tc >= DIRECT_TC) | ((dm == 1) & (a >= DIABETES_AGE)) | (kd == 1)
    col = np.maximum(np.searchsorted(TC_EDGES, np.nan_to_num(tc), side="right"),
                     np.searchsorted(LDL_EDGES, np.nan_to_num(ldl), side="right"))
    si = np.where(s >= 0, s, 0).astype(int)
    n = (smk == 1).astype(int) + (hdl < LOW_HDL) + (a >= np.where(si == 1, FACTOR_AGE[1], FACTOR_AGE[0]))
    ten = np.where(htn == 1, HYPERTENSION[n, col], NO_HYPERTENSION[n, col]).astype(float)
    life = (((sb >= LIFETIME["sbp"]) | (db >= LIFETIME["dbp"])).astype(int) + (tc - hdl >= LIFETIME["non_hdl"])
            + (hdl < LOW_HDL) + (bm >= LIFETIME["bmi"]) + (smk == 1))
    ten = np.where((ten == 1) & (a < LIFETIME_AGE) & (life >= 2), 2.0, ten)
    primary = np.where(direct, 2.0, np.where(dm == 1, np.nan, ten))  # diabetes under 40: not covered
    primary = np.where(ok, primary, np.nan)

    return np.where(np.isnan(cv), np.nan, np.where(cv == 1, secondary, primary))
