"""Revised Pooled Cohort Equations (Yadlowsky et al. 2018, "Model Set 2"): 10-year risk of a first ASCVD event,
black and white adults aged 40-79, by sex.

As printed in the developers' correction, "Updated Tables.docx" in github.com/syadlowsky/revised-pooled-ascvd
(commit b9520df; licensed CC BY-NC-SA 4.0 by its README), Appendix Table "Example Calculation for Model Set 2". The
README says that a coding bug made Table 2, the Appendix Table and Figure 4 of the published paper (Ann Intern Med
2018;169:20-9) inaccurate; the published supplement was not read. The model is logistic:
p = 1 / (1 + exp(-sum of terms)), with the cholesterol ratio in mg/dL over mg/dL, so it is the same in mmol/L.

The men's model has no "age if black" term (the table has no such row). The table gives no input ranges; ages are
limited to 40-79, the PCE's range and that of the examples in Table 2. Race "other" is not modelled: NaN.
"""

from __future__ import annotations

import numpy as np

from cvd_risk._inputs import as_bool, as_category, as_float, as_sex

SOURCE = ("Yadlowsky S et al. Ann Intern Med 2018;169:20-9, as corrected by the developers: Updated Tables.docx, "
          "Appendix Table (github.com/syadlowsky/revised-pooled-ascvd, commit b9520df)")
RACES = ("white", "african_american")
TERMS = ("intercept", "age", "black", "sbp_sq", "sbp", "bp_treated", "diabetes", "smoker", "ratio", "age_black",
         "sbp_treated", "sbp_black", "black_treated", "age_sbp", "black_diabetes", "black_smoker", "ratio_black",
         "sbp_black_treated", "age_sbp_black")
# Appendix Table, in its row order
COEF = {
    "female": dict(zip(TERMS, (-11.938468, 0.106501, 0.119399, 0.000056, 0.017666, 0.731678, 0.943970, 1.009790,
                               0.151318, -0.008580, -0.003647, 0.006208, 0.152968, -0.000153, 0.115232, -0.092231,
                               0.070498, -0.000173, -0.000094))),
    "male": dict(zip(TERMS, (-11.219734, 0.064200, 0.315986, -0.000061, 0.038950, 2.055533, 0.842209, 0.895589,
                             0.193307, 0.0, -0.014207, 0.011609, -0.119460, 0.000025, -0.077214, -0.226771,
                             -0.117749, 0.004190, -0.000199))),
}
AGE_RANGE = (40, 80)


def pce_revised(age, sex, race, total_chol, hdl_chol, sbp, bp_treated, smoker, diabetes) -> np.ndarray:
    """Revised PCE 10-year ASCVD risk (fraction). Cholesterol in mmol/L or mg/dL (only the ratio enters), sbp in
    mmHg; race white or african_american; flags 0/1. NaN outside ages 40-79 or for another race."""
    a, sx, rc, tc, hdl, bp, trt, sm, dm = np.broadcast_arrays(
        as_float(age), as_sex(sex), as_category(race, RACES), as_float(total_chol), as_float(hdl_chol),
        as_float(sbp), as_bool(bp_treated), as_bool(smoker), as_bool(diabetes))
    lo, hi = AGE_RANGE
    ok = (a >= lo) & (a < hi) & (sx >= 0) & (rc >= 0) & (tc > 0) & (hdl > 0) & (bp > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        b, ratio = 1.0 * (rc == 1), tc / hdl
        x = dict(intercept=1.0, age=a, black=b, sbp_sq=bp * bp, sbp=bp, bp_treated=trt, diabetes=dm, smoker=sm,
                 ratio=ratio, age_black=a * b, sbp_treated=bp * trt, sbp_black=bp * b, black_treated=b * trt,
                 age_sbp=a * bp, black_diabetes=b * dm, black_smoker=b * sm, ratio_black=ratio * b,
                 sbp_black_treated=bp * b * trt, age_sbp_black=a * bp * b)
        risk = np.full(a.shape, np.nan)
        for s, name in ((0, "female"), (1, "male")):
            lp = sum(c * x[t] for t, c in COEF[name].items())
            risk = np.where(ok & (sx == s), 1 / (1 + np.exp(-lp)), risk)
    return risk
