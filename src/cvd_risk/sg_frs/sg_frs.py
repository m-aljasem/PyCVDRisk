"""SG-FRS-2023: the recalibrated Singapore-modified Framingham risk score (10-year CHD risk, adults aged 20-79
without diabetes or CVD), Chinese, Malay and Indian, men and women.

As printed in Lim C, Hilal S, Ma S, Sim X, Tai ES, Teo YY, van Dam R. Recalibrated Singapore-modified Framingham
Risk Score 2023 (SG-FRS-2023). Report, National University of Singapore and Ministry of Health, last updated
13 Oct 2023 (the ACE Clinical Guidance on lipid management, 15 Dec 2023, points to it):
- sg_frs_2023: Equation 2, risk = 1 - S0 ** exp(sum(beta * (x - mean))), with the coefficients and means of
  Table 2 (from the Framingham-based NCEP ATP III model, printed to 2 decimals) and the recalibrated 10-year
  survival of Table 2 (MEC1, 4 decimals). The report recommends the equation "for a more precise estimation".
- sg_frs_2023_points: the score sheets of Appendix A, Tables A1 (men) and A3 (women), which the ACE resource
  repeats (with its note that a male smoker aged 70-79 gets 1 point, as Table A1 already prints).

The report does not give the units of the means. ln(TC) 5.34 and ln(HDL) 3.77 are mg/dL values (208 and 43 mg/dL),
so cholesterol is taken in mmol/L and converted with the package's factor. Table 2's "Hypertension treatment if
SBP>120" is read as treated x (SBP > 120). The point sheets give cholesterol bands in mmol/L with gaps (5.1 to 5.2,
7.2 to 7.3, HDL 1.5 to 1.6) and contiguous mg/dL bands; the mg/dL bands are used. Ages are banded in whole years,
[20, 35), [35, 40), ...
"""

from __future__ import annotations

import numpy as np

from cvd_risk._inputs import as_bool, as_category, as_float, as_sex
from cvd_risk.prevent.prevent import MG_PER_MMOL

SOURCE = ("Lim C et al. Recalibrated Singapore-modified Framingham Risk Score 2023 (SG-FRS-2023), report of "
          "13 Oct 2023, Equation 2, Table 2 and Appendix A Tables A1 and A3")
ETHNICITIES = ("chinese", "malay", "indian")
TERMS = ("ln_age", "ln_tc", "ln_hdl", "ln_sbp", "treated_sbp_gt120", "smoker", "ln_age_ln_tc", "ln_age_smoker",
         "ln_age_sq")
# Table 2: (coefficient, mean) per term; the women's model has no ln(age) squared ("NA").
COEF = {
    "male": dict(zip(TERMS, [(52.01, 3.89), (20.01, 5.34), (-0.91, 3.77), (1.31, 4.86), (0.24, 0.12), (12.1, 0.34),
                             (-4.61, 20.81), (-2.84, 1.29), (-2.93, 15.21)])),
    "female": dict(zip(TERMS[:-1], [(31.76, 3.92), (22.47, 5.36), (-1.19, 4.01), (2.55, 4.84), (0.42, 0.14),
                                    (13.08, 0.32), (-5.06, 21.06), (-3.00, 1.25)])),
}
# Table 2, "Recalibrated" 10-year average survival (MEC1), Chinese, Malay, Indian
S10 = {"male": (0.9750, 0.9593, 0.9425), "female": (0.9954, 0.9919, 0.9885)}

# Appendix A, Tables A1 (men) and A3 (women). Age bands start at 20, 35, 40, ..., 75; the cholesterol and smoking
# columns are the age groups 20-39, 40-49, 50-59, 60-69, 70-79; cut points in mg/dL and mmHg.
AGE_CUTS = (35, 40, 45, 50, 55, 60, 65, 70, 75)
AGE_GROUP_CUTS = (40, 50, 60, 70)
TC_CUTS, HDL_CUTS, SBP_CUTS = (160, 200, 240, 280), (40, 50, 60), (120, 130, 140, 160)
POINTS = {
    "male": dict(age=(-9, -4, 0, 3, 6, 8, 10, 11, 12, 13),
                 tc=((0, 4, 7, 9, 11), (0, 3, 5, 6, 8), (0, 2, 3, 4, 5), (0, 1, 1, 2, 3), (0, 0, 0, 1, 1)),
                 smoker=(8, 5, 3, 1, 1), hdl=(2, 1, 0, -1), sbp_untreated=(0, 0, 1, 1, 2), sbp_treated=(0, 1, 2, 2, 3)),
    "female": dict(age=(-7, -3, 0, 3, 6, 8, 10, 12, 14, 16),
                   tc=((0, 4, 8, 11, 13), (0, 3, 6, 8, 10), (0, 2, 4, 5, 7), (0, 1, 2, 3, 4), (0, 1, 1, 2, 2)),
                   smoker=(9, 7, 4, 2, 1), hdl=(2, 1, 0, -1), sbp_untreated=(0, 1, 2, 3, 4), sbp_treated=(0, 3, 4, 5, 6)),
}


def _inputs(age, sex, total_chol, hdl_chol, sbp, bp_treated, smoker):
    a, s = as_float(age), as_sex(sex)
    tc, hdl, bp = as_float(total_chol) * MG_PER_MMOL, as_float(hdl_chol) * MG_PER_MMOL, as_float(sbp)
    trt, smk = as_bool(bp_treated), as_bool(smoker)
    ok = (a >= 20) & (a < 80) & (s >= 0) & (tc > 0) & (hdl > 0) & (bp > 0) & ~np.isnan(trt) & ~np.isnan(smk)
    return a, s, tc, hdl, bp, trt, smk, ok


def sg_frs_2023(age, sex, ethnicity, total_chol, hdl_chol, sbp, bp_treated, smoker) -> np.ndarray:
    """10-year CHD risk (fraction) by Equation 2. Cholesterol in mmol/L, sbp in mmHg; ethnicity chinese, malay or
    indian; bp_treated and smoker 0/1. NaN outside ages 20-79 or for an unknown sex or ethnicity."""
    a, s, tc, hdl, bp, trt, smk, ok = _inputs(age, sex, total_chol, hdl_chol, sbp, bp_treated, smoker)
    e = as_category(ethnicity, ETHNICITIES)
    la = np.log(np.where(a > 0, a, np.nan))
    lt, lh = np.log(np.where(tc > 0, tc, np.nan)), np.log(np.where(hdl > 0, hdl, np.nan))
    x = dict(ln_age=la, ln_tc=lt, ln_hdl=lh, ln_sbp=np.log(np.where(bp > 0, bp, np.nan)),
             treated_sbp_gt120=trt * (bp > 120), smoker=smk, ln_age_ln_tc=la * lt, ln_age_smoker=la * smk,
             ln_age_sq=la * la)
    out = np.full(np.broadcast(a, s, e, tc).shape, np.nan)
    for sx, name in ((1, "male"), (0, "female")):
        lp = sum(b * (x[t] - m) for t, (b, m) in COEF[name].items())
        s0 = np.asarray(S10[name])[np.clip(e, 0, 2)]
        out = np.where(ok & (s == sx) & (e >= 0), 1 - s0 ** np.exp(lp), out)
    return out


def sg_frs_2023_points(age, sex, total_chol, hdl_chol, sbp, bp_treated, smoker) -> np.ndarray:
    """Total points of the Appendix A score sheet (Table A1 men, -10 to 20; Table A3 women). Same inputs and units
    as sg_frs_2023, without ethnicity, which enters only the points-to-risk tables A2 and A4."""
    a, s, tc, hdl, bp, trt, smk, ok = _inputs(age, sex, total_chol, hdl_chol, sbp, bp_treated, smoker)
    a0, tc0, hdl0, bp0 = (np.nan_to_num(v) for v in (a, tc, hdl, bp))
    ai, gi = np.digitize(a0, AGE_CUTS), np.digitize(a0, AGE_GROUP_CUTS)
    ti, hi, bi = np.digitize(tc0, TC_CUTS), np.digitize(hdl0, HDL_CUTS), np.digitize(bp0, SBP_CUTS)
    out = np.full(np.broadcast(a, s, tc).shape, np.nan)
    for sx, name in ((1, "male"), (0, "female")):
        p = POINTS[name]
        tot = (np.asarray(p["age"], float)[ai] + np.asarray(p["tc"], float)[gi, ti]
               + np.asarray(p["smoker"], float)[gi] * np.nan_to_num(smk) + np.asarray(p["hdl"], float)[hi]
               + np.where(np.nan_to_num(trt) == 1, np.asarray(p["sbp_treated"], float)[bi],
                          np.asarray(p["sbp_untreated"], float)[bi]))
        out = np.where(ok & (s == sx), tot, out)
    return out
