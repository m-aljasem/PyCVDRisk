"""MESA 10-year CHD risk: McClelland RL et al. J Am Coll Cardiol 2015;66:1643-53, Table 2 and its footnote.

risk = 1 - S(10) ** exp(A), A = sum of beta x value, with no centring. Cholesterol is in mg/dL in the source;
this package takes mmol/L and converts with the package's factor. In the PubMed Central text of Table 2 the row
labels for total cholesterol, HDL cholesterol and lipid-lowering medication are shifted by one row; the values
are assigned by the hazard ratios (1.01 per mg/dL total, 0.99 per mg/dL HDL, 1.28 for medication), which is the
only assignment consistent with the printed hazard ratios. Ages 45-84, the cohort's range.
"""

from __future__ import annotations

import numpy as np

from cvd_risk._inputs import as_bool, as_category, as_float, as_sex
from cvd_risk.prevent.prevent import MG_PER_MMOL

SOURCE = "McClelland RL et al. J Am Coll Cardiol 2015;66:1643-53, Table 2"
RACES = ("white", "chinese", "african_american", "hispanic")
# Table 2: (risk factors only, risk factors and CAC)
BETA = {
    "age": (0.0455, 0.0172), "male": (0.7496, 0.4079),
    "chinese": (-0.5055, -0.3475), "african_american": (-0.2111, 0.0353), "hispanic": (-0.1900, -0.0222),
    "diabetes": (0.5168, 0.3892), "smoker": (0.4732, 0.3717), "total_chol": (0.0053, 0.0043),
    "hdl_chol": (-0.0140, -0.0114), "lipid_meds": (0.2473, 0.1206), "sbp": (0.0085, 0.0066),
    "bp_meds": (0.3381, 0.2278), "family_history": (0.4522, 0.3239), "ln_cac": (None, 0.2743),
}
S10 = (0.99963, 0.99833)


def mesa_chd(age, sex, race, diabetes, smoker, total_chol, hdl_chol, lipid_meds, sbp, bp_meds, family_history,
             cac=None) -> np.ndarray:
    """10-year CHD risk. Cholesterol in mmol/L, sbp in mmHg, cac in Agatston units (None: the model without
    CAC). race: white, chinese, african_american or hispanic. family_history: of heart attack."""
    k = 0 if cac is None else 1
    a, s, r = as_float(age), as_sex(sex), as_category(race, RACES)
    tc, hdl, bp = as_float(total_chol) * MG_PER_MMOL, as_float(hdl_chol) * MG_PER_MMOL, as_float(sbp)
    ok = (a >= 45) & (a <= 84) & (s >= 0) & (r >= 0) & (tc > 0) & (hdl > 0) & (bp > 0)
    b = {n: v[k] for n, v in BETA.items()}
    lp = (b["age"] * a + b["male"] * (s == 1) + sum(b[n] * (r == i) for i, n in enumerate(RACES) if i)
          + b["diabetes"] * as_bool(diabetes) + b["smoker"] * as_bool(smoker) + b["total_chol"] * tc
          + b["hdl_chol"] * hdl + b["lipid_meds"] * as_bool(lipid_meds) + b["sbp"] * bp
          + b["bp_meds"] * as_bool(bp_meds) + b["family_history"] * as_bool(family_history))
    if k:
        c = as_float(cac)
        lp = lp + b["ln_cac"] * np.log(np.where(c >= 0, c + 1, np.nan))
    return np.where(ok, 1 - S10[k] ** np.exp(lp), np.nan)
