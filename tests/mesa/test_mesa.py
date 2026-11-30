"""MESA CHD risk against Table 2 of McClelland 2015 (publication only)."""
import numpy as np

from cvd_risk import mesa_chd
from cvd_risk.prevent.prevent import MG_PER_MMOL

P = dict(age=60, sex="female", race="white", diabetes=0, smoker=0, total_chol=200 / MG_PER_MMOL,
         hdl_chol=50 / MG_PER_MMOL, lipid_meds=0, sbp=120, bp_meds=0, family_history=0)


def by_hand(p, cac):  # Table 2, written out again from the table
    if cac is None:
        a = 0.0455 * p["age"] + 0.0053 * 200 - 0.0140 * 50 + 0.0085 * p["sbp"]
        return 1 - 0.99963 ** np.exp(a)
    a = 0.0172 * p["age"] + 0.0043 * 200 - 0.0114 * 50 + 0.0066 * p["sbp"] + 0.2743 * np.log(cac + 1)
    return 1 - 0.99833 ** np.exp(a)


def test_table2_formula_reference_profile():
    assert abs(mesa_chd(**P) - by_hand(P, None)) < 1e-15
    assert abs(mesa_chd(**P, cac=100) - by_hand(P, 100)) < 1e-15


def test_each_term_is_its_hazard_ratio():
    hr = {"sex": ("male", 2.12, 1.50), "race": ("chinese", 0.60, 0.71), "diabetes": (1, 1.68, 1.48),
          "smoker": (1, 1.61, 1.45), "lipid_meds": (1, 1.28, 1.13), "bp_meds": (1, 1.40, 1.26),
          "family_history": (1, 1.57, 1.38)}
    for cac, col in ((None, 1), (0, 2)):
        r0 = mesa_chd(**P, cac=cac)
        lp0 = np.log(-np.log(1 - r0))
        for k, v in hr.items():
            lp = np.log(-np.log(1 - mesa_chd(**{**P, k: v[0]}, cac=cac)))
            assert abs(np.exp(lp - lp0) - v[col]) < 0.006, (k, cac)  # hazard ratios printed to 2 decimals


def test_range_and_invalid():
    assert np.isnan(mesa_chd(**{**P, "age": 44.9})) and np.isnan(mesa_chd(**{**P, "age": 85}))
    assert np.isnan(mesa_chd(**{**P, "race": "other"})) and np.isnan(mesa_chd(**P, cac=-1))
