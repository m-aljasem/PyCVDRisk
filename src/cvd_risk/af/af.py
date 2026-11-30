"""Atrial fibrillation point scores: CHADS2 and CHA2DS2-VASc (stroke), HAS-BLED, ATRIA and ORBIT (major bleeding).

Inputs are 0/1 flags (plus age in years); a row with an invalid flag or age is NaN.
"""

from __future__ import annotations

import numpy as np

from cvd_risk._inputs import as_bool, as_float, as_sex

SOURCE = {
    "chads2": "Gage BF et al. JAMA 2001;285:2864-70, Methods and Table 2 footnote",
    "cha2ds2_vasc": "Lip GYH et al. Chest 2010;137:263-72, Table 2",
    "cha2ds2_va": "Van Gelder IC et al. 2024 ESC Guidelines for the management of atrial fibrillation. "
                  "Eur Heart J 2024;45:3314-414, doi:10.1093/eurheartj/ehae176 (CHA2DS2-VASc without the sex category)",
    "has_bled": "Pisters R et al. Chest 2010;138:1093-100, Table 2 and Methods",
    "atria_bleeding": "Fang MC et al. J Am Coll Cardiol 2011;58:395-401, Table 3 and Methods",
    "atria_stroke": "Singer DE et al. J Am Heart Assoc 2013;2:e000250, Table 3",
    "orbit": "O'Brien EC et al. Eur Heart J 2015;36:3258-64, Results and Table 2 footnote",
}


def _age(age):
    a = as_float(age)
    return np.where(a >= 0, a, np.nan)


def chads2(age, heart_failure, hypertension, diabetes, stroke_tia) -> np.ndarray:
    """CHADS2, 0-6: 1 each for recent CHF, hypertension, age >= 75, diabetes; 2 for prior stroke/TIA."""
    a = _age(age)
    return (as_bool(heart_failure) + as_bool(hypertension) + np.where(np.isnan(a), np.nan, a >= 75)
            + as_bool(diabetes) + 2 * as_bool(stroke_tia))


def cha2ds2_vasc(age, sex, heart_failure, hypertension, diabetes, stroke_tia_te, vascular_disease) -> np.ndarray:
    """CHA2DS2-VASc, 0-9: CHF/LV dysfunction 1, hypertension 1, age >= 75 2, diabetes 1,
    stroke/TIA/thromboembolism 2, vascular disease (prior MI, PAD, aortic plaque) 1, age 65-74 1, female 1."""
    a = _age(age)
    sx = as_sex(sex)
    age_pts = np.select([np.isnan(a), a >= 75, a >= 65], [np.nan, 2.0, 1.0], 0.0)
    return (as_bool(heart_failure) + as_bool(hypertension) + age_pts + as_bool(diabetes)
            + 2 * as_bool(stroke_tia_te) + as_bool(vascular_disease) + np.where(sx >= 0, sx == 0, np.nan))


def cha2ds2_va(age, heart_failure, hypertension, diabetes, stroke_tia_te, vascular_disease) -> np.ndarray:
    """CHA2DS2-VA, 0-8 (2024 ESC AF guideline): CHA2DS2-VASc without the sex category. CHF 1,
    hypertension 1, age >= 75 2, diabetes 1, stroke/TIA/arterial thromboembolism 2, vascular disease 1,
    age 65-74 1."""
    return cha2ds2_vasc(age, "male", heart_failure, hypertension, diabetes, stroke_tia_te, vascular_disease)


def has_bled(age, hypertension, abnormal_renal, abnormal_liver, stroke, bleeding, labile_inr,
             drugs, alcohol) -> np.ndarray:
    """HAS-BLED, 0-9: 1 point each for uncontrolled hypertension (SBP > 160), abnormal renal function,
    abnormal liver function, stroke, bleeding history or predisposition, labile INR, age > 65
    ("elderly (>65 years)"), antiplatelet/NSAID drugs, alcohol (>= 8 units/week)."""
    a = _age(age)
    return (as_bool(hypertension) + as_bool(abnormal_renal) + as_bool(abnormal_liver) + as_bool(stroke)
            + as_bool(bleeding) + as_bool(labile_inr) + np.where(np.isnan(a), np.nan, a > 65)
            + as_bool(drugs) + as_bool(alcohol))


def atria_bleeding(age, anemia, severe_renal, prior_hemorrhage, hypertension) -> np.ndarray:
    """ATRIA bleeding score, 0-10 (Fang 2011, Table 3): anaemia 3 (haemoglobin < 13 g/dL in men, < 12 g/dL
    in women), severe renal disease 3 (eGFR < 30 mL/min or dialysis-dependent), age >= 75 years 2, any prior
    haemorrhage diagnosis 1, diagnosed hypertension 1."""
    a = _age(age)
    return (3 * as_bool(anemia) + 3 * as_bool(severe_renal) + np.where(np.isnan(a), np.nan, 2.0 * (a >= 75))
            + as_bool(prior_hemorrhage) + as_bool(hypertension))


def atria_stroke(age, sex, prior_stroke, diabetes, heart_failure, hypertension, proteinuria,
                 egfr_lt45_or_esrd) -> np.ndarray:
    """ATRIA stroke score, 0-12 without and 7-15 with a prior stroke (Singer 2013, Table 3). Age points
    without / with prior stroke: <65 0/8, 65-74 3/7, 75-84 5/7, >=85 6/9; 1 point each for female sex,
    diabetes, CHF, hypertension, proteinuria, and eGFR < 45 mL/min/1.73 m2 or end-stage renal disease.
    The printed bands are in whole years; a fractional age is placed by [65, 75), [75, 85)."""
    a, s, ps = _age(age), as_sex(sex), as_bool(prior_stroke)
    band = np.select([np.isnan(a), a >= 85, a >= 75, a >= 65], [-1, 3, 2, 1], 0)
    without, with_ = np.array([0.0, 3, 5, 6]), np.array([8.0, 7, 7, 9])
    age_pts = np.where(band < 0, np.nan, np.where(ps == 1, with_[band.clip(0)], without[band.clip(0)]))
    return (age_pts + np.where(np.isnan(ps), np.nan, 0) + np.where(s >= 0, s == 0, np.nan) + as_bool(diabetes)
            + as_bool(heart_failure) + as_bool(hypertension) + as_bool(proteinuria) + as_bool(egfr_lt45_or_esrd))


def orbit(age, reduced_hemoglobin, bleeding_history, egfr_lt60, antiplatelet) -> np.ndarray:
    """ORBIT bleeding score, 0-7 (O'Brien 2015, Table 2 footnote): older age 1 ("75 years or older" in the
    Results; "older than 74" in the footnote), reduced haemoglobin (< 13 g/dL men, < 12 g/dL women; printed as
    mg/dL), haematocrit (< 40% men, < 36% women) or history of anaemia 2, bleeding history (gastrointestinal,
    intracranial or haemorrhagic stroke) 2, eGFR < 60 mL/min/1.73 m2 1, treatment with an antiplatelet agent 1.
    A fractional age counts from 75."""
    a = _age(age)
    return (np.where(np.isnan(a), np.nan, 1.0 * (a >= 75)) + 2 * as_bool(reduced_hemoglobin)
            + 2 * as_bool(bleeding_history) + as_bool(egfr_lt60) + as_bool(antiplatelet))
