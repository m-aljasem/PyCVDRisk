"""Globorisk-LAC against its paper (CC-LAC, Lancet Reg Health Am 2022;9:100258).

Printed material: Table 3 (coefficients) and the worked example in the Results, a 60-year-old who smokes and has
diabetes, SBP 140 mmHg, total cholesterol 5 mmol/L: 10-year risk 10% (Chile) to 42% (Guyana), median 23%, for a
woman; 15% to 46%, median 28%, for a man. The baseline year is not printed; 2010, the year of the death rates the
recalibration used (Methods), reproduces every figure.
"""

import numpy as np
import pytest

from cvd_risk import globorisk
from cvd_risk.globorisk import coefficients as C

EXAMPLE = {"female": (10, 42, 23), "male": (15, 46, 28)}  # lowest, highest, median, in whole per cent


@pytest.mark.parametrize("sex", EXAMPLE)
def test_worked_example_lab(sex):
    r = np.array([float(globorisk(60, sex, 140, 1, c, 2010, total_chol=5, diabetes=1, lac=True))
                  for c in C.LAC_COUNTRIES])
    lo, hi, med = EXAMPLE[sex]
    assert np.round(100 * r.min()) == lo and C.LAC_COUNTRIES[r.argmin()] == "CHL"
    assert np.round(100 * r.max()) == hi and C.LAC_COUNTRIES[r.argmax()] == "GUY"
    assert np.round(100 * np.median(r)) == med


def test_table3_terms_enter_as_printed():
    # Two profiles that differ in one input by one unit: their log cumulative-hazard ratio is that term's coefficient.
    kw = dict(age=50, sbp=120, country="MEX", year=2010, total_chol=5, horizon=1, lac=True)
    def lp(**k):
        r = float(globorisk(**{**kw, **k}))
        return np.log(-np.log1p(-r))
    for sex, dm, smk in (("male", C.LAB_LAC["main_dm"], C.LAB_LAC["main_smk"]),
                         ("female", C.LAB_LAC["main_dm"] + C.LAB_LAC["main_female_dm"],
                          C.LAB_LAC["main_smk"] + C.LAB_LAC["main_female_smk"])):
        assert lp(sex=sex, smoker=0, diabetes=1) - lp(sex=sex, smoker=0, diabetes=0) == pytest.approx(dm, abs=1e-12)
        assert lp(sex=sex, smoker=1, diabetes=0) - lp(sex=sex, smoker=0, diabetes=0) == pytest.approx(smk, abs=1e-12)
    assert lp(sex="male", smoker=0, diabetes=0, total_chol=6) - lp(sex="male", smoker=0, diabetes=0) \
        == pytest.approx(C.LAB_LAC["main_tc"], abs=1e-12)


def test_table3_office_sbp_by_sex():
    # Table 3, office model: SBP x sex (female) 0.0069 per 10 mmHg; BMI has no sex interaction. The SBP x age term
    # is the same for both sexes at one age and cancels.
    kw = dict(age=50, smoker=0, country="MEX", year=2010, bmi=25, version="office", horizon=1, lac=True)
    def lp(**k):
        r = float(globorisk(**{**kw, **k}))
        return np.log(-np.log1p(-r))
    o = C.OFFICE_LAC
    d = {s: lp(sex=s, sbp=130) - lp(sex=s, sbp=120) for s in ("male", "female")}
    assert d["female"] - d["male"] == pytest.approx(o["main_female_sbp"], abs=1e-12)
    bm = {s: lp(sex=s, sbp=120, bmi=30) - lp(sex=s, sbp=120) for s in ("male", "female")}
    assert bm["male"] == pytest.approx(o["main_bmi"], abs=1e-12) and bm["female"] == pytest.approx(bm["male"], abs=1e-12)


def test_lac_only_and_no_fatal():
    assert np.isnan(globorisk(60, "female", 140, 1, "USA", 2010, total_chol=5, diabetes=1, lac=True))
    assert np.isfinite(globorisk(60, "female", 140, 1, "USA", 2010, total_chol=5, diabetes=1))
    with pytest.raises(ValueError):
        globorisk(60, "female", 140, 1, "MEX", 2010, total_chol=5, diabetes=1, version="fatal", lac=True)
    assert len(C.LAC_COUNTRIES) == 31


# ---- the developers' R package, updated_lac = TRUE (reference/globorisk/run_reference_lac.R)

FX = __import__("pathlib").Path(__file__).parents[2] / "reference" / "globorisk" / "fixtures"


@pytest.fixture(scope="module")
def lac():  # release 1.0.2, commit af8322e (reference/vendor/globorisk)
    import pandas as pd
    p, r = pd.read_csv(FX / "patients_lac.csv"), pd.read_csv(FX / "reference_lac.csv")
    assert (p.id == r.id).all()
    return p, r


@pytest.fixture(scope="module")
def lac_fixed():  # the developers' fix of the office term, commit ea83370 (reference/vendor/globorisk_ea83370)
    import pandas as pd
    p, r = pd.read_csv(FX / "patients_lac.csv"), pd.read_csv(FX / "reference_lac_ea83370.csv")
    assert (p.id == r.id).all()
    return p, r


def run(p, version):
    out = np.full(len(p), np.nan)
    for h, g in p.groupby("horizon"):
        out[g.index] = globorisk(g.age, g.sex, g.sbp, g.smoker, g.country, g.year, total_chol=g.total_chol,
                                 diabetes=g.diabetes, bmi=g.bmi, version=version, horizon=int(h), lac=True)
    return out


def test_lac_lab_matches_authors_r_package(lac):
    p, r = lac
    np.testing.assert_allclose(run(p, "lab"), r.lab, rtol=1e-12, atol=0)


@pytest.mark.parametrize("version", ["lab", "office"])
def test_lac_matches_authors_r_package_fixed(lac_fixed, version):
    p, r = lac_fixed
    np.testing.assert_allclose(run(p, version), r[version], rtol=1e-12, atol=0)


def test_lac_office_matches_authors_r_package_but_for_its_sex_term(lac):
    # Men agree. For women the package multiplies the SBP-by-sex coefficient (main_sbpsexc, Table 3 "SBP x sex")
    # by sex x centred smoking instead of sex x centred SBP; the hazard ratio differs by a factor constant in time.
    from cvd_risk.globorisk.globorisk import _data
    p, r = lac
    got, fem = run(p, "office"), (p.sex == "female").to_numpy()
    np.testing.assert_allclose(got[~fem], r.office[~fem], rtol=1e-12, atol=0)
    isos, _, means = _data()
    m = means[[isos.index(c) for c in p.country], 1, np.minimum(np.trunc(p.age).astype(int) // 5 - 8, 8)]
    shift = C.OFFICE_LAC["main_female_sbp"] * ((p.smoker - m[:, 3]) - (p.sbp / 10 - m[:, 0])).to_numpy()
    package = -np.expm1(np.log1p(-got) * np.exp(shift))
    np.testing.assert_allclose(package[fem], r.office[fem], rtol=1e-12, atol=0)
    assert np.abs(package - got)[fem].max() > 0.01  # the departure is real: over 1 percentage point somewhere
