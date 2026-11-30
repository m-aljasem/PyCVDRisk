import numpy as np
import pytest

from cvd_risk import who_ish
from cvd_risk.who_ish import BANDS, REGIONS


def test_bands_and_regions():
    assert len(BANDS) == 5 and len(REGIONS) == 14


# The three SEAR-D cells where the guideline's sample chart (Annex 3) differs from WHO's regional charts; the
# package follows the regional charts (SEAR pocket guidelines and the 14-subregion charts agree); REPORT.md.
def test_regional_charts_over_the_guideline_sample():
    # women 70, no diabetes, SBP 120: Annex 3 prints 10-<20% at chol 5 and 6 and >=40% for a smoker at chol 8
    got = who_ish(70, "female", [0, 0, 1], 120, 0, "sear_d", total_chol=[5, 6, 8])
    np.testing.assert_array_equal(got, [0, 0, 3])


def test_every_printed_cell_round_trips():
    import csv
    import sys
    from pathlib import Path

    path = Path(sys.modules["cvd_risk.who_ish.who_ish"].__file__).with_name("charts.csv")
    rows = list(csv.DictReader(path.open()))
    r = {k: np.array([float(x[k]) for x in rows]) for k in ("diabetes", "male", "smoker", "age", "sbp", "chol")}
    sex = np.where(r["male"] == 1, "male", "female")
    lab = r["chol"] > 0
    for reg in REGIONS:
        want = np.array([float(x[reg]) for x in rows])
        got = np.empty(len(rows))
        got[lab] = who_ish(r["age"][lab], sex[lab], r["smoker"][lab], r["sbp"][lab], r["diabetes"][lab],
                           reg, total_chol=r["chol"][lab])
        got[~lab] = who_ish(r["age"][~lab], sex[~lab], r["smoker"][~lab], r["sbp"][~lab],
                            r["diabetes"][~lab], reg)
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("age,sbp,chol,cell", [
    (49.99, 139.99, 4.49, (40, 120, 4)), (50, 140, 4.5, (50, 140, 5)), (79.9, 180, 7.5, (70, 180, 8)),
    (65, 250, 12, (60, 180, 8)), (40, 90, 2.0, (40, 120, 4)), (59, 179.9, 6.5, (50, 160, 7)),
])
def test_cell_selection(age, sbp, chol, cell):
    a, b, c = cell
    np.testing.assert_array_equal(
        who_ish(age, "male", 1, sbp, 1, "eur_c", total_chol=chol),
        who_ish(a, "male", 1, b, 1, "eur_c", total_chol=c))


def test_invalid_rows_are_nan():
    got = who_ish([39.9, 80, 50, 50, 50, 50, 50, 50], ["m", "m", "x", "m", "m", "m", "m", "m"],
                  [1, 1, 1, 2, 1, 1, 1, 1], [150, 150, 150, 150, 0, 150, 150, 150],
                  [0, 0, 0, 0, 0, 0.5, 0, 0], ["eur_a"] * 6 + ["eur_z", "eur_a"],
                  total_chol=[5, 5, 5, 5, 5, 5, 5, 0])
    assert np.isnan(got).all()


def test_region_spelling_and_nonlab_chart():
    got = who_ish(62, "male", 1, 185, 1, ["EMR-B", "emr b", "emr_b"])
    assert np.all(got == got[0]) and got[0] == 4


def test_broadcast_2d():
    got = who_ish(np.array([[45], [65]]), "female", [0, 1], 150, 0, "wpr_b", total_chol=6)
    assert got.shape == (2, 2)


def test_matches_whoishrisk_run_unmodified():
    # whoishRisk's R function run as distributed (reference/who_ish/run_whoishrisk.R): every patient agrees.
    from pathlib import Path

    import pandas as pd

    fx = Path(__file__).resolve().parents[2] / "reference" / "who_ish" / "fixtures"
    p = pd.read_csv(fx / "whoishrisk_patients.csv")
    want = pd.read_csv(fx / "whoishrisk_reference.csv").band.map(BANDS.index).to_numpy(float)
    lab = p.chol > 0
    got = np.full(len(p), np.nan)
    args = lambda m: (p.age[m], np.where(p.male[m] == 1, "male", "female"), p.smoker[m], p.sbp[m],  # noqa: E731
                      p.diabetes[m], p.region[m])
    got[lab] = who_ish(*args(lab), total_chol=p.chol[lab])
    got[~lab] = who_ish(*args(~lab))
    assert len(p) == 20000 and not np.isnan(want).any()
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("name,n", [("who14_chart_cells.csv", 10752), ("afro_chart_cells.csv", 1536),
                                    ("sear_chart_cells.csv", 1536)])
def test_matches_who_regional_charts(name, n):
    # Every cell of WHO's charts for the 14 subregions, and of the AFRO and SEAR pocket guidelines, read from the
    # PDFs (reference/who_ish/charts.py; the PDFs are not stored, their checksums are in source/*.sha256).
    from pathlib import Path

    import pandas as pd

    c = pd.read_csv(Path(__file__).resolve().parents[2] / "reference" / "who_ish" / "fixtures" / name)
    assert len(c) == n
    sex = np.where(c.male == 1, "male", "female")
    lab = (c.chol > 0).to_numpy()
    got = np.empty(len(c))
    got[lab] = who_ish(c.age[lab], sex[lab], c.smoker[lab], c.sbp[lab], c.diabetes[lab], c.region[lab],
                       total_chol=c.chol[lab])
    got[~lab] = who_ish(c.age[~lab], sex[~lab], c.smoker[~lab], c.sbp[~lab], c.diabetes[~lab], c.region[~lab])
    np.testing.assert_array_equal(got, c.band.to_numpy(float))
