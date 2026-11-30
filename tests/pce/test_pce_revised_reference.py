"""Revised PCE against the developers' calculator code: the formula of app.R in
github.com/syadlowsky/revised-pooled-ascvd (commit b9520df), run unmodified by
reference/pce_revised/run_developer_app.R on the seeded population of reference/pce_revised/make_patients.py."""
import csv
from pathlib import Path

import numpy as np

from cvd_risk import pce_revised

FX = Path(__file__).resolve().parents[2] / "reference/pce_revised/fixtures"


def test_developers_r_app_formula_5000_patients():
    p = list(csv.DictReader(open(FX / "patients.csv")))
    ref = {r["id"]: float(r["risk"]) for r in csv.DictReader(open(FX / "developer_app_b9520df.csv"))}
    f = lambda k: np.array([float(r[k]) for r in p])  # noqa: E731
    ours = pce_revised(f("age"), np.where(f("female") == 1, "female", "male"),
                       np.where(f("black") == 1, "african_american", "white"), f("tc"), f("hdl"), f("sbp"), f("rxbp"),
                       f("cursmoke"), f("dm"))
    want = np.array([ref[r["id"]] for r in p])
    assert len(p) == 5000 and not np.isnan(ours).any()
    assert np.max(np.abs(ours - want) / want) < 1e-12
