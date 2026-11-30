"""Seeded synthetic patients for Globorisk-LAC.
Run from repo root: python reference/globorisk/make_patients_lac.py

5,000 patients in the 31 LAC countries, uniform over each continuous input, every whole age 40-80, the range
limits, and every horizon. Not a real population.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from cvd_risk.globorisk.coefficients import LAC_COUNTRIES  # noqa: E402

OUT = Path(__file__).parent / "fixtures"
N = 5_000


def main():
    rng = np.random.default_rng(20261129)
    whole = np.tile(np.arange(40, 81), 4).astype(float)
    age = np.concatenate([whole, np.minimum(rng.uniform(40, 81, N - len(whole)).round(2), 80.99)])
    d = pd.DataFrame({
        "age": age,
        "sex": rng.choice(["male", "female"], N),
        "sbp": rng.uniform(90, 200, N).round(1),
        "smoker": rng.integers(0, 2, N),
        "country": rng.choice(LAC_COUNTRIES, N),
        "year": rng.integers(2000, 2021, N),
        "total_chol": rng.uniform(3.0, 9.0, N).round(2),
        "diabetes": rng.integers(0, 2, N),
        "bmi": rng.uniform(16, 45, N).round(1),
        "horizon": np.where(rng.random(N) < 0.7, 10, rng.integers(1, 10, N)),
    })
    d.loc[:1, "year"], d.loc[:1, "horizon"] = [2000, 2020], [1, 10]  # range limits
    d.to_csv(OUT / "patients_lac.csv", index_label="id")


if __name__ == "__main__":
    main()
