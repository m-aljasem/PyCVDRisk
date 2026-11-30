"""Seeded comparison population for the revised PCE.

    python3 reference/pce_revised/make_patients.py

5,000 patients: every whole age 40-79 and the limits 40 and 79.99, the rest uniform; cholesterol and SBP uniform
over the ranges of the examples in Table 2's footnote (TC 130-320 mg/dL, HDL 20-100 mg/dL, SBP 90-200 mmHg) with
their limits; sex, race and the three flags drawn evenly. Writes fixtures/patients.csv.
"""
import csv
from pathlib import Path

import numpy as np

N, SEED = 5000, 20261130
rng = np.random.default_rng(SEED)
age = np.concatenate([np.arange(40, 80), [40.0, 79.99], rng.uniform(40, 80, N - 42)])
lim = lambda lo, hi: np.concatenate([[lo, hi], rng.uniform(lo, hi, N - 2)])  # noqa: E731
tc, hdl, sbp = lim(130, 320), lim(20, 100), lim(90, 200)
cols = dict(id=np.arange(N), age=age, female=rng.integers(0, 2, N), black=rng.integers(0, 2, N), tc=tc, hdl=hdl,
            sbp=sbp, rxbp=rng.integers(0, 2, N), cursmoke=rng.integers(0, 2, N), dm=rng.integers(0, 2, N))
out = Path(__file__).parent / "fixtures" / "patients.csv"
with out.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(cols)
    w.writerows(zip(*(v.tolist() for v in cols.values())))
print(out, N)
