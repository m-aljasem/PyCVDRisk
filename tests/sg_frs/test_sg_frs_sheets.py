"""SG-FRS-2023 equation against the developers' points-to-risk sheets (report Tables A2 and A4, repeated in the ACE
resource; reference/sg_frs/fixtures/points_risk_tables.csv).

The sheets give whole percentages for Chinese, Malay and Indian men and women at each point total. Within one sex the
three columns share one linear predictor and differ only in the 10-year survival, so the ratio of their cumulative
hazards, ln(1 - r_eth) / ln(1 - r_chinese), must equal ln(S0_eth) / ln(S0_chinese) for every row. That ratio is
taken from the equation's output and checked against the interval that the printed rounding (+-0.5 points) allows.
"""
import csv
import itertools
from pathlib import Path

import numpy as np

from cvd_risk import sg_frs_2023, sg_frs_2023_points
from cvd_risk.prevent.prevent import MG_PER_MMOL

ROOT = Path(__file__).resolve().parents[2]
SHEETS = list(csv.DictReader(open(ROOT / "reference/sg_frs/fixtures/points_risk_tables.csv")))
ETH = ("chinese", "malay", "indian")
MG = 1 / MG_PER_MMOL


def test_sheet_ethnicity_hazard_ratios_match_the_equation():
    checked = 0
    for sex in ("male", "female"):
        r = [float(sg_frs_2023(55, sex, e, 5.5, 1.2, 140, 0, 1)) for e in ETH]
        eq = [np.log(1 - x) / np.log(1 - r[0]) for x in r[1:]]
        for row in SHEETS:
            v = [row[e] for e in ETH]
            if row["sex"] != sex or any(x.startswith("<") for x in v) or float(v[0][:-1]) < 2:
                continue
            p = [float(x[:-1]) / 100 for x in v]
            lo0, hi0 = -np.log(1 - (p[0] - 0.005)), -np.log(1 - (p[0] + 0.005))
            for k in (1, 2):
                lo, hi = -np.log(1 - (p[k] - 0.005)), -np.log(1 - (p[k] + 0.005))
                assert lo / hi0 <= eq[k - 1] <= hi / lo0, (sex, row["points"], ETH[k])
                checked += 1
    assert checked == 48  # 24 rows (13 for men, 11 for women) where the Chinese column is at least 2%, two ratios each


def test_sheet_risk_by_points_against_the_equation():
    # The sheets approximate the equation (Sullivan's method), so only the centre of the differences is checked:
    # over a grid of patients, the median of equation minus sheet lies within 1 percentage point.
    table = {(r["sex"], int(r["points"])): r for r in SHEETS}
    a, t, h, s, tr, sm = np.array(list(itertools.product(
        (22, 37, 42, 47, 52, 57, 62, 67, 72, 77), (150, 180, 220, 260, 300), (35, 45, 55, 65), (110, 125, 135, 150, 170),
        (0, 1), (0, 1))), dtype=float).T
    for sex, eth in itertools.product(("male", "female"), ETH):
        pts = sg_frs_2023_points(a, sex, t * MG, h * MG, s, tr, sm)
        eq = 100 * sg_frs_2023(a, sex, eth, t * MG, h * MG, s, tr, sm)
        d = []
        for p, r in zip(pts, eq):
            row = table.get((sex, int(p)))
            if row is not None and not row[eth].startswith("<"):
                d.append(r - float(row[eth][:-1]))
        assert len(d) > 2500 and abs(np.median(d)) < 1, (sex, eth, np.median(d))
