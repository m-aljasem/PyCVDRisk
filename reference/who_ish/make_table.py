"""Write src/cvd_risk/who_ish/charts.csv from WHO's charts for the 14 subregions, read cell by cell
(fixtures/who14_chart_cells.csv, written by read_charts.py). Run from repo root:
python reference/who_ish/make_table.py

The other sources are checks, not inputs: the AFRO and SEAR pocket guidelines and whoishRisk's table must agree with
the 14-subregion charts in every cell; the guideline's two sample charts (Annexes 3 and 4) differ in three SEAR-D
cells, where both regional publications agree with each other (REPORT.md, section 2).
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import charts

OUT = HERE.parents[1] / "src" / "cvd_risk" / "who_ish" / "charts.csv"
ANNEX_DIFFERS = {("sear_d", 0, 0, 0, 70, 120, 5), ("sear_d", 0, 0, 0, 70, 120, 6), ("sear_d", 0, 0, 1, 70, 120, 8)}


def cells(name):
    with (HERE / "fixtures" / name).open(newline="") as f:
        return {(r["region"], *(int(r[k]) for k in ("diabetes", "male", "smoker", "age", "sbp", "chol"))): int(r["band"])
                for r in csv.DictReader(f)}


def main():
    table = cells("who14_chart_cells.csv")
    for name in ("afro_chart_cells.csv", "sear_chart_cells.csv"):
        other = cells(name)
        assert all(table[k] == v for k, v in other.items()), name
    assert table == charts.whoishrisk()
    printed, worst = charts.official()
    assert worst < 40 and {k for k, v in printed.items() if table[k] != v} == ANNEX_DIFFERS
    regions = sorted({k[0] for k in table})
    keys = sorted({k[1:] for k in table})
    assert len(regions) == 14 and len(keys) == 768 and len(table) == 14 * 768
    rows = ["diabetes,male,smoker,age,sbp,chol," + ",".join(regions)]
    rows += [",".join(map(str, k)) + "," + ",".join(str(table[(r,) + k]) for r in regions) for k in keys]
    OUT.write_text("\n".join(rows) + "\n")
    print(f"wrote {OUT}: {len(keys)} rows x {len(regions)} subregions")


if __name__ == "__main__":
    main()
