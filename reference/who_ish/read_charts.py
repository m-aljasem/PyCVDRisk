"""Read every cell of WHO's regional WHO/ISH charts into fixtures.

Run from repo root: python reference/who_ish/read_charts.py WHO14_PDF SEAR_PDF
  WHO14_PDF  WHO/ISH risk prediction charts for 14 WHO epidemiological sub-regions (simplifiedtools-m2.pdf)
  SEAR_PDF   WHO/ISH pocket guidelines for the South-East Asia Region, ISBN 978 92 4 154725 3 (9789241547253_eng.pdf)
WHO holds the copyright, so the PDFs are not stored; charts.py checks each file's SHA-256 and refuses any other.
Writes fixtures/who14_chart_cells.csv (10,752 cells), fixtures/sear_chart_cells.csv (1,536) and
fixtures/chart_reading.json (worst colour distance per page).
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import charts


def write(cells, path):
    rows = ["region,diabetes,male,smoker,age,sbp,chol,band"] + [",".join(map(str, k)) + f",{int(v)}"
                                                                   for k, v in sorted(cells.items())]
    path.write_text("\n".join(rows) + "\n")
    print(path, len(cells))


def main(who14_pdf, sear_pdf):
    w14, worst14 = charts.who14(who14_pdf)
    sear, worst_sear = charts.sear(sear_pdf)
    assert len(w14) == 14 * 768 and len(sear) == 2 * 768
    # Key colours are at least 55 apart (WHO14) and 46 (SEAR). Every cell is within 10 of a key colour except one on
    # page 22 (EMR-B without cholesterol, diabetes, women non-smokers, age 60, SBP 160), printed in pure red
    # (255, 0, 0): 49.6 from the key's red and 94.5 from the next nearest (dark red), so its reading is not in doubt.
    assert sorted(worst14.values())[-2] < 10 and max(worst14.values()) < 50 and worst_sear < 10, (worst14, worst_sear)
    fx = HERE / "fixtures"
    write(w14, fx / "who14_chart_cells.csv")
    write(sear, fx / "sear_chart_cells.csv")
    (fx / "chart_reading.json").write_text(json.dumps(
        {"who14_worst_by_page": {str(k): round(v, 1) for k, v in sorted(worst14.items())},
         "sear_worst": round(worst_sear, 1)}, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:3])
