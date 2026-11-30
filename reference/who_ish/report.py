"""Build reference/who_ish/REPORT.md. Run from repo root: python reference/who_ish/report.py"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import csv

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import charts

from cvd_risk.who_ish import REGIONS, who_ish


def call(keys):
    """who_ish at chart cells (region, diabetes, male, smoker, age, sbp, chol); chol 0 = no-chol chart."""
    k = np.array([key[1:] for key in keys], dtype=float)
    reg = [key[0] for key in keys]
    lab = k[:, 5] > 0
    out = np.full(len(keys), np.nan)
    for m, tc in ((lab, k[:, 5]), (~lab, None)):
        out[m] = who_ish(k[m, 3], np.where(k[m, 1] == 1, "male", "female"), k[m, 2], k[m, 4], k[m, 0], np.array(reg)[m],
                         total_chol=None if tc is None else tc[m])
    return out


def whoish_r(age, male, smoker, sbp, dm, chl, region):
    """Transliteration of whoishRisk's WHO_ISH_Risk (source/whoishRisk/WHOISHRisk.R): the same
    ifelse chains, then the lookup in its table. chl 0 selects the no-cholesterol chart."""
    age = np.where((age > 17) & (age < 50), 40, age)
    age = np.where((age >= 50) & (age < 60), 50, age)
    age = np.where((age >= 60) & (age < 70), 60, age)
    age = np.where(age >= 70, 70, age)
    chl = np.where((chl > 0) & (chl < 4.5), 4, chl)
    chl = np.where((chl >= 4.5) & (chl < 5.5), 5, chl)
    chl = np.where((chl >= 5.5) & (chl < 6.5), 6, chl)
    chl = np.where((chl >= 6.5) & (chl < 7.5), 7, chl)
    chl = np.where(chl >= 7.5, 8, chl)
    sbp = np.where((sbp > 0) & (sbp < 140), 120, sbp)
    sbp = np.where((sbp >= 140) & (sbp < 160), 140, sbp)
    sbp = np.where((sbp >= 160) & (sbp < 180), 160, sbp)
    sbp = np.where(sbp >= 180, 180, sbp)
    t = charts.whoishrisk()
    return np.array([t.get((r, int(d), int(m), int(s), int(a), int(b), int(c)), np.nan)
                     for r, d, m, s, a, b, c in zip(region, dm, male, smoker, age, sbp, chl)])


def patients(n=20000, seed=2007):
    rng = np.random.default_rng(seed)
    age = rng.integers(40, 80, n) + rng.choice([0, 0.5, 0.99], n)
    sbp = np.where(rng.random(n) < 0.3, rng.choice([139.99, 140, 159.99, 160, 179.99, 180], n),
                   np.round(rng.uniform(90, 220, n), 1))
    chl = np.where(rng.random(n) < 0.3, rng.choice([4.49, 4.5, 5.49, 5.5, 6.49, 6.5, 7.49, 7.5], n),
                   np.round(rng.uniform(2.5, 10, n), 2))
    chl = np.where(rng.random(n) < 0.25, 0, chl)
    return (age, rng.integers(0, 2, n), rng.integers(0, 2, n), sbp, rng.integers(0, 2, n), chl,
            rng.choice(REGIONS, n))


def monotonic_breaks(t):
    """Cells where a higher risk factor gives a lower band: (factor, region, cell, band, band one step up)."""
    out = []
    steps = {"diabetes": (0, 1), "smoker": (2, 1), "age": (3, 10), "sbp": (4, 20), "cholesterol": (5, 1)}
    for (r, *k), v in sorted(t.items()):
        for name, (i, d) in steps.items():
            if name == "cholesterol" and k[5] == 0:
                continue
            up = list(k)
            up[i] += d
            w = t.get((r, *up))
            if w is not None and w < v:
                out.append((name, r, tuple(k), v, w))
    return out


def fmt_key(k):
    d, m, s, a, b, c = k
    return (f"{'diabetes' if d else 'no diabetes'}, {'men' if m else 'women'}, "
            f"{'smoker' if s else 'non-smoker'}, age {a}, SBP {b}, " + (f"chol {c}" if c else "no chol"))


def main():
    import json
    import make_table
    table = make_table.cells("who14_chart_cells.csv")
    afr, sear = make_table.cells("afro_chart_cells.csv"), make_table.cells("sear_chart_cells.csv")
    printed, worst = charts.official()
    wr = charts.whoishrisk()
    reading = json.loads((HERE / "fixtures" / "chart_reading.json").read_text())

    def agree(src, keys=None):
        keys = sorted(keys or src)
        return len(keys), int((call(keys) == np.array([src[k] for k in keys])).sum())

    def wr_agree(src):
        return sum(wr[k] == v for k, v in src.items())

    annex_diff = sorted(k for k in printed if printed[k] != table[k])

    age, male, sm, sbp, dm, chl, reg = patients()
    lab = chl > 0
    p = np.full(len(age), np.nan)
    sex = np.where(male == 1, "male", "female")
    p[lab] = who_ish(age[lab], sex[lab], sm[lab], sbp[lab], dm[lab], reg[lab], total_chol=chl[lab])
    p[~lab] = who_ish(age[~lab], sex[~lab], sm[~lab], sbp[~lab], dm[~lab], reg[~lab])
    r = whoish_r(age, male, sm, sbp, dm, chl, reg)
    fx = HERE / "fixtures"
    pts = fx / "whoishrisk_patients.csv"
    rows = ["id,age,male,smoker,sbp,diabetes,chol,region"] + [
        f"{i},{a!r},{m},{s_},{b!r},{d},{c!r},{g}" for i, (a, m, s_, b, d, c, g) in
        enumerate(zip(age.tolist(), male.tolist(), sm.tolist(), sbp.tolist(), dm.tolist(), chl.tolist(), reg.tolist()))]
    pts.write_text("\n".join(rows) + "\n")
    ref = fx / "whoishrisk_reference.csv"
    assert ref.exists(), "run Rscript reference/who_ish/run_whoishrisk.R, then this script again"
    with ref.open(newline="") as f:
        rr = np.array([charts.BANDS.index(row["band"]) if row["band"] not in ("", "NA") else np.nan
                       for row in csv.DictReader(f)])
    assert len(rr) == len(age)
    run_agree, run_vs_translit = int((p == rr).sum()), int((r == rr).sum())

    breaks = monotonic_breaks(table)
    n14, ok14 = agree(table)
    na, oka = agree(afr)
    ns, oks = agree(sear)
    ng, okg = agree(printed)
    worst14 = reading["who14_worst_by_page"]
    w_other = max(v for k, v in worst14.items() if k != "22")

    L = [
        "# WHO/ISH risk prediction charts (WHO 2007): verification report", "",
        f"Generated by `reference/who_ish/report.py`.", "",
        "## 1. Sources", "",
        "WHO, *Prevention of cardiovascular disease: guidelines for assessment and management of",
        "cardiovascular risk* (2007), saved as `source/who2007_guideline.pdf`. There is no equation:",
        "Annex 5 says the charts tabulate mean 10-year risks from a simulated cohort of 1,000,000 people",
        "per age and sex group and subregion, built from Comparative Risk Assessment data. The",
        "guideline prints two sample charts: Annex 3 (SEAR-D, with cholesterol) and Annex 4 (EMR-B,",
        "without cholesterol).", "",
        "WHO published the charts of all 14 subregions separately. Three of those publications were read cell by cell:", "",
        "- *WHO/ISH risk prediction charts for 14 WHO epidemiological sub-regions* (WHO 2012, file `simplifiedtools-m2.pdf`,",
        "  https://www.ncbi.nlm.nih.gov/books/NBK148602/bin/simplifiedtools-m2.pdf), one of the simplified tools for",
        "  implementing WHO's *Prevention and Control of Noncommunicable Diseases: Guidelines for Primary Health Care",
        "  in Low Resource Settings* (Geneva, 2012; ISBN 978 92 4 154839 7; https://www.ncbi.nlm.nih.gov/books/NBK148602/): one page per",
        "  chart, with and without",
        "  cholesterol, for all 14 subregions (pages 8-40).",
        "- The pocket guidelines for the South-East Asia Region (WHO 2007, ISBN 978 92 4 154725 3; SEAR B and SEAR D),",
        "  https://iris.who.int/handle/10665/43786.",
        "- The pocket guidelines for the African Region (WHO 2007, ISBN 978 92 4 154726 0; AFR D and AFR E),",
        "  https://www.afro.who.int/sites/default/files/2017-06/Pocket%20CVD%20manual%20English.pdf",
        "  (robots.txt allows it).", "",
        "WHO holds the copyright of all three, so they are not stored; `source/WHO14.sha256`, `source/SEAR_POCKET.sha256`",
        "and `source/AFRO_POCKET.sha256` hold their checksums, and `charts.py` refuses any other file.",
        "`read_charts.py` writes the cells read to `fixtures/who14_chart_cells.csv` and `fixtures/sear_chart_cells.csv`",
        "(the AFRO cells are in `fixtures/afro_chart_cells.csv`). `make_table.py` builds the package table from the",
        "14-subregion charts and checks it against every other source (sections 2 and 3).", "",
        "Cell selection: the guideline's age rule (\"if age is 50-59 select 50, 60-69 select 60 etc\",",
        "p. 17), applied from 40 to 79. The guideline gives no rule for SBP or cholesterol; we use",
        "whoishRisk's (SBP <140 -> 120, 140-159 -> 140, ...; cholesterol <4.5 -> 4, 4.5-5.4 -> 5, ...).", "",
        "## 2. WHO's charts (evidence level C)", "",
        "Each cell was read from a ghostscript render (200 dpi) by matching the colour at the cell centre to the",
        "five key colours of the publication's legend (0-441 RGB scale). Guideline annexes: worst distance",
        f"{worst:.1f}; SEAR and AFRO booklets: {reading['sear_worst']:.1f} and 8.6; 14-subregion charts: {w_other:.1f} on",
        f"every page but one. On page 22 (EMR-B without cholesterol) one cell is printed in pure red (255, 0, 0):",
        f"{worst14['22']:.1f} from the legend's red and 94.5 from the next key colour (dark red), so it reads as",
        "30% to <40% without doubt.", "",
        "| Comparison | Cells | `who_ish` agrees | whoishRisk agrees |", "|---|---:|---:|---:|",
        f"| 14-subregion charts (14 x 768) | {n14} | {ok14} | {wr_agree(table)} |",
        f"| SEAR pocket guidelines (SEAR-B, SEAR-D) | {ns} | {oks} | {wr_agree(sear)} |",
        f"| AFRO pocket guidelines (AFR-D, AFR-E) | {na} | {oka} | {wr_agree(afr)} |",
        f"| Guideline Annexes 3 and 4 (SEAR-D 640, EMR-B 128) | {ng} | {okg} | {wr_agree(printed)} |", "",
        "The guideline's sample chart for SEAR-D differs from both regional publications, and from whoishRisk, in",
        "three cells. The two regional publications agree with each other, so the package follows them:", "",
        "| Cell | Guideline Annex 3 | Regional charts (used) and whoishRisk |", "|---|---|---|",
    ]
    L += [f"| {k[0].upper()}: {fmt_key(k[1:])} | {charts.BANDS[printed[k]]} | {charts.BANDS[table[k]]} |"
          for k in annex_diff]
    L += [
        "", "Before the regional charts were obtained, the package followed Annex 3 in these cells and the three",
        "differences were counted against whoishRisk; they are a difference between WHO's publications.", "",
        "## 3. whoishRisk (evidence level B)", "",
        f"Every one of the {len(wr)} cells (14 subregions x 768) was looked up through `who_ish`:",
        f"{sum(wr[k] == table[k] for k in wr)} agree with whoishRisk's table.", "",
        "whoishRisk's R function `WHO_ISH_Risk` was then run unmodified (`run_whoishrisk.R`, which installs",
        "the vendored copy into a temporary library; output `fixtures/whoishrisk_reference.csv`).",
        f"The test set has {len(age)} random patients aged 40-79 (seed 2007); 30% have SBP and cholesterol on or just",
        f"below a cut point, and 25% use the no-cholesterol chart: {run_agree}/{len(age)} agree with the R output.",
        f"A Python transliteration of the R function, used before it was run, gives the R output for",
        f"{run_vs_translit}/{len(age)} patients.", "",
        "## 4. Internal consistency of the charts", "",
        "A higher risk factor should not give a lower band. These cells of WHO's charts break that rule; all are",
        "printed so in the 14-subregion charts (and, for AFR and SEAR, in the pocket guidelines):", "",
        "| Factor | Subregion | Cell | Band | Band one step up |", "|---|---|---|---|---|",
    ]
    L += [f"| {f} | {r.upper()} | {fmt_key(k)} | {charts.BANDS[v]} | {charts.BANDS[w]} |"
          for f, r, k, v, w in breaks]
    L += [
        "", "They are kept as published: the charts tabulate simulated means, which need not be monotone.", "",
        "## 5. Limitations", "",
        "- The SBP and cholesterol cut points are whoishRisk's convention; the guideline states none.",
        "- The copy read was not compared by checksum with the file at the NCBI Bookshelf address, which refuses scripted",
        "  requests. Its cells agree with both pocket guidelines in all 3,072 cells they share.",
    ]
    (HERE / "REPORT.md").write_text("\n".join(L) + "\n")
    print(f"who14 {ok14}/{n14}; sear {oks}/{ns}; afro {oka}/{na}; annex {okg}/{ng}; whoishRisk table "
          f"{sum(wr[k] == table[k] for k in wr)}/{len(wr)}; patients {run_agree}/{len(age)}; breaks {len(breaks)}")
    assert ok14 == n14 and oks == ns and oka == na and okg == ng - 3 and run_agree == len(age)

if __name__ == "__main__":
    main()
