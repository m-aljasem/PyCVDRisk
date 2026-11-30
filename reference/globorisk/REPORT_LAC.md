# Globorisk-LAC: verification report

## 1. Sources

Cohorts Consortium of Latin America and the Caribbean (CC-LAC). Derivation, internal validation, and recalibration of a cardiovascular risk score for Latin America and the Caribbean (Globorisk-LAC): a pooled analysis of cohort studies. Lancet Reg Health Am 2022;9:100258, https://doi.org/10.1016/j.lana.2022.100258 (PMC9107390), Table 3 and the worked example in the Results. Baseline hazards and mean risk factors: those of Globorisk (`src/cvd_risk/globorisk/data.npz`), as the paper's recalibration and the developers' package use them. Code: `src/cvd_risk/globorisk/` (`globorisk(..., lac=True)`; `LAB_LAC`, `OFFICE_LAC`, `LAC_COUNTRIES` in `coefficients.py`). The Globorisk (2017) report is `reference/globorisk/REPORT.md`.

## 2. References sought

CRAN, PyPI, npm and GitHub were searched for implementations and the hits screened by hand. Two commits of the developers' R package (MIT), both with `updated_lac = TRUE`: the release 1.0.2, commit af8322e, vendored at `reference/vendor/globorisk`, and commit ea83370 of 2026-10-14, which corrects the office model's SBP-by-sex term (issue #1; version number unchanged), vendored at `reference/vendor/globorisk_ea83370` (one file; `SOURCE.md` there). winnga/globorisk is a byte-identical copy of the release (same git blobs). Of the other GitHub hits, five have no licence and were not used, and one (MIT) is a notebook applying Globorisk to data. Both commits were run by `reference/globorisk/run_reference_lac.R` on 5,000 seeded patients in the 31 countries (`reference/globorisk/make_patients_lac.py`; every whole age 40-80, years 2000-2020, horizons 1-10).

## 3. Comparison with the developers' material

Fixed material (level C): `tests/globorisk/test_globorisk_lac.py`: each Table 3 term, by the log cumulative-hazard ratio of two profiles one unit apart (to 1e-12), for both models and both sexes; the worked example, a 60-year-old who smokes and has diabetes, SBP 140 mmHg, total cholesterol 5 mmol/L: lowest, highest and median risk over the 31 countries for a woman (10%, 42%, 23%) and a man (15%, 46%, 28%), lowest in Chile and highest in Guyana, all to the printed per cent. The paper does not print the baseline year of the example; 2010, the year of the death rates used for the recalibration, reproduces all six figures.

Executable material (level A): commit ea83370: both models agree for all 5,000 patients, largest relative difference 3.4e-13. Release 1.0.2: the laboratory model agrees for all 5,000; in the office model all men agree and every woman differs (2,465), from 5.3% lower to 4.3% higher, at most 1.7 percentage points. The release applies the coefficient Table 3 gives for SBP by sex (0.0069, `main_sbpsexc`) to sex and smoking; with that term its output is reproduced for every woman to 1e-12.

## 4. Findings

1. The released package's office model applies the SBP-by-sex coefficient to sex and smoking. The developers corrected this on 14 October 2026 (commit 887f1c4), without a new version number; the corrected code agrees with this package.
2. The developers' package applies the update only to rows whose country is one of the 31 (`iso %in% LACs`) and the original Globorisk to the others; this package returns no value outside them.

## 5. Open items

- Charts (Supplementary Figures 4-5) not compared.
