# SG-FRS-2023 (Singapore-modified Framingham Risk Score 2023): verification report

## 1. Sources

Lim C, Hilal S, Ma S, Sim X, Tai ES, Teo YY, van Dam R. Recalibrated Singapore-modified Framingham Risk Score 2023 (SG-FRS-2023), report of the Saw Swee Hock School of Public Health and the Ministry of Health, Singapore, last updated 13 Oct 2023: Equation 2, Table 2 and Appendix A (Tables A1-A4); and the Agency for Care Effectiveness (ACE) resource accompanying the clinical guidances on lipid management and hypertension (15 Dec 2023), which repeats the score sheets. Neither states a licence, and neither is redistributed here; both are linked from the ACE calculator page, https://go.gov.sg/acg-sgfrs-2023. SHA-256 of the copies used: report ffa955cfb58cc76bf7c14d71c3e39d9e5ec09cf55dd734f6aa3e3f80b50a4b86, ACE resource 69393e4cd0b67590543b2c5a2174254138d21271329eee291d6a4ab95e726ab9. Code: `src/cvd_risk/sg_frs/sg_frs.py` (`sg_frs_2023`, `sg_frs_2023_points`).

## 2. References sought

CRAN, PyPI, npm and GitHub were searched for implementations and the hits screened by hand. The developers' online calculator (go.gov.sg/acg-sgfrs-2023) was not queried by script: its host's robots.txt could not be read and its terms were not read. A manual-entry file of 30 patients is in `reference/sg_frs/fixtures/manual_entry_ace_calculator.json`. One GitHub calculator, stoneaaronstone/sg-frs-2023 (HTML), has no licence and was not used.

## 3. Comparison with the developers' material

Fixed material (level C): `tests/sg_frs/test_sg_frs.py`: Equation 2 written out again from Table 2 for 576 profiles (to 1e-12); the order of risk by ethnicity that Table 2's survivals imply; six patients' totals summed from the cells of Tables A1 and A3; the range of the point sheets. `tests/sg_frs/test_sg_frs_sheets.py`: the points-to-risk sheets of Tables A2 and A4 (`reference/sg_frs/fixtures/points_risk_tables.csv`, 54 rows, identical in the report and the ACE resource). Within one sex the three ethnic columns differ only in the 10-year survival, so the ratio of their cumulative hazards is fixed by Table 2; at all 48 checkable cells (Chinese risk at least 2%) the equation's ratio lies inside the interval the printed whole percentages allow. Over a grid of 24,000 patients the equation minus the sheet's risk for the same point total has a median of 0.15 to 0.48 percentage points by sex and ethnicity: the sheets approximate the equation, as Sullivan's method does, and are not an exact reference for it.

## 4. Findings

1. The point sheets reach 21 points for men (ages 45-49 and 55-59) and 28 for women (ages 45-49), but Table A2 ends at 20 and Table A4 at 27, so the highest totals have no printed risk. At the low end the minima, -10 and -8, lie below the first rows, -5 and 0, which read <1%.
2. Table 2 does not give the units of the means. ln(TC) 5.34 and ln(HDL) 3.77 are mg/dL values (208 and 43 mg/dL); cholesterol in mmol/L is converted with the package's factor, which the report does not give. "Hypertension treatment if SBP>120" is read as treated x (SBP > 120). The point sheets give cholesterol bands in mmol/L with gaps (5.1 to 5.2, 7.2 to 7.3, and HDL 1.5 to 1.6) beside contiguous mg/dL bands; the mg/dL bands are used.

## 5. Open items

- Enter the manual-entry file. Until then the evidence is level C only, and the 2-decimal coefficients cannot be checked against more precise ones.
- Ask the developers which of the equation and the point sheet the ACE calculator computes.
