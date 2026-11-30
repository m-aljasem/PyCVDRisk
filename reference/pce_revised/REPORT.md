# Revised Pooled Cohort Equations (Yadlowsky 2018, corrected): verification report

## 1. Sources

Yadlowsky S, Hayward RA, Sussman JB, McClelland RL, Min YI, Basu S. Clinical implications of revised pooled cohort equations for estimating atherosclerotic cardiovascular disease risk. Ann Intern Med 2018;169:20-9, https://doi.org/10.7326/M17-3011 (not read), as corrected by the developers in "Updated Tables.docx" of https://github.com/syadlowsky/revised-pooled-ascvd, commit b9520df (README: CC BY-NC-SA 4.0; files and checksums in `reference/pce_revised/SOURCE.md`): the Appendix Table (every coefficient of both models, 6 decimals) and Table 2. The README says: "Due to a coding bug extracting the recalibrated coefficients for the intercept and race from the model, Table 2, the Appendix Table, and Figure 4 are inaccurate in the original publication." Code: `src/cvd_risk/pce/revised.py` (`pce_revised`).

## 2. References sought

CRAN, PyPI, npm and GitHub were searched for implementations and the hits screened by hand. The developers' Shiny calculator, `app.R` at commit b9520df, which the README says was updated with the correction: its two risk formulas were run unmodified on 5,000 seeded patients (`reference/pce_revised/make_patients.py`; `run_developer_app.R`). preventr 0.12.2 (CRAN), whose internal `pce_rev_model` implements the revised equations, and PooledCohort 0.0.2 (CRAN), with `equation_version = "Yadlowsky_2018"`, were run on the same patients (`run_preventr.R`, `run_pooledcohort.R`); both are MIT. Nothing else that implements the revised equations was found.

## 3. Comparison with the developers' material

Fixed material (level C): `tests/pce/test_pce_revised.py`: the Appendix Table's worked example for each sex, sum of terms to its 6 printed decimals and probability to 6 decimals, 2/2; Table 2's ten examples as white and as black, 20/20 to the printed 0.1%.

Executable material (level A): 5,000/5,000 agree with the developers' calculator formula, largest relative difference 1.1e-15 (`tests/pce/test_pce_revised_reference.py`).

## 4. Findings

1. The published Table 2, Appendix Table and Figure 4 are inaccurate by the developers' account (intercept and race coefficients); the correction is in the repository, not in the journal. The published supplement was not read, so the published values were not seen.
2. Both third-party packages depart in the same way. preventr 0.12.2 (`pce_rev_model`) and PooledCohort 0.0.2 (`equation_version = "Yadlowsky_2018"`) use intercepts of -12.82311 (women) and -11.67998 (men) and race coefficients of 0.43244 and 0.482835, where the corrected table has -11.938468, -11.219734, 0.119399 and 0.315986; every other term is the corrected one. With those four constants substituted, both are reproduced to 1.1e-15 or better. Their risks are 1% to 59% lower than the corrected model's (PooledCohort, all 5,000 patients; preventr, 4% to 59% on the 4,017 it returns), by up to 21.8 percentage points. preventr also returns no value for ages 79.01 to 79.99 or SBP above 180 mmHg (983 patients).
3. The corrected tables give no input ranges and no rule for races other than black and white. Ages are limited to 40-79, the range of the PCE and of Table 2's examples; other races give no value.
4. Table 2's column for the original 2013 PCE gives 13.2% for example 4 as black; the developers' `data/results_on_examples.csv` gives 13.3% for the same patient, which the package's `pce` reproduces (13.33%). Of the column's 20 risks, the package's `pce` gives 17 to the printed 0.1%; the other three are black women, at most 0.17 percentage points apart. This concerns the 2013 equations, not the revised ones.

## 5. Open items

- The coefficients come from a release licensed CC BY-NC-SA 4.0, and the package is MIT; no file of the release is copied here (`SOURCE.md`).
- Report the departure in finding 2 to the maintainers of preventr and PooledCohort.
