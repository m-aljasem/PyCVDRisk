# MESA CHD risk score: verification report

## 1. Sources

McClelland RL et al. 10-year coronary heart disease risk prediction using coronary artery calcium and traditional risk factors. J Am Coll Cardiol 2015;66:1643-53, https://doi.org/10.1016/j.jacc.2015.08.035 (PMC4603537, the NIH author manuscript), Table 2 and its footnote. Code: `src/cvd_risk/mesa/mesa.py`.

## 2. References sought

CRAN, PyPI, npm and GitHub were searched for implementations and the hits screened by hand; no package was found. The developers' online calculator (tools.mesa-nhlbi.org) is a server-side form with no terms on the page; it was not queried by script. A manual-entry file of 30 patients is in `reference/mesa/fixtures/manual_entry_mesa_nhlbi.json`.

## 3. Comparison with the developers' material

Fixed material (level C): `tests/mesa/test_mesa.py`: the formula written out again from Table 2 for one profile, with and without CAC (agreement to 1e-15), and each binary term against its printed hazard ratio (to the 2 printed decimals). Table 2 has no worked example; Figure 2 is a screenshot of the calculator whose inputs are not all legible in the text.

## 4. Findings

1. In the PubMed Central text of Table 2 the labels for total cholesterol, HDL cholesterol and lipid-lowering medication are shifted by one row. The values are assigned by the printed hazard ratios; the journal's typeset table was not read.
2. The calculator page says it is "most appropriate for patients in the 45-85 year age range"; the cohort was 45-84. This package returns no value at 85.
3. The page also offers a newer MESA score without race and ethnicity. The 2015 model implemented here is the one the paper describes; which version the calculator uses was not checked.

## 5. Open items

- Enter the manual-entry file. Until then the evidence is level C only, and a change in the last digit of a binary term's coefficient would go undetected, since its hazard ratio is printed to 2 decimals.
