# CRUSADE bleeding score: verification report

## 1. Sources

Subherwal S et al. Baseline risk of major bleeding in non-ST-segment-elevation myocardial infarction. Circulation 2009;119:1873-82, https://doi.org/10.1161/CIRCULATIONAHA.108.828541 (PMC3767035), Table 4. Code: `src/cvd_risk/crusade/crusade.py`.

## 2. References sought

CRAN, PyPI, npm and GitHub were searched for implementations and the hits screened by hand; no package was found. crusadebleedingscore.org, once the calculator's address, now carries an unrelated site.

## 3. Comparison with the developers' material

Fixed material (level C): `tests/crusade/test_crusade.py`: every band of Table 4 at both of its edges, each item alone, and the highest possible total. All agree with Table 4.

## 4. Findings

1. The abstract says the score ranges "1 to 100 points"; Table 4 gives at most 96 (9 + 39 + 11 + 8 + 7 + 6 + 6 + 10) and at least 1.
2. Table 4's bands leave gaps between printed values (haematocrit 33.9 to 34, heart rate 70 to 71, systolic pressure 90 to 91 and so on); they are applied as half-open intervals, which matters only for values recorded more finely than the registry did.

## 5. Open items

- No executable reference: the evidence is level C only.
