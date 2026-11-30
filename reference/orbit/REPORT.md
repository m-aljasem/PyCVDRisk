# ORBIT bleeding score: verification report

## 1. Sources

O'Brien EC et al. The ORBIT bleeding score: a simple bedside score to assess bleeding risk in atrial fibrillation. Eur Heart J 2015;36:3258-64, https://doi.org/10.1093/eurheartj/ehv476 (PMC4670965; open access), Results, Table 2 and its footnote, Table 3. Code: `src/cvd_risk/af/af.py` (`orbit`).

## 2. References sought

CRAN, PyPI, npm and GitHub were searched for implementations and the hits screened by hand. None was found on CRAN, PyPI or GitHub; the npm hits were unrelated. MDCalc and similar sites were not queried.

## 3. Comparison with the developers' material

Fixed material (level C): `tests/af/test_orbit.py`: every combination of the five items (32) against the points of Table 2's footnote; the totals 0 to 7, the rows of Table 3 and the range of Table 4; the age item at 74.99 and 75. All agree.

## 4. Findings

1. The haemoglobin thresholds are printed as "<13 mg/dL for males and <12 mg/dL for females" in the Results and both table footnotes, where g/dL is meant, and the Results give the eGFR threshold as "eGFR < 60 mg/dL/1.73 m2", where Table 2's footnote has mL/min/1.73 m2. Read literally, the haemoglobin rule would flag no one.
2. Older age is "75 years or older" in the Results and "older than 74" in the footnotes; they differ only for ages between 74 and 75, and a fractional age counts from 75.

## 5. Open items

- No executable reference: the evidence is level C only.
