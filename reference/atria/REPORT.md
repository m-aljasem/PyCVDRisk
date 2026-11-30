# ATRIA bleeding and stroke scores: verification report

## 1. Sources

Fang MC et al. A new risk scheme to predict warfarin-associated hemorrhage. J Am Coll Cardiol 2011;58:395-401, https://doi.org/10.1016/j.jacc.2011.03.031 (PMC3175766), Table 3 and Methods. Singer DE et al. A new risk scheme to predict ischemic stroke and other thromboembolism in atrial fibrillation: the ATRIA study stroke risk score. J Am Heart Assoc 2013;2:e000250, https://doi.org/10.1161/JAHA.113.000250 (PMC3698792), Tables 2 and 3. Code: `src/cvd_risk/af/af.py` (`atria_bleeding`, `atria_stroke`).

## 2. References sought

CRAN, PyPI, npm and GitHub were searched for implementations and the hits screened by hand. None was found that could serve as a reference: one GitHub calculator, mensurm/atrial-bleeding-calculator, has no licence and was not used. MDCalc and similar sites were not queried.

## 3. Comparison with the developers' material

Fixed material (level C): `tests/af/test_atria.py`. Bleeding: every combination of the five items (32) against Table 3's points, and the stated range 0-10. Stroke: the age points of Table 3 at both edges of each band, with and without prior stroke, and the stated ranges, 0-12 without and 7-15 with a prior stroke, over all 2,560 combinations. All agree.

## 4. Findings

1. The stroke paper prints its age bands in whole years (<65, 65 to 74, 75 to 84, >=85); a fractional age is placed by [65, 75) and [75, 85). No result for a whole-year age depends on it.

## 5. Open items

- No executable reference: the evidence is level C only.
