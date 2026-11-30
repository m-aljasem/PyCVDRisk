# ATRIA bleeding score: verification report

## 1. Sources

Fang MC et al. A new risk scheme to predict warfarin-associated hemorrhage. J Am Coll Cardiol 2011;58:395-401, https://doi.org/10.1016/j.jacc.2011.03.031 (PMC3175766), Table 3 and Methods. Code: `src/cvd_risk/af/af.py` (`atria_bleeding`).

## 2. References sought

CRAN, PyPI, npm and GitHub were searched for implementations and the hits screened by hand. None was found that could serve as a reference: one GitHub calculator, mensurm/atrial-bleeding-calculator, has no licence and was not used. MDCalc and similar sites were not queried.

## 3. Comparison with the developers' material

Fixed material (level C): `tests/af/test_atria.py`. Bleeding: every combination of the five items (32) against Table 3's points, and the stated range 0-10. All agree.

## 4. Open items

- No executable reference: the evidence is level C only.
