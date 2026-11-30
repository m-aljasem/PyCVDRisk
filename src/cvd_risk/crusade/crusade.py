"""CRUSADE bleeding score, 1-96 points: Subherwal S et al. Circulation 2009;119:1873-82, Table 4.

The printed bands are written in the units the registry recorded (haematocrit to 0.1%, whole beats and mmHg).
They are applied as half-open intervals so that every value falls in one band: haematocrit [31, 34) for
"31-33.9"; creatinine clearance (15, 30] for ">15-30"; heart rate (70, 80] for "71-80"; systolic pressure
(90, 100] for "91-100", and so on. Creatinine clearance is by Cockcroft-Gault (Table 4 footnote); prior vascular
disease is peripheral artery disease or prior stroke.
"""

from __future__ import annotations

import numpy as np

from cvd_risk._inputs import as_bool, as_float, as_sex

SOURCE = "Subherwal S et al. Circulation 2009;119:1873-82, Table 4"


def _bands(x, edges, points, right):
    """Points for x in the bands cut at `edges`; right=True makes each band (lo, hi], else [lo, hi)."""
    v = as_float(x)
    i = np.searchsorted(edges, v, side="left" if right else "right")
    return np.where(v >= 0, np.asarray(points, dtype=float)[np.clip(i, 0, len(points) - 1)], np.nan)


def crusade(hematocrit, crcl, heart_rate, sex, heart_failure, vascular_disease, diabetes, sbp) -> np.ndarray:
    """CRUSADE score. hematocrit in %, crcl in mL/min, heart_rate in beats/min, sbp in mmHg; flags 0/1."""
    s = as_sex(sex)
    return (_bands(hematocrit, [31, 34, 37, 40], [9, 7, 3, 2, 0], right=False)
            + _bands(crcl, [15, 30, 60, 90, 120], [39, 35, 28, 17, 7, 0], right=True)
            + _bands(heart_rate, [70, 80, 90, 100, 110, 120], [0, 1, 3, 6, 8, 10, 11], right=True)
            + np.where(s >= 0, 8.0 * (s == 0), np.nan) + 7 * as_bool(heart_failure) + 6 * as_bool(vascular_disease)
            + 6 * as_bool(diabetes)
            + _bands(sbp, [90, 100, 120, 180, 200], [10, 8, 5, 1, 3, 5], right=True))
