"""Run one third-party Python implementation, unmodified, on a population.

usage: python3 reference/third_party/run_py.py <id> <fetch dir> <in.jsonl> <out.jsonl>
Input rows use this package's argument names; each adapter below only renames them into the implementation's own
arguments and reads its output. The implementation's directory is put on sys.path; nothing in it is changed.
For the PREVENT desktop calculator, whose module imports tkinter for its window, a stand-in tkinter module is
supplied when the real one is absent (its risk function does not use it). acribis-scores prints every year of its
life table; that output is discarded.
"""

import contextlib
import io
import json
import os
import sys
import types
from pathlib import Path

ident, root, inp, outp = sys.argv[1:5]
base = Path(root) / ident
top = next(base.iterdir())
rows = [json.loads(line) for line in Path(inp).read_text().splitlines()]
b = bool


def adapter():
    if ident == "brandones_ascvd":  # percent rounded to 0.1; None outside 40-79
        sys.path.insert(0, str(top))
        from ascvd import compute_ten_year_score as f
        return lambda r: (lambda v: None if v is None else v / 100)(f(
            r["sex"] == "male", r["race"] == "african_american", b(r["smoker"]), b(r["bp_treated"]),
            b(r["diabetes"]), r["age"], r["sbp"], r["total_chol"], r["hdl_chol"]))
    if ident == "pyascvd":  # the published wheel (Rust extension); percent
        sys.path.insert(0, str(Path(root) / "pyascvd_wheel"))
        from pyascvd import ascvd as f
        return lambda r: 0.01 * f(r["age"], r["sex"], "aa" if r["race"] == "african_american" else "white", r["sbp"],
                           r["total_chol"], r["hdl_chol"], b(r["diabetes"]), b(r["smoker"]), b(r["bp_treated"]))
    if ident == "cvd_risk_scores":  # lab model; mg/dL; treated and untreated SBP as separate inputs
        sys.path.insert(0, str(top / "src"))
        from cvd_risk_scores.modules.risk_models import FraminghamRiskScore
        from cvd_risk_scores.modules.templates import FraminghamSubject
        m = FraminghamRiskScore()
        return lambda r: float(m._compute_single(FraminghamSubject(
            sex=r["sex"], age=r["age"], HDL=r["hdl_chol"], tch=r["total_chol"],
            SBP_nt=0 if b(r["bp_treated"]) else r["sbp"], SBP_t=r["sbp"] if b(r["bp_treated"]) else 0,
            smoking=b(r["smoker"]), diabetes=b(r["diabetes"]))))
    if ident == "fonnesbeck_frs":  # BMI model, 10 years
        sys.path.insert(0, str(top))
        from frs import frs
        return lambda r: float(frs("M" if r["sex"] == "male" else "F", 10, r["age"], r["bmi"], r["sbp"],
                                   int(r["bp_treated"]), int(r["smoker"]), int(r["diabetes"])))
    if ident == "prevent_is":  # percent; base model, mg/dL
        try:
            import tkinter  # noqa: F401
        except ImportError:
            tk = types.ModuleType("tkinter")
            tk.ttk, tk.messagebox = types.ModuleType("ttk"), types.ModuleType("messagebox")
            sys.modules.update({"tkinter": tk, "tkinter.ttk": tk.ttk, "tkinter.messagebox": tk.messagebox})
        sys.path.insert(0, str(top))
        from prevent_calculator import calculate_risk
        mg = 1 / 0.02586
        key = os.environ["OUTPUT"]  # e.g. cvd_10
        return lambda r: calculate_risk(r["age"], "Male" if r["sex"] == "male" else "Female", r["total_chol"] * mg,
                                        r["hdl_chol"] * mg, r["sbp"], b(r["bp_treated"]), b(r["smoker"]),
                                        b(r["diabetes"]), r["bmi"], r["egfr"], b(r["statin"]))[key] / 100
    if ident == "acribis":  # SMART-REACH: (10-year risk, lifetime risk, CVD-free life expectancy)
        sys.path.insert(0, str(top / "src"))
        from acribis_scores.smart_reach import calc_smart_reach_score as f
        k = {"risk10": 0, "life_expectancy": 2}[os.environ["OUTPUT"]]

        def g(r):
            with contextlib.redirect_stdout(io.StringIO()):
                v = f({"Age in years": int(r["age"]), "Male": r["sex"] == "male", "Current smoker": b(r["smoker"]),
                       "Diabetes mellitus": b(r["diabetes"]), "Systolic blood pressure in mmHg": r["sbp"],
                       "Total cholesterol in mmol/L": r["total_chol"], "Creatinine in µmol/L": r["creatinine"],
                       "History of coronary artery disease": b(r["cad"]),
                       "History of cerebrovascular disease": b(r["cerebrovascular"]),
                       "Peripheral artery disease": b(r["pad"]), "History of atrial fibrillation": b(r["af"]),
                       "History of congestive heart failure": b(r["heart_failure"]),
                       "Similar to the Dutch SMART population": r["region"] == "netherlands",
                       "Similar to the North American REACH population": r["region"] == "north_america"})
            return None if v is None else v[k]
        return g
    raise SystemExit(f"no adapter for {ident}")


f = adapter()
out = []
for r in rows:
    try:
        v = f(r)
        out.append({"id": r["id"], "value": None if v is None else float(v)})
    except Exception as e:  # noqa: BLE001 - recorded per row, not hidden
        out.append({"id": r["id"], "value": None, "error": f"{type(e).__name__}: {e}"[:120]})
Path(outp).write_text("".join(json.dumps(o) + "\n" for o in out))
