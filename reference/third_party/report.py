"""Third-party implementations run unmodified on our existing comparison populations.

For each implementation in sources.yaml with run: true, the population of the score's own verification (the
reference/<score>/fixtures patients) is passed to run_js.mjs or run_py.py, the outputs are saved in
fixtures/<id>__<score>.csv, and they are compared with this package. Where the implementation rounds its result,
our result is rounded the same way first. Each comparison is then classified (CLASSES, written after reading the
code and the differences; the numbers in REPORT.md come from the run).

Run from the repository root, after fetch.py:  PYTHONPATH=src python3 reference/third_party/report.py FETCH_DIR
Re-compare the saved outputs without running anything:  PYTHONPATH=src python3 reference/third_party/report.py
Writes fixtures/*.csv (only when FETCH_DIR is given) and REPORT.md.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import cvd_risk as cr
from cvd_risk.prevent.prevent import MG_PER_MMOL

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
REF = ROOT / "reference"
FX = HERE / "fixtures"
ONLY = set(filter(None, os.environ.get("TP_ONLY", "").split(",")))  # rerun only these ids
VENV_PY = os.environ.get("TP_PYTHON_PYDANTIC1")  # python with pydantic 1 for cvd-risk-scores (see sources.yaml)


def js_round1(pct):
    """Math.round(pct * 10) / 10 (JavaScript rounds halves up)."""
    return np.floor(np.asarray(pct) * 10 + 0.5) / 10


def to_precision2(pct):
    """Number.prototype.toPrecision(2) for positive numbers, as a float."""
    return np.array([float(f"{v:.2g}") if np.isfinite(v) else np.nan for v in np.asarray(pct, float)])


def to_fixed6(pct):
    """Number(pct.toFixed(6))."""
    return np.array([float(f"{v:.6f}") if np.isfinite(v) else np.nan for v in np.asarray(pct, float)])


def py_round1(pct):
    return np.array([round(v * 10) / 10 if np.isfinite(v) else np.nan for v in np.asarray(pct, float)])


# ---- populations: (rows for the runner, in the implementation's units; our results) ----

def pce_pop():
    p = pd.read_csv(REF / "pce/fixtures/patients.csv")
    rows = p.rename(columns={"total_chol_mgdl": "total_chol", "hdl_chol_mgdl": "hdl_chol"})
    ours = cr.pce(p.age, p.sex, p.race, p.total_chol_mgdl / MG_PER_MMOL, p.hdl_chol_mgdl / MG_PER_MMOL, p.sbp,
                  p.bp_treated, p.smoker, p.diabetes)
    return rows, ours


def pce_acc(race=None):
    """Our code with the ACC calculator's more precise constants substituted (as in tests/pce)."""
    spec = importlib.util.spec_from_file_location("check_acc", REF / "pce/check_acc.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    mod = sys.modules["cvd_risk.pce.pce"]
    saved, mod.MODELS = mod.MODELS, m.parse()
    try:
        return pce_pop()[1] if race is None else pce_white()
    finally:
        mod.MODELS = saved


def pce_precise(race=None):
    """Our code with the extra-decimal constants of the 2013 ACC/AHA spreadsheet, as carried by PooledCohort
    (tests/pce/test_pce.py, POOLEDCOHORT)."""
    spec = importlib.util.spec_from_file_location("test_pce", ROOT / "tests/pce/test_pce.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    mod = sys.modules["cvd_risk.pce.pce"]
    saved = mod.MODELS
    mod.MODELS = {g: {**v, **m.POOLEDCOHORT.get(g, {})} for g, v in saved.items()}
    try:
        return pce_pop()[1] if race is None else pce_white()
    finally:
        mod.MODELS = saved


def pce_acc_sign(mean=None):
    """ACC constants, with the treated-SBP-by-age term for African American women given a positive sign."""
    spec = importlib.util.spec_from_file_location("check_acc", REF / "pce/check_acc.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    mod = sys.modules["cvd_risk.pce.pce"]
    saved, mod.MODELS = mod.MODELS, m.parse()
    g = mod.MODELS[("female", "african_american")]
    g["ln_age_sbp_treated"] = -g["ln_age_sbp_treated"]
    try:
        return pce_pop()[1]
    finally:
        mod.MODELS = saved


def pce_white():
    p = pd.read_csv(REF / "pce/fixtures/patients.csv")
    return cr.pce(p.age, p.sex, "white", p.total_chol_mgdl / MG_PER_MMOL, p.hdl_chol_mgdl / MG_PER_MMOL, p.sbp,
                  p.bp_treated, p.smoker, p.diabetes)


def qrisk3_pop():
    p = pd.read_csv(REF / "qrisk3/fixtures/patients.csv")
    p["age"] = np.floor(p.age)  # as ClinRisk's C code takes it (an int), and as our reference run passes it
    ours = cr.qrisk3(p.age, p.sex, p.ethnicity, p.smoking, p.bmi, p.chol_hdl_ratio, p.sbp, p.sbp_sd,
                     townsend=p.townsend, diabetes=p.diabetes, af=p.af,
                     atypical_antipsychotics=p.atypical_antipsychotics, corticosteroids=p.corticosteroids,
                     erectile_dysfunction=p.erectile_dysfunction, migraine=p.migraine,
                     rheumatoid_arthritis=p.rheumatoid_arthritis, ckd=p.ckd,
                     severe_mental_illness=p.severe_mental_illness, sle=p.sle, bp_treated=p.bp_treated,
                     family_history=p.family_history)
    return p, ours


def qrisk2_pop():
    p = pd.read_csv(REF / "qrisk2/fixtures/patients.csv")
    p["age"] = np.floor(p.age)
    ours = cr.qrisk2(p.age, p.sex, p.ethnicity, p.smoking, p.bmi, p.chol_hdl_ratio, p.sbp, townsend=p.townsend,
                     diabetes=p.diabetes, af=p.af, rheumatoid_arthritis=p.rheumatoid_arthritis, ckd=p.ckd,
                     bp_treated=p.bp_treated, family_history=p.family_history)
    return p, ours


def fram_pop(model):
    p = pd.read_csv(REF / "framingham/fixtures/patients.csv")
    rows = p.rename(columns={"total_chol_mgdl": "total_chol", "hdl_chol_mgdl": "hdl_chol"})
    kw = (dict(total_chol=p.total_chol_mgdl / MG_PER_MMOL, hdl_chol=p.hdl_chol_mgdl / MG_PER_MMOL) if model == "lab"
          else dict(bmi=p.bmi))
    return rows, cr.framingham(p.age, p.sex, p.sbp, p.bp_treated, p.smoker, p.diabetes, **kw, model=model)


def prevent_pop(output):
    p = pd.read_csv(REF / "prevent/fixtures/patients.csv")
    outcome, years = output.split("_")
    outcome = {"cvd": "total_cvd", "ascvd": "ascvd", "hf": "heart_failure"}[outcome]
    ours = cr.prevent(p.age, p.sex, p.sbp, p.bp_treated, p.total_chol, p.hdl_chol, p.statin, p.diabetes, p.smoker,
                      p.egfr, p.bmi, model="base", years=int(years), outcome=outcome)
    return p, ours


def score2_pop(op):
    p = pd.read_csv(REF / ("score2/fixtures/score2_op_patients.csv" if op else "score2/fixtures/score2_patients.csv"))
    f = cr.score2_op if op else cr.score2
    return p, f(p.age, p.sex, p.smoker, p.sbp, p.total_chol, p.hdl_chol, p.diabetes, "low")


def score2_nodiab(op):
    p = pd.read_csv(REF / ("score2/fixtures/score2_op_patients.csv" if op else "score2/fixtures/score2_patients.csv"))
    f = cr.score2_op if op else cr.score2
    return f(p.age, p.sex, p.smoker, p.sbp, p.total_chol, p.hdl_chol, 0, "low")


def score2_op_no_mean(men=None):
    """SCORE2-OP without diabetes and without subtracting the mean linear predictor; `men`: other coefficients
    for men."""
    men = men or {}
    C = importlib.import_module("cvd_risk.score2.coefficients")
    saved = C.SCORE2_OP
    C.SCORE2_OP = {s: {**v, "mean_lp": 0.0, **(men if s == "male" else {})} for s, v in saved.items()}
    try:
        return score2_nodiab(True)
    finally:
        C.SCORE2_OP = saved


def smart_reach_pop(output):
    p = pd.read_csv(REF / "smart_reach/fixtures/patients.csv")
    ours = cr.smart_reach(p.age, p.sex, p.smoker, p.diabetes, p.sbp, p.total_chol, p.creatinine, p.cad,
                          p.cerebrovascular, p["pad"], af=p.af, heart_failure=p.heart_failure, region=p.region,
                          outcome=output)
    return p, ours


# acribis-scores 0.4.0's coefficients (smart_reach.py, MODEL_A_WEIGHTS and MODEL_B_WEIGHTS): the supplement's
# 4-decimal values, read from its source
ACRIBIS_COEF = (
    dict(male=0.072, smoker=0.4309, diabetes=0.4357, sbp=-0.02814, sbp_sq=0.0001, tc=-0.3671, tc_sq=0.0356,
         creatinine=0.00612, two_locations=0.3176, three_locations=0.2896, af=0.2143, chf=0.4447),
    dict(male=0.5986, smoker=4.2538, smoker_age=-0.0486, diabetes=0.4065, sbp=-0.00741, tc=-0.003,
         creatinine=-0.01886, creatinine_sq=8e-05, two_locations=0.1442, three_locations=0.5694, af=0.3212,
         chf=0.2061))


def smart_reach_product_rules(output, coef=None):
    """Our yearly risks H (CVD) and I (non-CVD death) combined as acribis-scores does: 10-year risk
    1 - prod(1 - H) over the 10 years (no competing risk); life expectancy age + sum of yearly event-free survival
    to 90 (a mean, not the calculator's median), with H + I capped at 1."""
    p = pd.read_csv(REF / "smart_reach/fixtures/patients.csv")
    mod = importlib.import_module("cvd_risk.smart_reach.smart_reach")
    saved = mod.CVD, mod.NON_CVD
    if coef:
        mod.CVD, mod.NON_CVD = ({**saved[0], **coef[0]}, {**saved[1], **coef[1]})
    try:
        ok, start, h, i, _ = mod._life_table(p.age, p.sex, p.smoker, p.diabetes, p.sbp, p.total_chol, p.creatinine,
                                             p.cad, p.cerebrovascular, p["pad"], p.af, p.heart_failure, p.region, 89)
    finally:
        mod.CVD, mod.NON_CVD = saved
    ages = mod._AGES.astype(float)
    live = ages < 90
    if output == "risk10":
        w = (ages >= start) & (ages < start + 10) & live
        out = 1 - np.prod(np.where(w, 1 - h, 1.0), axis=-1)
        return np.where(ok & (start[..., 0] <= 80), out, np.nan)
    w = (ages >= start) & live
    surv = np.cumprod(np.where(w, 1 - np.minimum(h + i, 1.0), 1.0), axis=-1)
    return np.where(ok, start[..., 0] + np.sum(np.where(w, surv, 0.0), axis=-1), np.nan)


def af_pop(score):
    p = pd.read_csv(REF / f"af/fixtures/{score}.csv")
    cols = [c for c in p.columns if c != "id"]
    return p, getattr(cr, score)(**{c: p[c] for c in cols})


# ---- the runs: (id, score label, population, rounding applied to ours, env, alternatives) ----
# alternatives: our code under a named change that a difference may come from; compared the same way.
ACC = {"acc_constants": pce_acc, "pooledcohort_constants": pce_precise}
RUNS = [
    ("ascvdcalc", "pce", pce_pop, to_precision2, {}, ACC),
    ("precisa", "pce", pce_pop, None, {}, {"pooledcohort_constants_white_equations": lambda: pce_precise("white")}),
    ("cerner", "pce", pce_pop, js_round1, {}, ACC),
    ("medikquantis", "pce", pce_pop, js_round1, {"SCORE": "pce"}, {}),
    ("brandones_ascvd", "pce", pce_pop, py_round1, {}, ACC),
    ("pyascvd", "pce", pce_pop, None, {}, {**ACC, "acc_constants_sign_flipped": pce_acc_sign}),
    ("medikquantis", "score2", lambda: score2_pop(False), js_round1, {"SCORE": "score2"},
     {"diabetes_omitted": lambda: score2_nodiab(False)}),
    ("medikquantis", "score2_op", lambda: score2_pop(True), js_round1, {"SCORE": "score2_op"},
     {"diabetes_omitted": lambda: score2_nodiab(True), "diabetes_and_mean_omitted": score2_op_no_mean,
      "diabetes_and_mean_omitted_and_its_coefficients_for_men":
          lambda: score2_op_no_mean({"tc": 0.0851, "hdl": -0.3380, "age_tc": -0.0073})}),
    ("medikquantis", "cha2ds2_vasc", lambda: af_pop("cha2ds2_vasc"), None, {"SCORE": "cha2ds2_vasc"}, {}),
    ("medikquantis", "has_bled", lambda: af_pop("has_bled"), None, {"SCORE": "has_bled"}, {}),
    ("qrisk3_2017_js", "qrisk3", qrisk3_pop, None, {}, {}),
    ("sisuwellness", "qrisk3", qrisk3_pop, None, {}, {}),
    ("qrisk2_2014_js", "qrisk2", qrisk2_pop, to_fixed6, {}, {}),
    ("cvd_risk_scores", "framingham_lab", lambda: fram_pop("lab"), None, {}, {}),
    ("fonnesbeck_frs", "framingham_bmi", lambda: fram_pop("bmi"), None, {}, {}),
    *[("prevent_is", f"prevent_{o}", (lambda o=o: prevent_pop(o)), None, {"OUTPUT": o}, {})
      for o in ("cvd_10", "ascvd_10", "hf_10", "cvd_30", "ascvd_30", "hf_30")],
    *[("acribis", f"smart_reach_{o}", (lambda o=o: smart_reach_pop(o)), None, {"OUTPUT": o},
       {"product_rules": (lambda o=o: smart_reach_product_rules(o)),
        "product_rules_and_its_coefficients": (lambda o=o: smart_reach_product_rules(o, ACRIBIS_COEF))})
      for o in ("risk10", "life_expectancy")],
]
PCT = {"ascvdcalc", "cerner", "medikquantis", "brandones_ascvd", "qrisk2_2014_js"}  # rounding is applied to a percentage


# ---- classification (read from the code and the differences; the test suite holds each one) ----
# kind: agrees | constants (agrees only with its more precise constants substituted, rule (c)) |
#       departs (computes a different model inside the publication's range, rule (a))
# explained_by: the alternative under which no difference remains (None: none needed)
# refuses: inputs it rejects that we accept (rule (b), left out of the comparison)
CLASSES = {
    ("ascvdcalc", "pce"): dict(kind="agrees", explained_by=None, text="published constants; rounds to 2 significant digits"),
    ("precisa", "pce"): dict(kind="departs", explained_by="pooledcohort_constants_white_equations",
                             refuses="ages 79.01-79.99",
                             text="applies the white equations to every patient, so African American patients get "
                                  "another model; the 2013 spreadsheet's extra-decimal constants"),
    ("cerner", "pce"): dict(kind="constants", explained_by="pooledcohort_constants", refuses="ages 79.01-79.99",
                            text="the 2013 spreadsheet's extra-decimal constants (as PooledCohort); rounds to 0.1%"),
    ("medikquantis", "pce"): dict(kind="agrees", explained_by=None, text="published constants; rounds to 0.1%"),
    ("brandones_ascvd", "pce"): dict(kind="constants", explained_by="pooledcohort_constants", refuses="ages 79.01-79.99",
                                     text="a port of the Cerner code: the 2013 spreadsheet's constants; rounds to 0.1%"),
    ("pyascvd", "pce"): dict(kind="departs", explained_by="acc_constants_sign_flipped", refuses="ages 79.01-79.99",
                             text="the ACC calculator's constants, but the age x treated-SBP coefficient for African "
                                  "American women is +6.4321 instead of -6.4321 (src/covariates.rs, line 49), so it "
                                  "returns a risk of 100% for every African American woman on antihypertensive "
                                  "treatment"),
    ("medikquantis", "score2"): dict(kind="departs", explained_by="diabetes_omitted",
                                     text="low-risk region only; diabetes and its age interaction are left out; "
                                          "rounds to 0.1%"),
    ("medikquantis", "score2_op"): dict(kind="departs",
                                        explained_by="diabetes_and_mean_omitted_and_its_coefficients_for_men",
                                        text="low-risk region only; diabetes left out; the mean linear predictor is "
                                             "not subtracted; for men, total cholesterol 0.0851 (published 0.085), HDL "
                                             "-0.3380 (-0.3564) and age x cholesterol -0.0073 (+0.0073); rounds to 0.1%"),
    ("medikquantis", "cha2ds2_vasc"): dict(kind="agrees", explained_by=None, text="every combination"),
    ("medikquantis", "has_bled"): dict(kind="agrees", explained_by=None, text="every combination"),
    ("qrisk3_2017_js", "qrisk3"): dict(kind="agrees", explained_by=None, text="a port of the ClinRisk C code"),
    ("sisuwellness", "qrisk3"): dict(kind="agrees", explained_by=None, text="a port of the ClinRisk C code"),
    ("qrisk2_2014_js", "qrisk2"): dict(kind="agrees", explained_by=None,
                                       text="a port of the ClinRisk C code; rounds to 6 decimals of a percentage; "
                                            "rejects the same out-of-range rows as the C code"),
    ("cvd_risk_scores", "framingham_lab"): dict(kind="agrees", explained_by=None, refuses="age 30 (it requires > 30)",
                                                text="laboratory model; does not import with pydantic 2, which its "
                                                     "requirements allow (run with pydantic 1.10.21)"),
    ("fonnesbeck_frs", "framingham_bmi"): dict(kind="agrees", explained_by=None, text="BMI model"),
    **{("prevent_is", f"prevent_{o}"): dict(kind="agrees", explained_by=None, text="base model")
       for o in ("cvd_10", "ascvd_10", "hf_10", "cvd_30", "ascvd_30", "hf_30")},
    **{("acribis", f"smart_reach_{o}"): dict(
        kind="departs", explained_by="product_rules_and_its_coefficients",
        refuses="its input ranges (age 45-80, SBP 100-200 mmHg, total cholesterol 3-10 mmol/L)",
        text="the supplement's 4-decimal coefficients (ours: the calculator's 7 digits); 10-year risk as "
             "1 - prod(1 - H), ignoring death from other causes; life expectancy as a mean (age + sum of yearly "
             "survival) instead of the calculator's median") for o in ("risk10", "life_expectancy")},
}


def run(ident, dl, rows, env):
    lang = next(s for s in yaml.safe_load((HERE / "sources.yaml").read_text()) if s["id"] == ident)["language"]
    with tempfile.TemporaryDirectory() as d:
        inp, out = Path(d) / "in.jsonl", Path(d) / "out.jsonl"
        recs = rows.replace({np.nan: None}).to_dict("records")
        inp.write_text("".join(json.dumps(r) + "\n" for r in recs))
        if lang.startswith(("JavaScript", "TypeScript")):
            cmd = ["node", str(HERE / "run_js.mjs")]
        else:
            py = VENV_PY if ident == "cvd_risk_scores" else sys.executable
            assert py, "set TP_PYTHON_PYDANTIC1 to a python with pydantic 1 (sources.yaml, cvd_risk_scores)"
            cmd = [py, "-E", "-P", str(HERE / "run_py.py")]
        subprocess.run([*cmd, ident, str(dl), str(inp), str(out)], check=True, cwd=d, env={**os.environ, **env})
        res = [json.loads(line) for line in out.read_text().splitlines()]
    return pd.DataFrame({"id": [r["id"] for r in res], "value": [r["value"] for r in res],
                         "error": [r.get("error", "") for r in res]})


def compare(ident, score, ours, theirs, rnd):
    ours = np.asarray(ours, float)
    t = theirs.value.to_numpy(float)
    both = np.isfinite(ours) & np.isfinite(t)
    r = {"id": ident, "score": score, "patients": len(t), "both": int(both.sum()),
         "they_missing": int((np.isfinite(ours) & ~np.isfinite(t)).sum()),
         "we_missing": int((~np.isfinite(ours) & np.isfinite(t)).sum()),
         "errors": sorted({e.split(":")[0] for e in theirs.error if e})}
    if rnd is None:
        rel = np.abs(t[both] - ours[both]) / np.maximum(np.abs(ours[both]), 1e-300)
        r["max_rel"] = float(rel.max()) if both.any() else None
        r["differ_1e-12"] = int((rel > 1e-12).sum())
    else:
        scale = 100 if ident in PCT else 1
        want = rnd(ours * scale) / scale
        diff = np.abs(t - want) > 1e-9
        r["rounded"] = rnd.__name__
        r["differ_after_rounding"] = int((diff & both).sum())
        # ties: our unrounded value within 1e-9 of a rounding boundary (the two sides may round differently)
        r["max_abs"] = float(np.abs(t[both] - ours[both]).max()) if both.any() else None
    return r


def main(dl):
    FX.mkdir(exist_ok=True)
    results = []
    for ident, score, pop, rnd, env, alts in RUNS:
        rows, ours = pop()
        f = FX / f"{ident}__{score}.csv"
        if dl and (not ONLY or ident in ONLY):
            out = run(ident, dl, rows, env)
            out.to_csv(f, index=False, float_format="%.17g")
        theirs = pd.read_csv(f, keep_default_na=True).fillna({"error": ""})
        assert (theirs.id.to_numpy() == rows.id.to_numpy()).all()
        res = compare(ident, score, ours, theirs, rnd)
        res["alternatives"] = {k: {a: b for a, b in compare(ident, score, f(), theirs, rnd).items()
                                   if a not in ("id", "score", "errors")} for k, f in alts.items()}
        results.append(res)
        print(json.dumps(res), flush=True)
    for r in results:
        r.update(CLASSES[r["id"], r["score"]])
    write_report(results)


def differences(r):
    return r["differ_after_rounding"] if "rounded" in r else r["differ_1e-12"]


def write_report(results):
    src = {s["id"]: s for s in yaml.safe_load((HERE / "sources.yaml").read_text())}
    md = ["# Third-party implementations run on our populations", "",
          "Generated by `reference/third_party/report.py`. Each implementation was downloaded by "
          "`fetch.py` (checksums in `sources.yaml`), run unmodified by `run_js.mjs` or `run_py.py` on the "
          "population of the score's own verification, and compared with this package. Outputs: "
          "`fixtures/<id>__<score>.csv`.", "",
          "## 1. Implementations", "",
          "| Implementation | Version or commit | Registry | Licence | Language | Used | Run |", "|---|---|---|---|---|---|---|"]
    for s in src.values():
        md.append(f"| {s['name']} | {str(s['version'])[:12]} | {s['registry']} | {s['licence']} | {s['language']} | "
                  f"{s['used']} | {'yes' if s['run'] else 'no: ' + s['why']} |")
    md += ["", "## 2. Results", "",
           "Compared: patients both give a result for. Differences: patients whose results differ by more than "
           "1e-12 relative, or, for an implementation that rounds, whose result differs from ours rounded the same "
           "way. Explained by: the change to our code under which no difference remains.", "",
           "| Implementation | Score | Patients | Compared | It refuses | Differences | Largest rel. difference | "
           "Class | Explained by (differences then) |", "|---|---|---:|---:|---:|---:|---:|---|---|"]
    for r in results:
        alt = r["alternatives"].get(r["explained_by"]) if r["explained_by"] else None
        rel = f"{r['max_rel']:.1e}" if r.get("max_rel") is not None else f"(abs {r['max_abs']:.1e})"
        md.append(f"| {src[r['id']]['name']} | {r['score']} | {r['patients']:,} | {r['both']:,} | {r['they_missing']:,} | "
                  f"{differences(r):,} | {rel} | {r['kind']} | "
                  + (f"{r['explained_by'].replace('_', ' ')} ({differences(alt)})" if alt else "–") + " |")
    md += ["", "## 3. Classification", ""]
    for r in results:
        md.append(f"- **{src[r['id']]['name']}, {r['score']}** ({r['kind']}): {r['text']}"
                  + (f"; refuses {r['refuses']}" if r.get("refuses") else "") + ".")
    pairs = {(r["id"], {"prevent_is": "prevent", "acribis": "smart_reach"}.get(r["id"], r["score"])): r["kind"]
             for r in results}
    dep = sorted(k for k, v in pairs.items() if v == "departs")
    md += ["", f"Implementation-score pairs: {len(pairs)} (the six PREVENT outputs and two SMART-REACH outputs "
           f"counted once each); {len(dep)} compute a different model inside the publication's range: "
           + "; ".join(f"{src[i]['name']} ({s})" for i, s in dep) + "."]
    (HERE / "REPORT.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if sys.argv[1:] else None)
