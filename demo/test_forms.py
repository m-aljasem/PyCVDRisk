"""Every model variant runs with its default inputs and gives a finite number."""

import math

import numpy as np
import pytest

from forms import FORMS


@pytest.mark.parametrize("slug,variant", [(s, v) for s, vs in FORMS.items() for v in vs],
                         ids=lambda x: x if isinstance(x, str) else x.label)
def test_defaults_give_a_result(slug, variant):
    args = {f.name: f.default for f in variant.fields} | variant.fixed
    value = float(np.asarray(variant.fn(**args), dtype=float).ravel()[0])
    assert math.isfinite(value)
    for f in variant.fields:
        if f.kind == "choice":
            assert f.default in f.options


def test_every_website_model_has_a_form():
    import json
    from pathlib import Path
    data = json.loads((Path(__file__).parents[1] / "website" / "data" / "models.json").read_text())
    assert {m["slug"] for m in data["models"]} == set(FORMS)


@pytest.mark.parametrize("variant", [v for vs in FORMS.values() for v in vs if v.output in ("percent", "band")],
                         ids=lambda v: v.label)
def test_percent_and_band_outputs_are_in_range(variant):
    value = float(np.asarray(variant.fn(**{f.name: f.default for f in variant.fields} | variant.fixed)).ravel()[0])
    assert 0 <= value <= 100 if variant.output == "percent" else value in range(len(variant.labels))


# Scores added under the protocol: the demo entry gives the package's value for three fixed patients.
# Each patient is the full keyword set of the package call; the demo sees only its fields plus its fixed arguments.
_P = dict(sex="male", total_chol=5.5, hdl_chol=1.3, sbp=140, smoker=1, diabetes=0)
PATIENTS = {
    "atria_stroke": [dict(age=a, sex=s, prior_stroke=p, diabetes=d, heart_failure=1, hypertension=1, proteinuria=0,
                          egfr_lt45_or_esrd=e) for a, s, p, d, e in ((60, "male", 0, 0, 0), (78, "female", 0, 1, 1), (88, "male", 1, 1, 0))],
    "atria_bleeding": [dict(age=a, anemia=n, severe_renal=r, prior_hemorrhage=h, hypertension=1)
                       for a, n, r, h in ((60, 0, 0, 0), (78, 1, 0, 1), (80, 1, 1, 1))],
    "orbit": [dict(age=a, reduced_hemoglobin=h, bleeding_history=b, egfr_lt60=e, antiplatelet=p)
              for a, h, b, e, p in ((60, 0, 0, 0, 0), (78, 1, 0, 1, 0), (80, 1, 1, 1, 1))],
    "crusade": [dict(hematocrit=h, crcl=c, heart_rate=r, sex=s, heart_failure=f, vascular_disease=1, diabetes=d, sbp=b)
                for h, c, r, s, f, d, b in ((42, 100, 70, "male", 0, 0, 130), (33, 45, 105, "female", 1, 1, 95),
                                            (37, 20, 125, "female", 0, 1, 190))],
    "mesa_chd": [dict(age=a, sex=s, race=r, diabetes=0, smoker=1, total_chol=5.2, hdl_chol=1.2, lipid_meds=0, sbp=135,
                      bp_meds=1, family_history=1, cac=c)
                 for a, s, r, c in ((50, "male", "white", 0), (65, "female", "chinese", 120), (75, "male", "hispanic", 400))],
    "pce_revised": [dict(_P, age=a, sex=s, race=r, bp_treated=t, diabetes=d)
                    for a, s, r, t, d in ((45, "male", "white", 0, 0), (60, "female", "african_american", 1, 1),
                                          (75, "male", "african_american", 1, 0))],
    "globorisk_lac": [dict(age=a, sex=s, sbp=150, smoker=1, country=c, year=2020, total_chol=5.8, diabetes=d, lac=True,
                           version="lab") for a, s, c, d in ((45, "male", "BRA", 0), (60, "female", "MEX", 1), (70, "male", "ARG", 0))],
    "china_ascvd_flowchart": [dict(age=a, sex="male", total_chol=t, ldl_chol=l, hdl_chol=0.9, hypertension=h, smoker=1,
                                   diabetes=0, ckd=0, sbp=145, dbp=90, bmi=27)
                              for a, t, l, h in ((40, 4.5, 2.8, 0), (50, 5.8, 3.6, 1), (60, 7.5, 5.0, 1))],
    "sg_frs_2023": [dict(_P, age=a, sex=s, ethnicity=e, bp_treated=t)
                    for a, s, e, t in ((40, "male", "chinese", 0), (55, "female", "malay", 1), (70, "male", "indian", 1))],
}


@pytest.mark.parametrize("slug", sorted(PATIENTS))
def test_protocol_scores_match_the_package(slug):
    import inspect
    import cvd_risk as cr
    lac = slug == "globorisk_lac"
    variants = [v for v in FORMS[slug] if v.fixed.get("version", "lab") == "lab"]
    assert variants and all(v.fn is (cr.globorisk if lac else getattr(cr, v.fn.__name__)) for v in variants), slug
    for v in variants:
        names = {f.name for f in v.fields}
        for p in PATIENTS[slug]:
            p = {k: x for k, x in p.items() if k in inspect.signature(v.fn).parameters and (k != "cac" or k in names)}
            expected = np.asarray(v.fn(**p), dtype=float)  # the package call the patient describes
            got = np.asarray(v.fn(**({k: p[k] for k in names} | v.fixed)), dtype=float)  # what the demo sends
            np.testing.assert_array_equal(got, expected, err_msg=f"{slug} {v.label} {p}")
            assert np.isfinite(got).all(), (slug, p, got)
