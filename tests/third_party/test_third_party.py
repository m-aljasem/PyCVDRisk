"""Comparisons with third-party implementations run unmodified (reference/third_party/REPORT.md).

The outputs saved in reference/third_party/fixtures are compared with this package. An implementation classed as
agreeing must agree on every patient both compute (after its own rounding); one classed otherwise must differ, and
the named change to our code must remove every difference.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[2] / "reference" / "third_party"
spec = importlib.util.spec_from_file_location("third_party_report", HERE / "report.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
RUNS = {(r[0], r[1]): r for r in R.RUNS}


def differences(r):
    return r["differ_after_rounding"] if "rounded" in r else r["differ_1e-12"]


@pytest.mark.parametrize("key", list(RUNS), ids=["__".join(k) for k in RUNS])
def test_matches_third_party_package(key):
    ident, score, pop, rnd, _, alts = RUNS[key]
    c = R.CLASSES[key]
    rows, ours = pop()
    theirs = pd.read_csv(HERE / "fixtures" / f"{ident}__{score}.csv").fillna({"error": ""})
    assert (theirs.id.to_numpy() == rows.id.to_numpy()).all()
    r = R.compare(ident, score, ours, theirs, rnd)
    assert r["both"] > 0.6 * r["patients"] and r["we_missing"] == 0
    assert bool(r["they_missing"]) == bool(c.get("refuses"))
    if c["explained_by"] is None:
        assert differences(r) == 0
    else:
        assert differences(r) > 0
        assert differences(R.compare(ident, score, alts[c["explained_by"]](), theirs, rnd)) == 0


def test_pyascvd_gives_100_percent_to_treated_african_american_women():
    p = pd.read_csv(R.REF / "pce/fixtures/patients.csv")
    t = pd.read_csv(HERE / "fixtures/pyascvd__pce.csv").value
    g = (p.sex == "female") & (p.race == "african_american") & (p.bp_treated == 1) & t.notna()
    assert g.sum() > 1000 and (t[g] == 1).all() and (t[~g & t.notna()] < 1).all()


def test_third_party_refusals_are_the_stated_regions():
    p = pd.read_csv(R.REF / "pce/fixtures/patients.csv")
    for ident in ("precisa", "cerner", "brandones_ascvd", "pyascvd"):
        na = pd.read_csv(HERE / f"fixtures/{ident}__pce.csv").value.isna()
        assert ((p.age[na] > 79) & (p.age[na] < 80)).all() and na.sum() == ((p.age > 79) & (p.age < 80)).sum()
    f = pd.read_csv(R.REF / "framingham/fixtures/patients.csv")
    na = pd.read_csv(HERE / "fixtures/cvd_risk_scores__framingham_lab.csv").value.isna()
    assert (f.age[na] == 30).all() and na.sum() == (f.age == 30).sum()


def test_sources_pin_a_version_licence_and_checksum():
    import yaml
    for s in yaml.safe_load((HERE / "sources.yaml").read_text()):
        assert s["licence"] and s["version"] and len(s["sha256"]) == 64 and s["url"].startswith("https://")
        assert s["run"] or s.get("why")
        if s["run"]:
            assert np.any([k[0] == s["id"] for k in RUNS]), s["id"]
