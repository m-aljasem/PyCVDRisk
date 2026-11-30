"""Build reference/af/REPORT.md. Run from repo root: python reference/af/report.py

The three scores are sums of published points; the evidence is each paper's definition (level C),
checked rule by rule, plus Gage's worked example. The rule text quoted below is checked to occur in
the PDF text, so a quote cannot drift from the source.
"""

from __future__ import annotations

import datetime as dt
import logging
import csv
import itertools
import re
import subprocess
from pathlib import Path

import pypdf

from cvd_risk import cha2ds2_va, cha2ds2_vasc, chads2, has_bled

HERE = Path(__file__).parent
logging.getLogger("pypdf").setLevel(logging.ERROR)  # font warnings, irrelevant to text


def text(name):
    t = " ".join(p.extract_text() or "" for p in pypdf.PdfReader(HERE / "source" / name).pages)
    return re.sub(r"\s+", " ", t.replace("/H11350", ">="))


C0 = {"age": 50, "heart_failure": 0, "hypertension": 0, "diabetes": 0, "stroke_tia": 0}
V0 = {"age": 50, "sex": "male", "heart_failure": 0, "hypertension": 0, "diabetes": 0, "stroke_tia_te": 0, "vascular_disease": 0}
H0 = {"age": 50, "hypertension": 0, "abnormal_renal": 0, "abnormal_liver": 0, "stroke": 0, "bleeding": 0, "labile_inr": 0,
          "drugs": 0, "alcohol": 0}

# (paper, quote that must occur in its text, function, changes from the all-zero patient, expected score)
RULES = [
    ("gage2001.pdf", "adding 1 point each for any of the following—recent CHF, hyper- tension, age 75 years or older, and DM—and 2 points for a history of stroke or TIA",
     chads2, [({"heart_failure": 1}, 1), ({"hypertension": 1}, 1), ({"age": 74.9}, 0), ({"age": 75}, 1),
              ({"diabetes": 1}, 1), ({"stroke_tia": 1}, 2),
              ({"heart_failure": 1, "hypertension": 1, "age": 80, "diabetes": 1, "stroke_tia": 1}, 6)]),
    ("gage2001.pdf", "an 82-year-old (+1) patient who had hypertension (+1) and a prior stroke (+2) would have a CHADS2 score of 4",
     chads2, [({"age": 82, "hypertension": 1, "stroke_tia": 1}, 4)]),
    ("lip2010.pdf", "C ongestive heart failure/LV dysfunction 1 H ypertension 1 A ge >= 75 y 2 D iabetes mellitus 1 S troke/TIA/TE 2",
     cha2ds2_vasc, [({"heart_failure": 1}, 1), ({"hypertension": 1}, 1), ({"age": 75}, 2), ({"diabetes": 1}, 1),
                    ({"stroke_tia_te": 1}, 2), ({"vascular_disease": 1}, 1), ({"age": 64.9}, 0), ({"age": 65}, 1),
                    ({"age": 74.9}, 1), ({"sex": "female"}, 1),
                    ({"age": 80, "sex": "female", "heart_failure": 1, "hypertension": 1, "diabetes": 1,
                      "stroke_tia_te": 1, "vascular_disease": 1}, 9)]),
    ("lip2010.pdf", "A ge 65-74 y 1 S ex c ategory (ie female gender) 1", cha2ds2_vasc, []),
    ("pisters2010.pdf", "A Abnormal renal and liver function (1 point each) 1 or 2 S Stroke 1 B Bleeding 1 L Labile INRs 1 E Elderly 1 D Drugs or alcohol (1 point each) 1 or 2",
     has_bled, [({"hypertension": 1}, 1), ({"abnormal_renal": 1}, 1), ({"abnormal_liver": 1}, 1),
                ({"abnormal_renal": 1, "abnormal_liver": 1}, 2), ({"stroke": 1}, 1), ({"bleeding": 1}, 1),
                ({"labile_inr": 1}, 1), ({"age": 65}, 0), ({"age": 65.1}, 1), ({"drugs": 1}, 1), ({"alcohol": 1}, 1),
                ({"drugs": 1, "alcohol": 1}, 2),
                ({k: 1 for k in H0 if k != "age"} | {"age": 70}, 9)]),
    ("pisters2010.pdf", "elderly ( . 65 years)", has_bled, []),
]
BASE = {chads2: C0, cha2ds2_vasc: V0, has_bled: H0}

# Independent re-encoding of each paper's point table, written from the quotes above (not from af.py):
# (item, points if present). Age enters as (lower bound inclusive?, bound, points).
PAPER = {
    "chads2": ({"heart_failure": 1, "hypertension": 1, "diabetes": 1, "stroke_tia": 2},
               lambda a: 1 if a >= 75 else 0),                          # Gage: "age 75 years or older"
    "cha2ds2_vasc": ({"heart_failure": 1, "hypertension": 1, "diabetes": 1, "stroke_tia_te": 2,
                      "vascular_disease": 1, "female": 1},
                     lambda a: 2 if a >= 75 else 1 if a >= 65 else 0),  # Lip: ">=75 y" 2, "65-74 y" 1
    "has_bled": ({k: 1 for k in ("hypertension", "abnormal_renal", "abnormal_liver", "stroke", "bleeding",
                                 "labile_inr", "drugs", "alcohol")},
                 lambda a: 1 if a > 65 else 0),                         # Pisters: "elderly (>65 years)"
}
AGES = [40, 64, 64.9, 65, 65.1, 74, 74.9, 75, 75.1, 90]  # every cut point and both sides of it
FNS = {"chads2": chads2, "cha2ds2_vasc": cha2ds2_vasc, "has_bled": has_bled}


def enumerate_all():
    """Every combination of every item, at each age in AGES; returns {score: (rows, ours, paper)}."""
    out = {}
    for name, (items, age_pts) in PAPER.items():
        rows = []
        for age in AGES:
            for flags in itertools.product((0, 1), repeat=len(items)):
                r = dict(zip(items, flags)) | {"age": age}
                rows.append(r)
        for i, r in enumerate(rows):
            r["id"] = i
            r["paper"] = sum(items[k] * r[k] for k in items) + age_pts(r["age"])
        args = [{k: v for k, v in r.items() if k not in ("id", "paper")} for r in rows]
        for a in args:
            if "female" in a:
                a["sex"] = "female" if a.pop("female") else "male"
        ours = [float(FNS[name](**a)) for a in args]
        with open(HERE / "fixtures" / f"{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, ["id"] + list(args[0]))
            w.writeheader()
            w.writerows({"id": r["id"]} | a for r, a in zip(rows, args))
        out[name] = (rows, ours)
    return out


def read_ref(fname):
    p = HERE / "fixtures" / fname
    if not p.exists():
        return None
    with open(p) as f:
        return {int(r["id"]): float(r["score"]) for r in csv.DictReader(f)}


def main():
    texts = {f: text(f) for f in {r[0] for r in RULES}}
    L = ["# CHADS2, CHA2DS2-VASc, HAS-BLED: verification report", "",
         f"Generated by `reference/af/report.py`.", "",
         "Evidence level C (complete) + B: each paper's definition, checked rule by rule (section 1) and over",
         "every input combination (section 2), plus two independent implementations (section 3). The quoted",
         "definitions are matched against the PDF text by the script.", "", "## 1. Published rules", ""]
    n_ok = n = q_ok = 0
    for paper, quote, fn, cases in RULES:
        found = quote in texts[paper]
        q_ok += found
        L += [f"**{fn.__name__}** ({paper}): \"{quote}\" {'(found in PDF)' if found else '(NOT FOUND)'}", ""]
        if cases:
            L += ["| Inputs (others 0, age 50, male) | Score | Expected |", "|---|---:|---:|"]
        for change, want in cases:
            got = float(fn(**{**BASE[fn], **change}))
            n += 1
            n_ok += got == want
            L.append(f"| {change} | {got:g} | {want} |")
        L.append("")
    L += [f"{n_ok}/{n} cases give the published score; {q_ok}/{len(RULES)} quotes found in the PDFs.", "",
          "Notes: HAS-BLED's \"elderly\" is printed as \">65 years\" (age 65 scores 0). CHADS2's \"recent\" CHF",
          "and the HAS-BLED item definitions (renal: dialysis, transplant or creatinine >= 200 umol/L; alcohol",
          ">= 8 units/week) are the caller's judgement; the functions take flags.", ""]
    L += section_exhaustive()
    L += section_va()
    (HERE / "REPORT.md").write_text("\n".join(L) + "\n")
    print(f"cases {n_ok}/{n}; quotes {q_ok}/{len(RULES)}")
    assert n_ok == n and q_ok == len(RULES)


def section_exhaustive():
    ex = enumerate_all()
    root = HERE.parent.parent
    subprocess.run(["Rscript", "reference/af/run_reference.R"], cwd=root, check=True)
    subprocess.run(["python3", "-I", "reference/af/run_medcalc.py"], cwd=root, check=True)
    L = ["## 2. Exhaustive check against the papers' point tables (level C, complete)", "",
         "Every combination of every item, at ages " + ", ".join(f"{a:g}" for a in AGES) + " (each cut point",
         "and both sides of it), scored by the package and by an independent re-encoding of each paper's point",
         "table (`PAPER` in this script, written from the quoted definitions, not from `af.py`).", "",
         "| Score | Combinations | Package = paper | Score range | cliot 1.0.0 | MedCalc-Bench |", "|---|---:|---:|---|---:|---:|"]
    ok = True
    for name, (rows, ours) in ex.items():
        same = sum(o == r["paper"] for o, r in zip(ours, rows))
        cells = []
        for pkg in ("cliot", "medcalc"):
            ref = read_ref(f"{pkg}_{name}.csv")
            if ref is None:
                cells.append("not available")
                continue
            m = sum(ref[r["id"]] == o for o, r in zip(ours, rows))
            ok &= m == len(rows)
            cells.append(f"{m}/{len(rows)}")
        ok &= same == len(rows)
        L.append(f"| {name} | {len(rows)} | {same}/{len(rows)} | {min(ours):g}-{max(ours):g} | " + " | ".join(cells) + " |")
    L += ["", "## 3. Independent implementations (level B)", "",
          "- **cliot 1.0.0** (CRAN, N. Agarwal, 2025-11-30, GPL-3): `chads2_score`, `cha2ds2_vasc_score`,",
          "  `has_bled_score`, cut unmodified into `source/cliot/af_functions.R` (from",
          "  https://cran.r-project.org/src/contrib/cliot_1.0.0.tar.gz, sha256 83794e0c...19aa1bd)",
          "  and run by `run_reference.R`. Its HAS-BLED takes \"elderly\" as a flag, so its age rule is not",
          "  tested; we pass age > 65.",
          "- **MedCalc-Bench** (ncbi-nlp/MedCalc-Bench, commit 20b10f9, 2025-12-18; the NeurIPS 2024",
          "  benchmark's reference calculators): `cha2ds2_vasc_score.py`, `has_bled_score.py` and their",
          "  `age_conversion.py` helper vendored unmodified in `source/medcalc_bench/` (sha256 9c60a3dd...,",
          "  0f0e2062..., 8a9a02d4...), run by `run_medcalc.py` under `python3 -I`. It has no CHADS2. Its",
          "  HAS-BLED takes age (> 65) and alcoholic drinks per week (>= 8): our flag maps to 8 or 7 drinks.",
          "- RiskScorescvd 0.3.1 (vendored) has none of the three scores.", "",
          "Developer artefacts: the three scores were published only as point tables; no developer code and no",
          "official ESC/EHRA calculator was found, so level A does not apply.",
          "The package returns scores, not event rates, so the papers' per-score rate tables have nothing to",
          "be compared with. (cliot's printed annual rates are not Lip 2010's; we do not use them.)"]
    assert ok, "exhaustive or B check failed"
    return L


def section_va():
    """CHA2DS2-VA (2024 ESC guideline) against its definition and against CHA2DS2-VASc minus the sex point."""
    import itertools
    ages = [40, 64, 64.9, 65, 65.1, 74, 74.9, 75, 75.1, 90]
    n = ok = ok_minus = 0
    for age in ages:
        for f in itertools.product((0, 1), repeat=5):
            got = float(cha2ds2_va(age, *f))
            want = f[0] + f[1] + f[2] + 2 * f[3] + f[4] + (2 if age >= 75 else 1 if age >= 65 else 0)
            n += 1
            ok += got == want
            ok_minus += all(got == float(cha2ds2_vasc(age, s, *f)) - p for s, p in (("male", 0), ("female", 1)))
    import pandas as pd
    pts = pd.read_csv(HERE / "fixtures" / "cha2ds2_vasc.csv")
    male = pts[pts["sex"] == "male"]
    mine = cha2ds2_va(male["age"], male["heart_failure"], male["hypertension"], male["diabetes"],
                      male["stroke_tia_te"], male["vascular_disease"])
    va_ok = {k: int((pd.read_csv(HERE / "fixtures" / f"{k}_cha2ds2_vasc.csv").set_index("id").loc[male["id"], "score"].to_numpy()
                     == mine).sum()) for k in ("cliot", "medcalc")}
    L = ["## 4. CHA2DS2-VA (2024 ESC guideline)", "",
         "The 2024 ESC/EACTS atrial fibrillation guideline (Van Gelder et al., Eur Heart J 2024;45:3314-414,",
         "doi:10.1093/eurheartj/ehae176) recommends CHA2DS2-VA in place of CHA2DS2-VASc when no locally validated",
         "tool is available: CHA2DS2-VASc without the sex category. The guideline is not open access; the definition",
         "was read from the guideline authors' review (Europace 2024;26:euae298, doi:10.1093/europace/euae298,",
         "accepted manuscript at openaccess.sgul.ac.uk/id/eprint/117055, sha256",
         "d943639beecfe0dac1f97aeee1cf414b73f088f980b8c7a88c3885e5843306ab, not stored): \"congestive heart failure",
         "(one point), hypertension (one point), age >= 75 years (two points), diabetes mellitus (one point), prior",
         "stroke/transient ischaemic attack/arterial thromboembolism (two points), vascular disease (one point), and",
         "age 65-74 years (one point)\". `cvd_risk.cha2ds2_va` is a variant of `cha2ds2_vasc`, not a separate model.", "",
         f"Every combination of the five items at ages {', '.join(f'{a:g}' for a in ages)}: {ok}/{n} equal the",
         f"definition above; {ok_minus}/{n} equal CHA2DS2-VASc minus its sex point, for both sexes. Score range 0-8.",
         "", "**Level B through an identity.** CHA2DS2-VA is CHA2DS2-VASc with the sex category removed, so for",
         "every input it equals CHA2DS2-VASc scored as male. The 320 male rows of the 640 CHA2DS2-VASc combinations",
         "of section 3 are exactly the 320 CHA2DS2-VA inputs above, and cliot and MedCalc-Bench, run unmodified on",
         f"them, give CHA2DS2-VA: cliot {va_ok['cliot']}/320 and MedCalc-Bench {va_ok['medcalc']}/320 equal",
         "`cha2ds2_va` (`test_cha2ds2_va_equals_independent_implementations_with_sex_male`). No developer",
         "implementation exists (level A does not apply).", ""]
    assert ok == n == ok_minus
    return L


if __name__ == "__main__":
    main()
