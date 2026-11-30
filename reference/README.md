# Verification status

Each score lives in `src/cvd_risk/<family>/`; its evidence lives here.
Regenerate any family: `python reference/<family>/make_patients.py`,
`Rscript reference/<family>/run_reference.R` (QRISK3: `python reference/qrisk3/run_reference.py`
then `Rscript reference/qrisk3/run_reference_cran.R`), `python reference/<family>/report.py`.
Japanese scores vs the R package Jcvrisk: `python reference/jcvrisk/make_patients.py`,
`Rscript reference/jcvrisk/run_jcvrisk.R` (`jcvrisk/REPORT.md`).

| Score | Status | Reference | Evidence | Report |
|---|---|---|---|---|
| SCORE2 | verified; 1,532/1,536 official chart cells within printed precision (1,529 exact) | ESC 2021 guideline charts (4 regions); RiskScorescvd 0.3.1 (R); paper worked example | A + B + C | `score2/REPORT.md` |
| SCORE2-OP | verified; 1,024/1,024 official chart cells within printed precision (852 exact) | ESC 2021 guideline charts = authors' supplement print; RiskScorescvd 0.3.1 | A + B | `score2/REPORT.md` |
| SCORE2-Diabetes | verified; U-Prevent calculator 21/22 displayed values (the other 0.0003 points from a rounding edge; its form accepts ages 55-90 only); 7/8 printed worked examples (1 misprint documented) | U-Prevent (browser run by the owner); RiskScorescvd 0.3.1; paper worked examples | A + B + C | `score2/REPORT.md` |
| SCORE2 Asia-Pacific | verified; 1,535/1,536 official chart cells exact (1 print slip) | authors' charts (Figure 3, 4 regions); RiskScorescvd 0.3.1 | A + B | `score2/REPORT.md` |
| Globorisk (lab, office, fatal) | verified | authors' R package 1.0.2 | A | `globorisk/REPORT.md` |
| SCORE2-CKD (eGFR, ACR, dipstick add-ons) | verified; 1 reference bug found; the developers' calculator drops the SCORE2-OP eGFR >= 90 term | CKD-PC online calculator (568 add-on values, eGFR and ACR add-ons; 71 patients); supplement worked example; RiskScorescvd 0.3.1 | A + C + B | `score2_ckd/REPORT.md` |
| PREVENT (5 models x 10/30 y x 5 outcomes) | verified; coefficients from primary source; AHA online calculator 189/189 displayed risks (34 patients; base, UACR, HbA1c and full equations) | AHA online calculator (browser run by the owner); authors' worked examples (100 values); preventr 0.12.2 | A + C + B | `prevent/REPORT.md` |
| WHO 2019 (lab, non-lab; 21 regions, 190 countries, 1990-2017) | verified | all 44,100 official chart cells; WHORiskCalculator 1.1.0 | A (charts) + B | `who2019/REPORT.md` |
| QRISK2-2014 | verified; module is LGPL-3.0 | ClinRisk C source compiled unmodified, incl. its input validation | A | `qrisk2/REPORT.md` |
| QRISK3-2017 | verified; module is LGPL-3.0 (see below) | ClinRisk C source compiled unmodified; QRISK3 0.6.0 (R) | A + B | `qrisk3/REPORT.md` |
| Pooled Cohort Equations 2013 | verified; 46/46 values vs Table A; official ACC calculator code run on 20,000 patients: identical equations (max rel diff < 1e-12 with its constants), its 14 extra-decimal constants shift risk by up to 0.49 points (12 patients cross 7.5%) | ACC CVD Risk Estimator+ JS (run); guideline worked example; CVrisk 1.2.1; PooledCohort 0.0.2 | A + C + B | `pce/REPORT.md` |
| Framingham 2008 (lab, BMI) | verified; 32/32 values vs paper | FHS calculator spreadsheets; paper worked examples; CVrisk 1.2.1 | A + C + B | `framingham/REPORT.md` |
| SCORE 2003 (total-cholesterol model) | verified; 22/22 values vs paper; 798/800 chart cells within printed precision | official charts (Figs 1-2) | A | `score/REPORT.md` |
| SMART-REACH (10-year risk, CVD-free life expectancy) | verified; 24/24 coefficients vs calculator; calculator life-expectancy defect found | authors' calculator spreadsheet recalculated by LibreOffice | A | `smart_reach/REPORT.md` |
| LIFE-CVD2 (lifetime risk, life expectancy, treatment benefit) | verified; 36/36 coefficients vs supplement; 7,167/7,168 chart cells; centring and chart inputs inferred and pinned by the charts | authors' charts (Appendix 1, 16 charts) | A | `life_cvd2/REPORT.md` |
| DIAL2 core model | verified; 56/56 coefficients vs supplement (Word and PDF); U-Prevent calculator 58/60 displayed values (20 patients; 2 mis-copied); 6/6 printed values | U-Prevent (browser run by the owner); paper worked examples (Figure 3) | A + C | `dial2/REPORT.md` |
| SMART2 (10-year recurrent ASCVD risk) | verified; coefficients, baselines and region ratios from Supplementary Table 2; U-Prevent calculator 50/50 comparable patients (2 runs; 2 more use treatment options outside SMART2); SBP per 10 mmHg and a missing constant of 0.211 recovered from the calculator | U-Prevent (browser run by the owner); Hageman 2022 Supplementary Table 2 | A | `smart2/REPORT.md` |
| Reynolds Risk Score (model B, women and men) | verified; 19/19 formula terms vs PDFs; 17/17 worked examples within printed precision (14 exact) | Ridker 2007 (Table 6); Ridker 2008 (Clinical Examples) | C | `reynolds/REPORT.md` |
| FINRISKI 2.0 (CHD, stroke, combined) | 4/4 equations vs Table 1; official calculator: 300 patients, 560 values at max rel diff 3e-16 (40 more floored by the calculator's display at its optimal profile); replaces FINRISK 2016 | Duodecim calculator (server, run by the owner); Vartiainen 2020 Table 1 | A + C | `finrisk/REPORT.md` |
| ADRS (Abu Dhabi 2024; ASCVD, CAD, stroke) | 32/32 terms: Data S1 syntax = Table 2; GFR mean, MAP and stroke mean score checked against Table 1 | JAHA 2024 Table 2, Data S1 (PMC11681588) | C (weak) | `adrs/REPORT.md` |
| PREDICT (NZ): 2018 primary prevention, BMI, VARIANZ policy, T2D, bleeding, post-CVD, post-ACS | verified; coefficients identical to the authors' R source (7/7 models); authors' R code run unmodified: 21,000 patients, max diff 5e-13; 49/49 paper rows; 2/2 worked examples | PredictRiskScores 0.9 (VIEW team); Pylypchuk 2018; Selak 2019 | A + C | `predict/REPORT.md` |
| ASSIGN 1.0 and 2.0 | verified; v2.0 **official calculator: 200/200 displayed scores reproduced**, its 32 constants equal ours; v1.0 constants vs the 2007 appendix; printed 0.2286 is a typo (calculator uses 0.22286) | Woodward 2007; Welsh 2025; rightdecisions.scot.nhs.uk | A (v2), C (v1) | `assign/REPORT.md` |
| PROCAM 2007 (coronary Weibull score, men and women; stroke score) | verified; 50/50 Table 2 bands, 95/95 rows of Tables 3-4, 39/39 Table 7 values vs PDF; 1 printed overlap (Table 4, women 46) and the "<" boundaries documented; replaces PROCAM 2002 | Assmann 2007 (Tables 2-7) | C | `procam/REPORT.md` |
| REGICOR (Wilson 1998 + Girona calibration, Rev Esp Cardiol 2003) | **official charts reproduced for men** (198/200, misses within 0.01 points); women within 1 point in every cell (their 65-74 panel repeats 55-64); Wilson Table 6 verbatim; Rev Esp Table 1 18/19 rows (men's optimal-BP sign differs, Wilson followed); 40/40 bands; Wilson and Rev Esp worked examples | Wilson 1998 (Table 6, Appendix); Marrugat, Rev Esp Cardiol 2003 (Table 1, Appendix); official charts (regicor.cat) | A + C | `regicor/REPORT.md` |
| CUORE Project individual score (Italy 2007) | verified; **official ISS calculator: 300/300 displayed values reproduced** with Table 2's printed coefficients; it rounds the mean of its two SBP readings half to even; 13/14 Table 2 hazard ratios (the men's HDL HR 1.60/0.60 is misprinted; beta -0.013 gives 1.20/0.83) | Giampaoli 2007 (Ital J Public Health; Tables 1-2); ISS online calculator (progettocuore.medisoft.it) | A + C | `cuore/REPORT.md` |
| China-PAR (2016) | verified; **official calculator: 550/550 displayed values reproduced**; coefficients recovered within 0.005 of the printed ones (a seed-0 set matched 144/150 held-out patients, 6 off by 0.1 at a rounding edge); printed 2-decimal coefficients miss it by up to 12.7 points; Table 2 differs from the calculator in 5/8 values | Yang 2016 (Circulation; Suppl Tables 1-2, Table 2); cvdrisk.com.cn (National Center for Cardiovascular Diseases) | A + C | `china_par/REPORT.md` |
| Suita score 2014 (TC and LDL sheets, with CKD) | verified; LDL sheet = 10 x beta for every entry; TC sheet 3 entries differ from 10 x beta (HDL >= 60, CKD 4-5, first age band; documented); one baseline survival fits every row of both probability tables; 2 web calculators of the JAS 2017 adaptation equal the LDL sheet on every shared item | Nishimura 2014 (J Atheroscler Thromb; Tables 3-5); calculator.jp, dataclock.jp | C (+ partial B) | `suita/REPORT.md` |
| Suita CVD risk model 2020 (stroke or CHD; with/without ECG) | verified; points = 10 x beta 40/40; Table 4 bands as printed (not reproducible from S10 alone, documented); Jcvrisk same band for 2,409/2,416 and 2,411/2,416 (its SBP 139 / DBP 89 gap) | Nakai 2020 (J Atheroscler Thromb; Tables 3-4); Jcvrisk 0.1.3 (R) | C (+ partial B) | `suita_cvd/REPORT.md` |
| Hisayama 2022 (ASCVD; equation, non-HDL variant, point score) | verified; points = weight / 0.144 18/18; point constant and both equation constants checked; Jcvrisk 2,702/2,702 (1e-12); ecg.watson.jp (JAS 2022 chart) 79/80 cells; Fig. 1 risk table departs from the stated formula (documented) | Honda 2022 (J Atheroscler Thromb; Table 2, Fig. 1, Suppl Tables 1-4); Jcvrisk 0.1.3; ecg.watson.jp | C + B | `hisayama/REPORT.md` |
| EPOCH-JAPAN 2021 (CHD, stroke, CVD death) | verified; worked examples 2/2 (sums and risks); Jcvrisk stroke and CVD 2,416/2,416 (1e-12); Jcvrisk CHD uses ln TC for ln TC/HDL (documented) | Li 2021 (J Atheroscler Thromb; Table 2, Suppl Table 2); Jcvrisk 0.1.3 | C + B | `epoch_japan/REPORT.md` |
| JALS score 2019 (stroke, AMI, composite, CVD death; with/without AF) | verified; points = 10 x log2 IRR 174/176 (2 at a rounding edge); Table 6 constants recovered: 257/260 five-year, 235/260 ten-year values, rest within 0.01; worked example; no risk table for the models without AF; Jcvrisk departs from the paper (documented) | Harada 2019 (Hypertens Res; Tables 2-6) | C | `jals/REPORT.md` |
| WHO/ISH charts 2007 (14 subregions, with/without cholesterol) | verified; WHO's charts for the 14 subregions read cell by cell: 10,752/10,752 cells; AFRO and SEAR pocket guidelines 1,536/1,536 each; whoishRisk 1.0 run unmodified: 20,000/20,000 patients; the guideline's sample chart for SEAR-D (Annex 3) differs from the regional charts in 3 cells (regional charts followed); EMR-B sample chart 128/128 | WHO 14-subregion charts; AFRO and SEAR pocket guidelines; guideline's 2 printed charts; whoishRisk 1.0 (R) | A (charts) + B | `who_ish/REPORT.md` |
| HEART | verified; 18/18 published rules | Melki & Jernberg 2013 (Table 1, Methods); RiskScorescvd 0.3.1 | C + B | `heart/REPORT.md` |
| CHADS2, CHA2DS2-VASc, CHA2DS2-VA, HAS-BLED | verified; 32/32 published rules, definitions quoted from the PDFs | Gage 2001; Lip 2010; Pisters 2010; 2024 ESC AF guideline (CHA2DS2-VA, 320/320 combinations) | C | `af/REPORT.md` |
| TIMI UA/NSTEMI | verified; 11/11 published rules | Antman 2000 (Table 1); RiskScorescvd 0.3.1 | C + B | `timi/REPORT.md` |
| EDACS | verified; 29/29 published rules | Than 2014 (Box 3); RiskScorescvd 0.3.1 | C + B | `edacs/REPORT.md` |
| GRACE in-hospital, 6-month | verified; 78/78 bands vs the printed nomograms; worked-example discrepancy confirmed by the authors (table correct); 6-month score equals the developers' GRACE tool (2004/2013 builds, archived) on all 87,808 band combinations; the tool's in-hospital score is a different, later nomogram | Granger 2003 (Fig 4); Eagle 2004 (Fig 2); developers' ACS Risk Model tool | 6-month A + C; in-hospital C | `grace/REPORT.md` |
| GRACE 2.0 (1- and 3-year death, death or MI; full and substituted) | verified; developers' calculator code (acs_risk2, archived) run unmodified: 24,572/24,572 displayed values (6,143 dropdown combinations x 4 outcomes), its 836 lookup values reproduced, its grace.js to 1e-15 and its 4 worked examples; 24/24 hazard ratios of Fox 2014 Table 2 | developers' GRACE 2.0 calculator; Fox 2014 (Table 2) | A + C | `grace2/REPORT.md` |
| ATRIA bleeding | verified; 32/32 combinations against Table 3's points; range 0-10 | Fang 2011 (Table 3) | C | `atria/REPORT.md` |
| ATRIA stroke | verified; age points at every band edge, with and without prior stroke; ranges 0-12 and 7-15 over 2,560 combinations | Singer 2013 (Table 3) | C | `atria/REPORT.md` |
| ORBIT bleeding | verified; 32/32 combinations against Table 2's footnote; totals 0-7 | O'Brien 2015 (Tables 2-4) | C | `orbit/REPORT.md` |
| CRUSADE bleeding | verified; every band of Table 4 at both edges | Subherwal 2009 (Table 4) | C | `crusade/REPORT.md` |
| MESA CHD (with and without CAC) | verified; formula re-derived from Table 2; binary terms equal their printed hazard ratios; developers' calculator not yet entered | McClelland 2015 (Table 2) | C | `mesa/REPORT.md` |
| China ASCVD flowchart (2023 lipid guideline) | verified; 21/21 chart cells at both column edges; direct criteria, lifetime step and secondary-prevention rule | Li 2023 (Figure 1) | C | `china_ascvd/REPORT.md` |
| SG-FRS-2023 (equation and point sheets) | verified; Equation 2 re-derived from Table 2 for 576 profiles; point-sheet totals; ethnic hazard ratios of Tables A2 and A4 at 48/48 cells within rounding | Lim 2023 report (Table 2, Appendix A); ACE resource | C | `sg_frs/REPORT.md` |
| Revised PCE (Yadlowsky 2018, corrected) | verified; developers' calculator formula (app.R, commit b9520df): 5,000/5,000, max rel diff 1.1e-15; corrected tables 2/2 worked examples, 20/20 Table 2 risks; preventr 0.12.2 and PooledCohort 0.0.2 use the uncorrected intercepts and race coefficients | developers' repository; preventr 0.12.2; PooledCohort 0.0.2 | A + C | `pce_revised/REPORT.md` |
| Globorisk-LAC (lab, office) | verified; developers' R package, commit ea83370: 5,000 patients x 2 versions, max rel diff 3.4e-13; release 1.0.2: lab 5,000/5,000, office departs for women (fixed in ea83370); Table 3 terms and worked example | developers' R package; CC-LAC 2022 (Table 3) | A + C | `globorisk/REPORT_LAC.md` |
| Aus CVD Risk Calculator (AUS-PREDICT 2023; general and diabetes equations) | implemented, **not exported** (licence, owner action 20); developers' calculator code run unmodified: 6,000/6,000 displayed values (max rel diff 1.6e-7, its e = 2.718282); 16/16 Box 5 recalibration factors, centring values = Box 1/6 means | Heart Foundation calculator (cvdcheck.org.au, bundle archived); Paige 2025 (Med J Aust; Boxes 1, 5, 6) | A + C | `auscvd/REPORT.md` |

Other published implementations of these scores (npm, PyPI, GitHub), run unmodified on the same patients and
compared with this package: `third_party/REPORT.md`.

## Owner actions needed

1. **QRISK licence** — the papers do not print the full models, so
   `src/cvd_risk/qrisk2/` and `src/cvd_risk/qrisk3/` are built from ClinRisk's LGPL C code and are themselves
   LGPL-3.0-or-later (licence texts in that folder); the rest stays MIT. If you
   want the whole package MIT, ask ClinRisk for written permission; otherwise
   declare the package licence as `MIT AND LGPL-3.0-or-later`.
2. **Reynolds Risk Score — done** (papers added). v1's coefficients did not match the
   published formula; v2 follows the papers. Evidence is level C only (worked examples).
3. **SMART2 — done; optional confirmation from the authors (Hageman, Dorresteijn, Visseren; UMC Utrecht).**
   The supplement's Table S2 does not reproduce U-Prevent as printed: the SBP coefficient is per 10 mmHg,
   and the linear predictor needs a further 0.211 (0.2104-0.2111 fits all 30 round-1 patients), which
   equals -ln(0.81), the antithrombotic offset. Both recovered from two U-Prevent runs (see
   `smart2/REPORT.md`).
4. **SMART-REACH — optional note to the authors.** Their calculator's life expectancy is wrong
   whenever a person's yearly risks sum to more than 1 at some age (see `smart_reach/REPORT.md`
   section 3); in some cases it is below the person's current age.
5. **LIFE-CVD2 — optional note to the authors.** In all 16 charts of Appendix 1 the row
   "age 65-69, SBP 100-119" is computed at age 62 instead of 67 (see `life_cvd2/REPORT.md`). The
   supplement also does not state the predictor centring or the chart HDL/LDL values; the report
   shows which values the charts imply.
6. **DIAL2 — optional note to the authors.** Figure 3B is reproduced with eGFR 90, not the 70 in
   its caption and the text (see `dial2/REPORT.md`). U-Prevent run done (level A); re-read the life
   expectancy of patients 18 and 19 by hand (the browser assistant copied the previous patient's).
7. **Dropped by the owner:** models older than about two decades are not pursued further (QRISK1).
   Implemented ones stay as they are. (The WHO/ISH regional charts were since read in full: `who_ish/REPORT.md`.)
8. **Sources still blocked, please add to `Formulas/` or Zotero.**
   - **SMART (2013):** Dorresteijn, Heart 2013, online supplements 2 (calculation sheet) and 6
     (baseline survival and centring). The paper gives only the coefficients.
   - **QRISK4:** the software is available only under an academic licence from Oxford University
     Innovations.
   - **Group 2 papers (from v1):** Progetto Cuore, Jackson Heart, ARIC, CARDIA,
     Singapore, Malaysian, Gulf RACE, Dundee, Cambridge, EPIC-Norfolk, Heinz Nixdorf, Rotterdam,
     INTERHEART, D:A:D, RISC, New Zealand. Europe PMC lists none as open access.
   - **GRACE 2.0: done** from the developers' calculator code (`grace2/REPORT.md`).
9. **Redistribution of `reference/*/source/`: done.** The papers and their PDF or Word supplements are not
   in the repository; each `source/SOURCES.md` lists them with their DOI or archived URL and SHA-256. Calculator
   code and pages, and third-party code such as `who_ish/source/whoishRisk/` (GPL-3), are kept.
10. **GRACE: done.** In Granger 2003 Figure 4, both worked examples score a
    value on a band's printed lower edge in the band below (SBP 100: 53, not 43; creatinine 0.4: 1,
    not 4), and example 1's terms add to 195, not 196. The package follows the printed table, and the
    authors confirmed the table is correct (personal communication).
11. **REGICOR — done.** Switched to the full-precision function of the official charts (Wilson 1998 + Rev Esp
    Cardiol 2003). Optional note to the REGICOR authors: Rev Esp Cardiol Table 1 prints men's optimal blood
    pressure as +0.0023 (Wilson: -0.00226), the Appendix step "4.496 - 3.489 = 0.986" should read 1.007, and the
    women's 65-74 chart panel is identical to 55-64. Optional: the shiny app (regicor.shinyapps.io/regicor2) for a
    continuous check of women.
12. **PCE — done** (ACC code run).
13. **PREDICT papers.** The Zotero attachment for Pylypchuk 2021 (Lancet, diabetes) is a different article
    (Cacciari, *Nomes de lugar: confim*, JSTOR). Please replace it. Mehta 2018 (VARIANZ, IJE) and Poppe 2017/2019
    (Heart; post-CVD, post-ACS) would let those models be checked against print too.
14. **PREDICT: optional note to the VIEW team** listing the R defects in `predict/REPORT.md` section 4
    (integer-sequence BMI/HbA1c/creatinine bands, `sex` case in the post-event models, the `acr` scoping bug).
15. **ADRS: optional note to the authors.** Ask them to confirm the cohort GFR mean (111.4, derived from
    Table 1), which of the two stroke formulas in Data S1 is intended, and for a few calculated risks.
16. **PREVENT: accept the AHA source-code licence.** The official PREVENT code is in a private GitHub repository
    (AHA-DS-Analytics/PREVENT), released free to researchers after accepting the licence at heart.org/PREVENT.
    With it, PREVENT can be run against the official code at full precision; level A is already reached through
    the AHA online calculator (189/189 displayed risks), which refuses automated requests.
17. **FINRISK — done** (official calculator run, 300 patients). The package now implements FINRISKI 2.0
    (Vartiainen, Suomen Lääkärilehti 2020;75:2778), the calculator's model. FINRISK 3.0 (Elonheimo, Eur J Public
    Health 2025;35 Suppl 4:ckaf161.018; Fine-Gray, LDL option, 30-year risk) is a conference abstract without
    coefficients; the calculator (en-GB and fi-FI are the same questionnaire and API) took total
    cholesterol only, gave 10-year risk only, and matched 2.0 to 3e-16, so it still ran 2.0. Re-run
    `finrisk/run_calculator.py` before submission; if values change, 3.0 has gone live and needs its paper.
18. **PROCAM 2007 — done** (paper added; the package now implements its point scores). Optional
    question for the Assmann-Stiftung: the paper's annex with the full Weibull function (not printed), whether
    Tables 3-4's "<" means "<=", and the overlapping Table 4 row (women 46: "63-69" and ">= 68").
19. **SCORE2-CKD: question for the authors (K. Matsushita, CKD-PC).** Their online calculator
    (ckdpcrisk.org/ckdpatchscore2) leaves out the SCORE2-OP eGFR >= 90 term that the
    supplement's equation prints (-0.4616, age x -0.0075); at age >= 70 and eGFR >= 90 it gives up to 28.9
    points less. Which is intended? The package follows the paper. Also: patient A's base 1.96% (the calculator
    itself shows 2.5%). The dipstick add-on is not in the calculator, so it stays at C + B.
20. **Aus CVD (AUS-PREDICT): licence.** The paper withholds the coefficients (licensed by the Heart Foundation on
    request); the package reads them from the public calculator code. Ask the Heart Foundation before `auscvd` is
    exported, listed in the README and website, and added to the manuscript.
21. **China-PAR: question for the authors (D. Gu, Fuwai Hospital).** Ask for the full-precision coefficients, S10
    and means behind the online calculator (the package's set is recovered from it, see `china_par/REPORT.md`), and
    for the lifetime model the calculator shows below age 60. Optional: Table 2 differs from the calculator in 5/8
    values, and the women's worked example enters diabetes = 0. `uniscore` still routes China to SCORE2
    Asia-Pacific (`routing.csv`); switching it to China-PAR is your call (Chinese guidelines recommend China-PAR).
22. **Japan: sources still needed** (add to `Formulas/` or Zotero). (a) JAS Guidelines 2017 (Kinoshita M et al.
    J Atheroscler Thromb 2018;25:846-984), the primary source of the Suita adaptation two web calculators implement;
    (b) the JAS 2022 guideline, for its Hisayama chart (glucose intolerance, no proteinuria or exercise items; one
    web calculator implements it); (c) optionally the earlier Hisayama models (Arima, Hypertens Res 2009; Honda,
    Atherosclerosis 2018), NIPPON DATA80 (Circ J 2006) and the JALS online supplement (Harada 2019; risk tables for
    the models without AF are not in the article). Hisayama 2022, EPOCH-JAPAN and JALS are now implemented.

## Evidence ceiling per score

Why the scores below A stay where they are:

| Score | Level | What would raise it |
|---|---|---|
| Reynolds | C | The official site (reynoldsriskscore.org) is now a parked domain; the papers' examples are the only official outputs. |
| PROCAM 2007 (points) | C | The full Weibull function is in an unpublished annex; the Assmann-Stiftung online test returns its continuous risk, which cannot check the point score cell by cell. Owner action 18. |
| ADRS | C (weak) | No calculator or charts found; owner action 15. |
| Suita 2014, Suita CVD 2020, JALS 2019 | C (+ partial B) | No calculator for the 2014 sheets; the Japan Atherosclerosis Society's tools implement the 2017 adaptation and the 2022 (Hisayama) score. S(t) and the cohort means are unpublished, so the Cox models cannot be run. Suita CVD 2020: no calculator found; Jcvrisk is a partial B. JALS: no calculator found; Jcvrisk departs from the paper. |
| GRACE in-hospital (Granger 2003) | C | The developers' archived calculator (2004-2013) uses a later in-hospital nomogram, not Figure 4; today's online GRACE is GRACE 2.0, a different model (implemented, at A). The 6-month score (Eagle 2004) is at A. |
| HEART, TIMI, EDACS, CHADS2, CHA2DS2-VASc, HAS-BLED | C (+ B) | Point scores: the published rules are the definition, so C is the ceiling. |
