# Revised Pooled Cohort Equations: the developers' material used

Repository github.com/syadlowsky/revised-pooled-ascvd, commit b9520dfd8d9c500fbcf7487d660449b7f858d88f (last push
2019-04-26). Its README states: "This work is licensed under a Creative
Commons Attribution-NonCommercial-ShareAlike 4.0 International License". No file of the repository is copied
here; the coefficients in `src/cvd_risk/pce/revised.py` are transcribed from `Updated Tables.docx`.

| File | SHA-256 | Used for |
|---|---|---|
| `Updated Tables.docx` | 924041759416b629b9c602187a744feb97b5d410b5a9fba39f7002728ef2e288 | the transcription and its tests (Appendix Table, Table 2) |
| `app.R` | f6afbdba9d95f362c8a3df477d722bcf3d60aae8f748a8bf7b5164330e0b0087 | the reference run (`run_developer_app.R`) |
| `README.md` | 3d14aa4f9d81692e811d3c20b91ba6ff7d3782d7a74cf42b6d4b58024caeb698 | licence; the 2019 correction notice |
| `data/results_on_examples.csv` | 1f0754332cba5cd6d4573f1047e4b697705cee6b30eb47fa1f6d2b6e0c5d208b | the 2013 PCE risks of Table 2's examples (not of the revised model) |
| `coefs.R` | 23d1acdbebf971903251dffb82e5e80bb210c3d30597e130a11938b04d735d0e | read only: it loads a fitted-model file that is not in the repository |
| `calculate_examples.R`, `utils.R` | de2ddb84554181414a6d598e02b3a08472721657e49a53e7d0fa1e5f942ee686, 4125d02e97eff26481fa225c3bbbdfc4368ca408f622ca9915c28de7ef23e112 | downloaded, not used |

To repeat the reference run, fetch `app.R` at that commit and run
`Rscript reference/pce_revised/run_developer_app.R app.R reference/pce_revised/fixtures/patients.csv out.csv`.
preventr 0.12.2 (CRAN; the version used for PREVENT, `reference/prevent/README.md`) is run by `run_preventr.R`.
