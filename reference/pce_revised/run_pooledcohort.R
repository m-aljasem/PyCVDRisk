# The revised PCE as implemented in the R package PooledCohort (CRAN, 0.0.2; MIT), equation_version =
# "Yadlowsky_2018", on the comparison population, with and without its boundary checks. Run from the repo root:
#   Rscript reference/pce_revised/run_pooledcohort.R
suppressMessages(library(PooledCohort))
stopifnot(as.character(packageVersion("PooledCohort")) == "0.0.2")
fx <- "reference/pce_revised/fixtures"
p <- read.csv(file.path(fx, "patients.csv"))
yn <- function(x) ifelse(x == 1, "yes", "no")
run <- function(override) tryCatch(predict_10yr_ascvd_risk(
  age_years = p$age, race = ifelse(p$black == 1, "black", "white"), sex = ifelse(p$female == 1, "female", "male"),
  smoke_current = yn(p$cursmoke), chol_total_mgdl = p$tc, chol_hdl_mgdl = p$hdl, bp_sys_mmhg = p$sbp,
  bp_meds = yn(p$rxbp), diabetes = yn(p$dm), equation_version = "Yadlowsky_2018",
  override_boundary_errors = override), error = function(e) conditionMessage(e))
checked <- run(FALSE)
cat("with boundary checks:", if (is.character(checked)) checked else "ran", "\n")
risk <- run(TRUE)
write.csv(data.frame(id = p$id, risk = sprintf("%.17g", risk)), file.path(fx, "pooledcohort_0.0.2.csv"),
          row.names = FALSE, quote = FALSE)
cat(nrow(p), "patients\n")
